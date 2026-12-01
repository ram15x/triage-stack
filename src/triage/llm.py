"""Provider-agnostic chat client for OpenAI-compatible endpoints (Groq, Gemini, OpenRouter, local servers).

Free tiers rate-limit hard, so every call goes through a disk cache (a run can be stopped and resumed
without paying twice), a minimum gap between calls, and retries with backoff on 429/5xx.
Standard library only. `FakeLLM` is used by tests and offline runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Some providers sit behind Cloudflare, which rejects Python's default "Python-urllib" agent with HTTP 403 (error 1010).
USER_AGENT = "triage-stack/0.1 (+https://github.com/ram15x)"

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "llama-3.1-8b-instant"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "GEMINI_API_KEY",
        "gemini-2.0-flash",
    ),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "meta-llama/llama-3.1-8b-instruct:free"),
}


NOT_CHAT = ("whisper", "guard", "tts", "embed", "orpheus", "playai", "compound", "moderation", "image", "vision-preview", "transcribe")
REASONING = ("gpt-oss", "qwen3", "deepseek-r1", "reason", "thinking", "o1", "o3")
PREFER = (r"8b.*instant|instant.*8b", r"instant", r"70b|120b|\b32b\b|-32b", r"\b8b\b|-8b", r"flash-lite|mini|small", r"flash")


def choose_model(ids: list[str]) -> str | None:
    """Pick a small, fast chat model from a provider's list (the task is short classification and short answers)."""
    import re

    chat = [i for i in ids if not any(x in i.lower() for x in NOT_CHAT)]
    chat.sort(key=lambda i: any(x in i.lower() for x in REASONING))  # reasoning models can spend a small token budget thinking
    for pat in PREFER:
        hit = [i for i in chat if re.search(pat, i.lower())]
        if hit:
            return hit[0]
    return None  # no recognisably suitable model: the caller must be told to choose one, not handed an arbitrary one


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False


def load_env(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


class LLM:
    def __init__(
        self,
        provider: str = "groq",
        model: str | None = None,
        cache_dir: str | Path = "results/llm_cache",
        min_gap: float = 2.2,
        retries: int = 6,
        extra: dict | None = None,
        min_tokens: int = 0,
        tpm: int = 0,
    ):
        url, key_var, default_model = PROVIDERS[provider]
        self.url, self.key_var, self.model = url, key_var, model or default_model
        self.provider, self.min_gap, self.retries = provider, min_gap, retries
        self.extra, self.min_tokens = dict(extra or {}), min_tokens  # extra request fields; token floor for reasoning models
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self._last = 0.0
        self.tpm = tpm  # tokens-per-minute budget; 0 means no token pacing (only the minimum gap between calls)
        self._window: list[tuple[float, int]] = []
        self._now, self._sleep = time.time, time.sleep
        self.calls = self.cache_hits = 0

    def _pace(self, estimate: int) -> None:
        """Wait until sending `estimate` more tokens keeps the last 60 seconds within the tokens-per-minute budget."""
        if not self.tpm:
            return
        while True:
            now = self._now()
            self._window = [(t, n) for t, n in self._window if now - t < 60]
            used = sum(n for _, n in self._window)
            if used + estimate <= self.tpm or not self._window:
                return
            self._sleep(max(0.5, 60 - (now - self._window[0][0]) + 0.1))

    def list_models(self) -> list[str]:
        """Model ids this key can use (GET /models on the same API)."""
        key = os.environ.get(self.key_var)
        if not key:
            raise RuntimeError(f"{self.key_var} is not set (put it in .env or the environment)")
        req = urllib.request.Request(
            self.url.rsplit("/chat/completions", 1)[0] + "/models",
            headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        return sorted(m["id"].removeprefix("models/") for m in data.get("data", []) if "id" in m)

    def use_available_model(self) -> str:
        """If the configured model is not offered to this key, switch to the best small chat model that is."""
        ids = self.list_models()
        if self.model in ids:
            return self.model
        self.model = choose_model(ids) or self.model
        return self.model

    def _key(self, messages, temperature, max_tokens) -> Path:
        blob = json.dumps([self.provider, self.model, messages, temperature, max_tokens, self.extra], sort_keys=True, ensure_ascii=False)
        return self.cache / (hashlib.sha256(blob.encode("utf-8")).hexdigest()[:40] + ".json")

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 200) -> Reply:
        max_tokens = max(max_tokens, self.min_tokens)
        f = self._key(messages, temperature, max_tokens)
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            self.cache_hits += 1
            return Reply(d["text"], d.get("pt", 0), d.get("ct", 0), cached=True)
        key = os.environ.get(self.key_var)
        if not key:
            raise RuntimeError(f"{self.key_var} is not set (put it in .env or the environment)")
        body = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, **self.extra}
        ).encode()
        err: Exception | None = None
        estimate = sum(len(m["content"]) for m in messages) // 3 + min(max_tokens, 120)
        for attempt in range(self.retries):
            self._pace(estimate)
            wait = self.min_gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(
                self.url,
                body,
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    d = json.loads(r.read().decode("utf-8"))
                text = d["choices"][0]["message"]["content"] or ""
                u = d.get("usage") or {}
                self.calls += 1
                self._window.append((self._now(), (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0) or estimate))
                f.write_text(
                    json.dumps({"text": text, "pt": u.get("prompt_tokens", 0), "ct": u.get("completion_tokens", 0)}, ensure_ascii=False),
                    encoding="utf-8",
                )
                return Reply(text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
            except urllib.error.HTTPError as e:
                err = e
                if e.code in (429, 500, 502, 503, 504):
                    ra = e.headers.get("retry-after")
                    pause = min(float(ra), 60) if ra and ra.replace(".", "").isdigit() else min(5 * 2**attempt, 60)
                    print(f"  [{self.provider} {e.code}: waiting {pause:.0f}s, attempt {attempt + 1}/{self.retries}]", flush=True)
                    time.sleep(pause)
                    continue
                body_ = e.read()[:200]
                hint = " (Cloudflare blocked the request signature)" if b"1010" in body_ else ""
                raise RuntimeError(f"{self.provider} returned {e.code}: {body_!r}{hint}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                err = e
                time.sleep(min(3 * 2**attempt, 30))
        raise RuntimeError(f"{self.provider}: gave up after {self.retries} tries: {err}")


class FakeLLM:
    """Deterministic stand-in: answers by a supplied function, counts calls. For tests and offline runs."""

    provider, model = "fake", "fake"

    def __init__(self, fn=None):
        self.fn = fn or (lambda messages: "")
        self.calls = 0
        self.cache_hits = 0

    def chat(self, messages, temperature=0.0, max_tokens=200) -> Reply:
        self.calls += 1
        t = self.fn(messages)
        return Reply(t, prompt_tokens=sum(len(m["content"]) // 4 for m in messages), completion_tokens=len(t) // 4)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="List the models your API key can use")
    ap.add_argument("--provider", default="groq", choices=sorted(PROVIDERS))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    for env in (Path(".env"), Path("..") / "pr-intent-audit" / ".env"):
        load_env(env)
    for m in LLM(a.provider, cache_dir=Path("results") / "llm_cache").list_models():
        print(m)
