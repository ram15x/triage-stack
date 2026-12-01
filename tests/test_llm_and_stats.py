import json

import pytest

from triage.llm import LLM, FakeLLM
from triage.stats import wilson


def test_wilson_matches_reference():
    lo, hi = wilson(2797, 3080)
    assert abs(lo - 0.8974) < 5e-4 and abs(hi - 0.9178) < 5e-4
    assert wilson(0, 0) == (0.0, 1.0)


def test_cache_means_second_call_is_free(tmp_path, monkeypatch):
    llm = LLM("groq", cache_dir=tmp_path, min_gap=0)
    msgs = [{"role": "user", "content": "hi"}]
    f = llm._key(msgs, 0.0, 200)
    f.write_text(json.dumps({"text": "hello", "pt": 3, "ct": 1}))
    r = llm.chat(msgs)  # no API key set, so any network attempt would raise
    assert r.text == "hello" and r.cached and llm.cache_hits == 1 and llm.calls == 0


def test_missing_key_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        LLM("groq", cache_dir=tmp_path).chat([{"role": "user", "content": "x"}])


def test_fake_llm_counts_calls():
    f = FakeLLM(lambda m: "ok")
    f.chat([{"role": "user", "content": "x"}])
    f.chat([{"role": "user", "content": "y"}])
    assert f.calls == 2


def test_request_carries_a_user_agent(tmp_path, monkeypatch):
    """Groq sits behind Cloudflare, which answered 403 (error 1010) to Python's default urllib agent."""
    import io
    import urllib.request

    seen = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        seen.update({k.lower(): v for k, v in req.header_items()})
        return Resp(json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {}}).encode())

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    LLM("groq", cache_dir=tmp_path, min_gap=0).chat([{"role": "user", "content": "hi"}])
    assert seen["user-agent"].startswith("triage-stack") and "python-urllib" not in seen["user-agent"].lower()


def test_choose_model_prefers_small_chat_models_and_skips_non_chat():
    from triage.llm import choose_model

    ids = [
        "whisper-large-v3",
        "meta-llama/llama-guard-4-12b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "playai-tts",
        "gemma2-9b-it",
    ]
    assert choose_model(ids) == "llama-3.1-8b-instant"
    assert choose_model(["whisper-large-v3", "llama-3.3-70b-versatile"]) == "llama-3.3-70b-versatile"
    assert choose_model(["allam-2-7b", "whisper-large-v3"]) is None  # never an arbitrary pick
    assert choose_model(["whisper-large-v3", "playai-tts"]) is None
    assert choose_model([]) is None


def test_unavailable_default_model_is_replaced(tmp_path, monkeypatch):
    llm = LLM("groq", cache_dir=tmp_path)
    monkeypatch.setattr(LLM, "list_models", lambda self: ["whisper-large-v3", "openai/gpt-oss-20b", "qwen/qwen3-32b"])
    assert llm.use_available_model() == "qwen/qwen3-32b" and llm.model != "llama-3.1-8b-instant"


def test_preflight_finds_settings_for_a_reasoning_model_and_fails_clearly_otherwise():
    from triage.run_llm import preflight

    class Reasoning:
        """Returns nothing unless given a reasoning effort and a big token floor, like a model that thinks first."""

        provider = model = "stub"

        def __init__(self):
            self.extra: dict = {}
            self.min_tokens = 0

        def chat(self, messages, temperature=0.0, max_tokens=200):
            from triage.llm import Reply

            return Reply("lost_or_stolen_card" if self.extra.get("reasoning_effort") == "low" and self.min_tokens >= 400 else "")

    m = Reasoning()
    assert "reasoning_effort" in preflight(m) and m.min_tokens == 400

    class Broken(Reasoning):
        def chat(self, messages, temperature=0.0, max_tokens=200):
            from triage.llm import Reply

            return Reply("")

    with pytest.raises(SystemExit, match="Preflight failed"):
        preflight(Broken())


def test_find_cites_accepts_formats_larger_models_emit():
    from triage.agent import find_cites

    assert find_cites("Yes [cards-lost#1].") == ["cards-lost#1"]
    assert find_cites("Yes 【cards-types#3】.") == ["cards-types#3"]
    assert find_cites("Yes [ cards‑lost#2 ]") == ["cards-lost#2"]
    assert find_cites("No citation here") == []


def test_token_pacing_waits_when_the_minute_budget_is_used(tmp_path):
    from triage.llm import LLM

    llm = LLM("groq", cache_dir=tmp_path, tpm=1000)
    clock = [0.0]
    slept = []
    llm._now = lambda: clock[0]
    llm._sleep = lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s))
    llm._window = [(0.0, 900)]
    llm._pace(200)  # 900 + 200 > 1000, so it must wait for the old call to leave the 60 s window
    assert slept and clock[0] >= 60
    slept.clear()
    llm._pace(200)
    assert not slept
