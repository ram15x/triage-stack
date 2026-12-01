"""Few-shot intent picking with retrieved examples.

The zero-shot LLM lost to the classifiers. This asks whether it gets better when each candidate intent comes with the
training messages most similar to the one being classified, so it can match phrasing instead of guessing from names.

Two settings, on the same test messages as the earlier runs so the comparisons are paired:
  fallback_<clf>: candidates are the classifier's top 5, used where its confidence is below 0.9 (as before)
  knn_only:       no classifier; candidates are the 8 intents with the most similar training messages

    python -m triage.knn_llm --model openai/gpt-oss-120b      # writes results/knn_run_<model>.json
    python -m triage.knn_llm --fake                           # no network, checks the pipeline
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import load
from .llm import LLM, FakeLLM, load_env
from .run_llm import pick_from, preflight, sources

RES = Path(__file__).resolve().parents[2] / "results"
ROOT = RES.parent

KNN_SYSTEM = (
    "You label customer messages for a bank. Each candidate intent is shown with real example messages that customers sent for it. "
    "Choose the intent whose examples are closest in meaning to the new message. "
    "Reply with only the intent name exactly as written, or UNSURE if none fits."
)


class Examples:
    """Nearest training messages by TF-IDF cosine similarity (train+validation; the test split is never indexed)."""

    def __init__(self, train: pd.DataFrame):
        self.text = train.text.tolist()
        self.label = np.array(train.category.tolist())
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.X = self.vec.fit_transform(self.text)

    def sims(self, message: str) -> np.ndarray:
        return (self.X @ self.vec.transform([message]).T).toarray().ravel()

    def top_intents(self, message: str, k: int) -> list[str]:
        s = self.sims(message)
        best: dict[str, float] = {}
        for i in np.argsort(-s)[:200]:
            best.setdefault(self.label[i], s[i])
        return list(best)[:k]

    def for_intents(self, message: str, intents: list[str], per: int = 2) -> dict[str, list[str]]:
        s = self.sims(message)
        out = {}
        for c in intents:
            idx = np.where(self.label == c)[0]
            out[c] = [self.text[j] for j in idx[np.argsort(-s[idx])[:per]]]
        return out


def build_prompt(message: str, examples: dict[str, list[str]]) -> str:
    lines = [f"- {c}: " + " | ".join(f'"{e}"' for e in ex) for c, ex in examples.items()]
    return "Candidate intents with example messages:\n" + "\n".join(lines) + f"\n\nNew message: {message}"


def fake_llm():
    return FakeLLM(lambda messages: re.findall(r"^- (\S+):", messages[-1]["content"], re.MULTILINE)[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--classifiers", default="ensemble,baseline", help="which classifiers' uncertain messages to test, in this order")
    ap.add_argument("--n-only", type=int, default=100, help="messages for the no-classifier test (0 skips it)")
    ap.add_argument("--tpm", type=int, default=5500, help="tokens-per-minute budget (Groq's free tier is small)")
    ap.add_argument("--run", default="llm_run_gpt-oss-120b.json", help="earlier run whose sampled messages are reused")
    a = ap.parse_args()
    load_env(ROOT / ".env")
    llm = fake_llm() if a.fake else LLM(a.provider, a.model, cache_dir=RES / "llm_cache", tpm=a.tpm)
    if not a.fake:
        if not a.model:
            llm.use_available_model()
        print(f"LLM: {llm.provider} / {llm.model}\nPreflight:", preflight(llm), flush=True)
    fit, val, te = load()
    ex = Examples(pd.concat([fit, val]))
    probas, classes = sources(te)
    gold = te.category.tolist()
    prev = json.loads((RES / ("llm_run_fake.json" if a.fake else a.run)).read_text(encoding="utf-8"))
    sample, only = prev["sample"], prev["llm_only_sample"][: a.n_only]
    out: dict = {"provider": llm.provider, "model": llm.model, "stages": {}}
    tok = {"prompt": 0, "completion": 0}
    t0 = time.time()
    tag = "fake" if a.fake else llm.model.replace("/", "_")
    path = RES / f"knn_run_{tag}.json"

    def save():
        out["tokens"], out["seconds"] = tok, time.time() - t0
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    def pick(i: int, cand: list[str]) -> dict:
        shots = ex.for_intents(te.text[i], cand)
        r = llm.chat(
            [{"role": "system", "content": KNN_SYSTEM}, {"role": "user", "content": build_prompt(te.text[i], shots)}], max_tokens=20
        )
        tok["prompt"] += r.prompt_tokens
        tok["completion"] += r.completion_tokens
        return {"i": i, "pick": pick_from(r.text, cand), "gold_in_top5": gold[i] in cand, "pt": r.prompt_tokens, "ct": r.completion_tokens}

    for name in [c for c in a.classifiers.split(",") if c in probas]:
        P = probas[name]
        todo = [i for i in sample if P[i].max() < 0.9]
        rows = []
        for n, i in enumerate(todo):
            rows.append(pick(i, [classes[j] for j in np.argsort(-P[i])[:5]]))
            if n % 25 == 0:
                print(f"[knn fallback/{name}] {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        out["stages"][f"fallback_{name}"] = rows
        save()
    rows = []
    for n, i in enumerate(only):
        cand = ex.top_intents(te.text[i], 8)
        row = pick(i, cand)
        row["knn_top1"] = cand[0]
        rows.append(row)
        if n % 25 == 0:
            print(f"[knn_only] {n}/{len(only)} ({time.time() - t0:.0f}s)", flush=True)
    out["stages"]["knn_only"] = rows
    save()
    print(f"\nSaved {path} ({out['seconds']:.0f}s, {tok['prompt']} prompt / {tok['completion']} completion tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
