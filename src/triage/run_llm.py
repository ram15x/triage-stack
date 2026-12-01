"""Run every experiment that needs a real LLM. Resumable: each call is cached under results/llm_cache.

    python -m triage.run_llm                # Groq (needs GROQ_API_KEY in .env or the environment)
    python -m triage.run_llm --quick        # ~150 calls, a first look
    python -m triage.run_llm --fake         # no network; checks the pipeline only

Stages: fallback (LLM picks among the classifier's top 5 when it is unsure), llm_only (LLM sees all 77 intents),
agent_qa (full agent on the 40 policy questions), agent_oos (full agent on 61 out-of-scope messages).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from .agent import CLASSIFY_SYSTEM, Tools, build_agent
from .classifier import Classifier
from .data import load
from .kb import KnowledgeBase
from .llm import LLM, FakeLLM, load_env

RES = Path(__file__).resolve().parents[2] / "results"
ROOT = RES.parent


def sources(te):
    """(name, probability matrix, classes) for every classifier whose output exists."""
    classes = json.loads((RES / "classes.json").read_text(encoding="utf-8"))
    out = {"baseline": np.load(RES / "baseline_test_proba.npy")}
    if (RES / "finetuned_test_proba.npy").exists():
        out["finetuned"] = np.load(RES / "finetuned_test_proba.npy")
        out["ensemble"] = (out["baseline"] + out["finetuned"]) / 2
    return out, classes


def pick_from(text: str, names: list[str]) -> str:
    t = text.strip().strip("`'\" .")
    first = t.split()[0] if t else ""
    return first if first in names else ""


def fake_llm():
    def fn(messages):
        s, u = messages[0]["content"], messages[-1]["content"]
        if s.startswith("You label"):
            return u.split("Intents: ")[1].split("\n")[0].split(", ")[0].strip()
        ids = re.findall(r"^\[([a-z\-]+#\d+)\]", u, re.MULTILINE)
        return f"Per policy [{ids[0]}]." if ids else "NOT_IN_POLICY"

    return FakeLLM(fn)


PROBE = ("lost_or_stolen_card", ["card_arrival", "lost_or_stolen_card", "exchange_rate"], "Someone took my wallet with my card in it")
SETTINGS = (  # tried in order; the first one that returns a valid intent name wins
    ({}, 0),
    ({"reasoning_effort": "low"}, 400),
    ({}, 800),
    ({"reasoning_effort": "none"}, 100),
)


def preflight(llm) -> str:
    """Find request settings under which this model answers the classification prompt cleanly, before the long run."""
    want, names, msg = PROBE
    seen = []
    for extra, floor in SETTINGS:
        llm.extra, llm.min_tokens = dict(extra), floor
        try:
            r = llm.chat(
                [
                    {"role": "system", "content": CLASSIFY_SYSTEM},
                    {"role": "user", "content": f"Intents: {', '.join(names)}\n\nMessage: {msg}"},
                ],
                max_tokens=20,
            )
        except RuntimeError as e:
            seen.append(f"{extra or 'default'} floor {floor}: {str(e)[:120]}")
            continue
        got = pick_from(r.text, names)
        seen.append(f"{extra or 'default'} floor {floor}: reply {r.text.strip()[:60]!r}")
        if got == want:
            return f"{extra or 'default settings'}, token floor {floor}"
    raise SystemExit(
        "Preflight failed: this model did not answer a simple classification prompt with a valid intent.\n  " + "\n  ".join(seen)
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--n-fallback", type=int, default=600)
    ap.add_argument("--n-llm-only", type=int, default=200)
    a = ap.parse_args()
    for p in (ROOT / ".env", ROOT.parent / "pr-intent-audit" / ".env"):
        load_env(p)
    llm = fake_llm() if a.fake else LLM(a.provider, a.model, cache_dir=RES / "llm_cache")
    if not a.fake and not a.model:
        before = llm.model
        llm.use_available_model()
        if llm.model == before and before not in llm.list_models():
            raise SystemExit("No suitable chat model found for this key. Run `python -m triage.llm --list` and pass one with --model.")
        print(
            f"LLM: {llm.provider} / {llm.model}" + (f"  (default {before} is not offered to this key)" if before != llm.model else ""),
            flush=True,
        )
    if not a.fake:
        print("Preflight:", preflight(llm), flush=True)
    if a.quick:
        a.n_fallback, a.n_llm_only = 150, 40
    _, _, te = load()
    probas, classes = sources(te)
    rng = np.random.RandomState(0)
    sample = sorted(rng.choice(len(te), a.n_fallback, replace=False).tolist())
    only = sorted(rng.choice(len(te), a.n_llm_only, replace=False).tolist())
    gold = te.category.tolist()
    out: dict = {"provider": llm.provider, "model": llm.model, "sample": sample, "llm_only_sample": only, "stages": {}}
    tok = {"prompt": 0, "completion": 0}
    t0 = time.time()

    def ask(messages, max_tokens):
        r = llm.chat(messages, max_tokens=max_tokens)
        tok["prompt"] += r.prompt_tokens
        tok["completion"] += r.completion_tokens
        return r

    # Stage 1: fallback picks among each classifier's top 5, only where its confidence < 0.9
    for name, P in probas.items():
        rows = []
        todo = [i for i in sample if P[i].max() < 0.9]
        for n, i in enumerate(todo):
            cand = [classes[j] for j in np.argsort(-P[i])[:5]]
            r = ask(
                [
                    {"role": "system", "content": CLASSIFY_SYSTEM},
                    {"role": "user", "content": f"Intents: {', '.join(cand)}\n\nMessage: {te.text[i]}"},
                ],
                20,
            )
            rows.append(
                {"i": i, "pick": pick_from(r.text, cand), "gold_in_top5": gold[i] in cand, "pt": r.prompt_tokens, "ct": r.completion_tokens}
            )
            if n % 25 == 0:
                print(f"[fallback/{name}] {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        out["stages"][f"fallback_{name}"] = rows
        empty = sum(1 for r in rows if not r["pick"])
        if rows and empty / len(rows) > 0.2:
            print(
                f"WARNING: {empty}/{len(rows)} fallback answers were empty or not an intent name; the model may be a reasoning model or the prompt may not suit it",
                flush=True,
            )

    # Stage 2: LLM alone, all 77 intent names
    rows = []
    for n, i in enumerate(only):
        r = ask(
            [
                {"role": "system", "content": CLASSIFY_SYSTEM},
                {"role": "user", "content": f"Intents: {', '.join(classes)}\n\nMessage: {te.text[i]}"},
            ],
            20,
        )
        rows.append({"i": i, "pick": pick_from(r.text, classes), "pt": r.prompt_tokens, "ct": r.completion_tokens})
        if n % 25 == 0:
            print(f"[llm_only] {n}/{len(only)} ({time.time() - t0:.0f}s)", flush=True)
    out["stages"]["llm_only"] = rows

    # Stage 3/4: the full agent on policy questions and on out-of-scope messages
    clf, kb = Classifier.trained(), KnowledgeBase()
    qa = json.loads((ROOT / "kb" / "qa.json").read_text(encoding="utf-8"))
    oos = [x.strip() for x in (ROOT / "data" / "oos.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    for stage, items in (("agent_qa", [x["q"] for x in qa]), ("agent_oos", oos)):
        rows = []
        for n, m in enumerate(items):
            tools = Tools(kb)
            res = build_agent(clf, llm, tools, threshold=0.7).invoke({"message": m})
            row = {
                "message": m,
                "outcome": res["outcome"],
                "intent": res.get("intent"),
                "source": res.get("intent_source"),
                "cited": res.get("cited"),
                "answer": res.get("answer"),
                "calls": res["llm_calls"],
            }
            if stage == "agent_qa":
                row.update(
                    gold=qa[n]["gold"],
                    fact=qa[n]["fact"],
                    fact_present=qa[n]["fact"].lower() in (res.get("answer") or "").lower(),
                    gold_cited=qa[n]["gold"] in (res.get("cited") or []),
                )
            rows.append(row)
            if n % 20 == 0:
                print(f"[{stage}] {n}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        out["stages"][stage] = rows

    out["tokens"] = tok
    out["seconds"] = time.time() - t0
    path = RES / ("llm_run_fake.json" if a.fake else "llm_run.json")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path} ({out['seconds']:.0f}s, {tok['prompt']} prompt / {tok['completion']} completion tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
