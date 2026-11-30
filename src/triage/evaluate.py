"""Turn the saved model outputs and LLM runs into the headline result: accuracy and LLM load at each routing threshold.

Policy evaluated: "a classifier answers when its confidence is at least t; below t the LLM picks among the
classifier's top 5". Every number comes from the same random test sample, with Wilson 95% intervals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .data import load
from .stats import wilson

RES = Path(__file__).resolve().parents[2] / "results"
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_probas():
    classes = json.loads((RES / "classes.json").read_text())
    out = {"baseline": np.load(RES / "baseline_test_proba.npy")}
    if (RES / "finetuned_test_proba.npy").exists():
        ft = np.load(RES / "finetuned_test_proba.npy")
        out["finetuned"] = ft
        out["ensemble"] = (out["baseline"] + ft) / 2
    return out, classes


def no_llm_table(probas, classes, te):
    gold = np.array([classes.index(c) for c in te.category])
    rows = []
    for name, P in probas.items():
        conf, pred = P.max(1), P.argmax(1)
        for t in THRESHOLDS:
            m = conf >= t
            k, n = int((pred[m] == gold[m]).sum()), int(m.sum())
            lo, hi = wilson(k, n)
            rows.append({"model": name, "threshold": t, "coverage": n / len(gold), "accuracy": k / n if n else None, "ci": [lo, hi]})
    return rows


def hybrid_table(run, probas, classes, te):
    gold = np.array([classes.index(c) for c in te.category])
    sample = np.array(run["sample"])
    rows = []
    for name in ("baseline", "finetuned", "ensemble"):
        stage = run["stages"].get(f"fallback_{name}")
        if stage is None or name not in probas:
            continue
        P = probas[name]
        picks = {r["i"]: r["pick"] for r in stage}
        cost = {r["i"]: r["pt"] + r["ct"] for r in stage}
        for t in THRESHOLDS:
            correct = llm_calls = tokens = 0
            for i in sample:
                if P[i].max() >= t:
                    correct += int(P[i].argmax() == gold[i])
                elif i in picks:
                    llm_calls += 1
                    tokens += cost[i]
                    correct += int(picks[i] == classes[gold[i]])
                else:  # confidence between t and 0.9 but not run: only happens for t > 0.9, not evaluated
                    correct += int(P[i].argmax() == gold[i])
            n = len(sample)
            lo, hi = wilson(correct, n)
            rows.append(
                {
                    "model": name,
                    "threshold": t,
                    "accuracy": correct / n,
                    "ci": [lo, hi],
                    "llm_calls_per_1000": 1000 * llm_calls / n,
                    "tokens_per_1000": 1000 * tokens / n,
                }
            )
    return rows


def main() -> int:
    _, _, te = load()
    probas, classes = load_probas()
    res = {"no_llm": no_llm_table(probas, classes, te)}
    print("Classifier alone (answers only above the threshold):")
    for r in res["no_llm"]:
        print(
            f"  {r['model']:10s} t={r['threshold']:.1f}: answers {r['coverage']:.0%}, accuracy {r['accuracy']:.4f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f})"
        )
    run_path = RES / ("llm_run_fake.json" if "--fake" in sys.argv else "llm_run.json")
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        res["hybrid"] = hybrid_table(run, probas, classes, te)
        print(f"\nClassifier + LLM fallback (LLM: {run['provider']} {run['model']}; sample {len(run['sample'])}):")
        for r in res["hybrid"]:
            print(
                f"  {r['model']:10s} t={r['threshold']:.1f}: accuracy {r['accuracy']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f}), LLM calls per 1000 messages {r['llm_calls_per_1000']:.0f}, tokens per 1000 {r['tokens_per_1000']:.0f}"
            )
        lo_ = run["stages"]["llm_only"]
        k = sum(r["pick"] == te.category[r["i"]] for r in lo_)
        lo, hi = wilson(k, len(lo_))
        print(
            f"\nLLM alone, all 77 intents in the prompt: {k}/{len(lo_)} = {k / len(lo_):.3f} ({lo:.3f}-{hi:.3f}); tokens per 1000: {1000 * sum(r['pt'] + r['ct'] for r in lo_) / len(lo_):.0f}"
        )
        res["llm_only"] = {"correct": k, "n": len(lo_), "ci": [lo, hi]}
        qa = run["stages"]["agent_qa"]
        ans = [r for r in qa if r["outcome"] == "answered"]
        print(
            f"\nAgent on {len(qa)} policy questions: answered {len(ans)}, escalated {sum(r['outcome'] == 'escalated' for r in qa)}, ticket {sum(r['outcome'] == 'ticket' for r in qa)}; "
            f"cited the gold paragraph {sum(r['gold_cited'] for r in qa)}/{len(qa)}, contained the key fact {sum(r['fact_present'] for r in qa)}/{len(qa)}"
        )
        oos = run["stages"]["agent_oos"]
        bad = sum(r["outcome"] != "escalated" for r in oos)
        lo, hi = wilson(bad, len(oos))
        print(
            f"Agent on {len(oos)} out-of-scope messages: wrongly answered or ticketed {bad}/{len(oos)} = {bad / len(oos):.0%} ({lo:.0%}-{hi:.0%})"
        )
    (RES / "evaluation.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
