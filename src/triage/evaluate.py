"""Turn the saved model outputs and LLM runs into the headline result: accuracy and LLM load at each routing threshold.

Policy evaluated: "a classifier answers when its confidence is at least t; below t the LLM picks among the
classifier's top 5". Every number comes from the same random test sample, with Wilson 95% intervals.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from .data import load
from .stats import wilson

# USD per million (input, output) tokens: Groq's listed price for gpt-oss-120b. Override: python -m triage.evaluate --price 0.075,0.30
PRICE = (0.15, 0.60)
RES = Path(__file__).resolve().parents[2] / "results"


def norm(text: str) -> str:
    """Make 'costs 15\u202fUSD', '1 %' and '$10,000' comparable with the policy wording '15 USD', '1 percent', '10,000 USD'."""
    t = (text or "").lower()
    for a, b in (("\u202f", " "), ("\u00a0", " "), ("\u2011", "-"), ("\u2010", "-"), ("\u2019", "'")):
        t = t.replace(a, b)
    t = re.sub(r"\$\s?([\d,\.]+)", r"\1 usd", t)
    t = re.sub(r"\s*%", " percent", t)
    return re.sub(r"\s+", " ", t)


def has_fact(answer: str, fact: str) -> bool:
    return norm(fact) in norm(answer)


def sign_test(only_a: int, only_b: int) -> float:
    """Exact two-sided sign test on the pairs where exactly one of two methods was right."""
    k = only_a + only_b
    if k == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(k, j) for j in range(min(only_a, only_b) + 1)) / 2**k)


THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_probas():
    classes = json.loads((RES / "classes.json").read_text(encoding="utf-8"))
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
        cost = {r["i"]: (r["pt"], r["ct"]) for r in stage}
        for t in THRESHOLDS:
            correct = llm_calls = tokens = tin = tout = 0
            for i in sample:
                if P[i].max() >= t:
                    correct += int(P[i].argmax() == gold[i])
                elif i in picks:
                    llm_calls += 1
                    tokens += sum(cost[i])
                    tin, tout = tin + cost[i][0], tout + cost[i][1]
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
                    "usd_per_1000": 1000 * (tin * PRICE[0] + tout * PRICE[1]) / 1e6 / n,
                }
            )
    return rows


def agent_compare(model: str) -> dict:
    """Agent runs from `run_agent` with different ways of choosing the policy context, side by side."""
    out = {}
    for ctx in ("docs", "dense"):
        path = RES / f"agent_{ctx}_{model.replace('/', '_')}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        qa, oos = r["stages"]["agent_qa"], r["stages"]["agent_oos"]
        n = len(qa)
        out[ctx] = {
            "answered": sum(x["outcome"] == "answered" for x in qa),
            "gold_in_context": sum(x["gold_in_context"] for x in qa),
            "gold_cited": sum(x["gold"] in (x["cited"] or []) for x in qa),
            "key_fact": sum(has_fact(x["answer"], x["fact"]) for x in qa if x["outcome"] == "answered"),
            "paragraphs": sum(x["context_paragraphs"] for x in qa) / n,
            "chars": sum(x["context_chars"] for x in qa) / n,
            "oos_wrong": sum(x["outcome"] != "escalated" for x in oos),
            "n": n,
            "n_oos": len(oos),
        }
    return out


def gold_idx(te, i, classes):
    return classes.index(te.category[i])


def paired_table(run, probas, classes, te, prefix="fallback_"):
    """On the messages a classifier was unsure about (confidence < 0.9), who picks the right intent more often:
    the classifier's own top choice, or the LLM choosing among that classifier's top 5?"""
    gold = [classes.index(c) for c in te.category]
    rows = []
    for name, P in probas.items():
        stage = run["stages"].get(f"{prefix}{name}")
        if not stage:
            continue
        only_c = only_l = both = neither = 0
        for r in stage:
            i = r["i"]
            c_ok = int(P[i].argmax()) == gold[i]
            l_ok = r["pick"] == classes[gold[i]]
            both += c_ok and l_ok
            neither += (not c_ok) and (not l_ok)
            only_c += c_ok and not l_ok
            only_l += l_ok and not c_ok
        n = len(stage)
        rows.append(
            {
                "model": name,
                "n": n,
                "classifier_acc": (both + only_c) / n,
                "llm_acc": (both + only_l) / n,
                "only_classifier": only_c,
                "only_llm": only_l,
                "p": sign_test(only_c, only_l),
                "llm_unparseable": sum(1 for r in stage if not r["pick"]),
            }
        )
    return rows


def main() -> int:
    global PRICE
    if "--price" in sys.argv:
        PRICE = tuple(float(x) for x in sys.argv[sys.argv.index("--price") + 1].split(","))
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
                f"  {r['model']:10s} t={r['threshold']:.1f}: accuracy {r['accuracy']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f}), LLM calls per 1000 messages {r['llm_calls_per_1000']:.0f}, tokens per 1000 {r['tokens_per_1000']:.0f}, about ${r['usd_per_1000']:.3f} per 1000 messages"
            )
        lo_ = run["stages"]["llm_only"]
        k = sum(r["pick"] == te.category[r["i"]] for r in lo_)
        lo, hi = wilson(k, len(lo_))
        print(
            f"\nLLM alone, all 77 intents in the prompt: {k}/{len(lo_)} = {k / len(lo_):.3f} ({lo:.3f}-{hi:.3f}); tokens per 1000: {1000 * sum(r['pt'] + r['ct'] for r in lo_) / len(lo_):.0f}, about ${1000 * sum(r['pt'] * PRICE[0] + r['ct'] * PRICE[1] for r in lo_) / 1e6 / len(lo_):.2f} per 1000 messages"
        )
        res["llm_only"] = {"correct": k, "n": len(lo_), "ci": [lo, hi]}
        res["paired"] = paired_table(run, probas, classes, te)
        print("\nOn messages where the classifier was unsure (confidence < 0.9): who picks the right intent more often?")
        for r in res["paired"]:
            print(
                f"  {r['model']:10s} n={r['n']}: classifier {r['classifier_acc']:.3f}, LLM {r['llm_acc']:.3f}; classifier alone right {r['only_classifier']}, LLM alone right {r['only_llm']} (sign test p={r['p']:.4f}); LLM answers unusable: {r['llm_unparseable']}"
            )
        knn_path = RES / f"knn_run_{run['model'].replace('/', '_')}.json"
        if knn_path.exists():
            knn = json.loads(knn_path.read_text(encoding="utf-8"))
            res["knn_paired"] = paired_table(knn, probas, classes, te)
            print("\nSame messages, but the LLM sees retrieved example messages for each candidate intent (few-shot):")
            for r in res["knn_paired"]:
                zs = next((z for z in res["paired"] if z["model"] == r["model"]), None)
                print(
                    f"  {r['model']:10s} n={r['n']}: classifier {r['classifier_acc']:.3f}, few-shot LLM {r['llm_acc']:.3f}"
                    + (f" (zero-shot LLM {zs['llm_acc']:.3f})" if zs else "")
                    + f"; classifier alone right {r['only_classifier']}, LLM alone right {r['only_llm']} (sign test p={r['p']:.4f})"
                )
            rows = knn["stages"].get("knn_only", [])
            n = len(rows)
            if n:
                llm_ok = sum(r["pick"] == classes[gold_idx(te, r["i"], classes)] for r in rows)
                knn_ok = sum(r["knn_top1"] == classes[gold_idx(te, r["i"], classes)] for r in rows)
                lo = wilson(llm_ok, n)
                res["knn_only"] = {"llm_correct": llm_ok, "knn_top1_correct": knn_ok, "n": n, "ci": lo}
                print(
                    f"  LLM + retrieved examples, no classifier: {llm_ok}/{n} = {llm_ok / n:.3f} ({lo[0]:.3f}-{lo[1]:.3f}); nearest-neighbour top-1 alone: {knn_ok}/{n} = {knn_ok / n:.3f}"
                )
        cmp = agent_compare(run["model"])
        if cmp:
            res["agent_context"] = cmp
            print("\nAgent, same 40 questions, by how the policy context is chosen:")
            for ctx, c in cmp.items():
                print(
                    f"  {ctx:6s} answered {c['answered']}/{c['n']}, right paragraph in context {c['gold_in_context']}/{c['n']}, right paragraph cited {c['gold_cited']}/{c['n']}, "
                    f"key fact in {c['key_fact']} of the answered, context {c['paragraphs']:.1f} paragraphs / {c['chars']:.0f} characters on average; "
                    f"out-of-scope wrongly answered {c['oos_wrong']}/{c['n_oos']}"
                )
        qa = run["stages"]["agent_qa"]
        for r in qa:
            r["fact_present"] = has_fact(r.get("answer"), r["fact"])
        ans = [r for r in qa if r["outcome"] == "answered"]
        print(
            f"\nAgent on {len(qa)} policy questions: answered {len(ans)}, escalated {sum(r['outcome'] == 'escalated' for r in qa)}, ticket {sum(r['outcome'] == 'ticket' for r in qa)}; "
            f"cited the gold paragraph {sum(r['gold_cited'] for r in qa)}/{len(qa)}, contained the key fact {sum(r['fact_present'] for r in qa)}/{len(qa)}"
        )
        from .agent import find_cites
        from .kb import load_paragraphs

        known = set(load_paragraphs())
        rescored = [
            r
            for r in qa
            if r["outcome"] == "escalated"
            and (r.get("answer") or "").strip()
            and not r["answer"].startswith("NOT_IN_POLICY")
            and (c := find_cites(r["answer"]))
            and set(c) <= known
        ]
        print(
            f"  Of the escalations, {len(rescored)} had a real answer whose citation only failed the original format check; "
            f"{sum(has_fact(r['answer'], r['fact']) for r in rescored)} of those contain the key fact, {sum(r['gold'] in find_cites(r['answer']) for r in rescored)} cite the gold paragraph"
        )
        res["agent_qa_reparse"] = len(rescored)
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
