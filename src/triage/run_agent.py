"""Run the full agent on the 40 policy questions and 61 out-of-scope messages with a chosen way of choosing policy context.

    python -m triage.run_agent --model openai/gpt-oss-120b --context docs     # every paragraph of the likely documents (original)
    python -m triage.run_agent --model openai/gpt-oss-120b --context dense    # the 4 closest paragraphs by embedding search
    python -m triage.run_agent --fake --context dense                         # no network

Writes results/agent_<context>_<model>.json. `evaluate` prints the comparison when both files exist.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .agent import Tools, build_agent
from .classifier import Classifier
from .kb import KnowledgeBase
from .llm import LLM, load_env
from .run_llm import fake_llm, preflight

RES = Path(__file__).resolve().parents[2] / "results"
ROOT = RES.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--context", choices=("docs", "dense"), default="docs")
    ap.add_argument("--k", type=int, default=4, help="paragraphs given to the LLM in dense mode")
    ap.add_argument("--classifier", choices=("baseline", "ensemble"), default="baseline")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    load_env(ROOT / ".env")
    llm = fake_llm() if a.fake else LLM(a.provider, a.model, cache_dir=RES / "llm_cache")
    if not a.fake:
        print(f"LLM: {llm.provider} / {llm.model}\nPreflight:", preflight(llm), flush=True)
    embedder = None
    if a.context == "dense":
        if a.fake:
            import numpy as np

            class Hash:  # stand-in embedder so the pipeline can be checked without downloading a model
                def encode(self, texts):
                    v = np.array([[hash(w) % 97 for w in (t.lower().split() or [""])][:1] * 8 for t in texts], dtype=float)
                    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

            embedder = Hash()
        else:
            from .dense import Embedder

            embedder = Embedder()
    kb, clf = KnowledgeBase(embedder=embedder), Classifier.trained()
    if a.classifier == "ensemble":
        from .classifier import EnsembleClassifier

        clf = EnsembleClassifier.from_dir(base=clf)
    retrieve = (lambda msg, docs: kb.search(msg, a.k, docs=docs, mode="dense")) if embedder else None
    qa = json.loads((ROOT / "kb" / "qa.json").read_text(encoding="utf-8"))
    oos = [x.strip() for x in (ROOT / "data" / "oos.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    out: dict = {"model": llm.model, "context": a.context, "classifier": a.classifier, "k": a.k if embedder else None, "stages": {}}
    t0 = time.time()
    for stage, items in (("agent_qa", [x["q"] for x in qa]), ("agent_oos", oos)):
        rows = []
        for n, m in enumerate(items):
            res = build_agent(clf, llm, Tools(kb), threshold=0.7, retrieve=retrieve).invoke({"message": m})
            row = {
                "message": m,
                "outcome": res["outcome"],
                "intent": res.get("intent"),
                "cited": res.get("cited"),
                "answer": res.get("answer"),
                "calls": res["llm_calls"],
                "context_paragraphs": len(res.get("context", [])),
                "context_chars": sum(len(p["text"]) for p in res.get("context", [])),
            }
            if stage == "agent_qa":
                row.update(
                    gold=qa[n]["gold"], fact=qa[n]["fact"], gold_in_context=qa[n]["gold"] in {p["id"] for p in res.get("context", [])}
                )
            rows.append(row)
            if n % 20 == 0:
                print(f"[{stage}] {n}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        out["stages"][stage] = rows
    tag = "fake" if a.fake else llm.model.replace("/", "_")
    path = RES / f"agent_{a.context}_{tag}{'_ens' if a.classifier == 'ensemble' else ''}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
