"""Retrieval evaluation on the hand-written question set: keyword-only vs keyword narrowed by the intent classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .classifier import Classifier
from .intents import INTENT_DOCS
from .kb import KnowledgeBase
from .stats import wilson


def docs_for(clf: Classifier, q: str, n_intents: int = 2) -> list[str] | None:
    docs: list[str] = []
    for intent, _ in clf.predict(q, n_intents):
        docs += INTENT_DOCS.get(intent, [])
    return sorted(set(docs)) or None


def main() -> int:
    """`--dense` adds sentence-embedding and fused rows (downloads a ~90 MB model; needs the finetune extra)."""
    dense = "--dense" in sys.argv
    embedder = None
    if dense:
        from .dense import Embedder

        embedder = Embedder()
    kb, clf = KnowledgeBase(embedder=embedder), Classifier.trained()
    qa = json.loads(Path("kb/qa.json").read_text(encoding="utf-8"))
    rows = {}
    configs = [("keyword only", "bm25", False), ("keyword + intent hint", "bm25", True)]
    if dense:
        configs += [
            ("embeddings only", "dense", False),
            ("embeddings + intent hint", "dense", True),
            ("keyword+embeddings fused", "hybrid", False),
            ("fused + intent hint", "hybrid", True),
        ]
    for name, mode, hint in configs:
        for k in (1, 3):
            hit = sum(
                any(h["id"] == x["gold"] for h in kb.search(x["q"], k, docs_for(clf, x["q"]) if hint else None, mode=mode)) for x in qa
            )
            lo, hi = wilson(hit, len(qa))
            rows[f"{name} recall@{k}"] = (hit, len(qa), lo, hi)
            print(f"{name:26s} recall@{k}: {hit}/{len(qa)} = {hit / len(qa):.0%} (95% CI {lo:.0%}-{hi:.0%})")
    Path("results/retrieval.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
