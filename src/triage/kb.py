"""Knowledge base: paragraphs of the fictional policy documents, retrieved with LlamaIndex's BM25 retriever.

BM25 (lexical) is a deliberate choice for a small, jargon-heavy corpus: no embedding model to download, nothing
sent to a third party, and results that can be explained. The retriever interface is the same one a dense
retriever would use, so swapping is a one-line change if an evaluation shows it is worth it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

KB_DIR = Path(__file__).resolve().parents[2] / "kb"
PARA = re.compile(r"^\[([a-z\-]+#\d+)\]\s*(.+)$")


def load_paragraphs(kb_dir: Path = KB_DIR) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(kb_dir.glob("*.md")):
        title = ""
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            m = PARA.match(line.strip())
            if m:
                out[m.group(1)] = {"id": m.group(1), "title": title, "text": m.group(2)}
    return out


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: merge several ranked id lists into one."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for r, pid in enumerate(ranking):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda x: -score[x])


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR, top_k: int = 3, embedder=None):
        self.paras = load_paragraphs(kb_dir)
        nodes = [TextNode(text=f"{p['title']}. {p['text']}", id_=pid, metadata={"id": pid}) for pid, p in self.paras.items()]
        self.top_k = top_k
        self.retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)
        self.embedder = embedder
        if embedder is not None:
            self.ids = list(self.paras)
            self.vectors = embedder.encode([f"{p['title']}. {p['text']}" for p in self.paras.values()])

    def _bm25_ranking(self, query: str) -> list[str]:
        self.retriever.similarity_top_k = len(self.paras)
        return [h.node.node_id for h in self.retriever.retrieve(query)]

    def _dense_ranking(self, query: str) -> list[str]:
        sims = self.vectors @ self.embedder.encode([query])[0]
        return [self.ids[i] for i in np.argsort(-sims)]

    def search(self, query: str, k: int | None = None, docs: list[str] | None = None, mode: str = "bm25") -> list[dict]:
        """Top paragraphs for a query. `docs` restricts the search to those documents (the intent classifier's hint).
        `mode` is "bm25" (default), "dense" or "hybrid" (reciprocal rank fusion of both); the last two need an embedder."""
        k = k or self.top_k
        if mode == "bm25" and not docs:
            self.retriever.similarity_top_k = k
            return [{**self.paras[h.node.node_id], "score": float(h.score or 0.0)} for h in self.retriever.retrieve(query)][:k]
        if mode == "bm25":
            ranking = self._bm25_ranking(query)
        elif self.embedder is None:
            raise ValueError(f"mode={mode!r} needs KnowledgeBase(embedder=...)")
        elif mode == "dense":
            ranking = self._dense_ranking(query)
        elif mode == "hybrid":
            ranking = rrf([self._bm25_ranking(query), self._dense_ranking(query)])
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if docs:
            ranking = [pid for pid in ranking if pid.split("#")[0] in docs]
        return [{**self.paras[pid], "score": 1.0 / (r + 1)} for r, pid in enumerate(ranking[:k])]
