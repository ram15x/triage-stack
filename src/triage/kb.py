"""Knowledge base: paragraphs of the fictional policy documents, retrieved with LlamaIndex's BM25 retriever.

BM25 (lexical) is a deliberate choice for a small, jargon-heavy corpus: no embedding model to download, nothing
sent to a third party, and results that can be explained. The retriever interface is the same one a dense
retriever would use, so swapping is a one-line change if an evaluation shows it is worth it.
"""

from __future__ import annotations

import re
from pathlib import Path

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


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR, top_k: int = 3):
        self.paras = load_paragraphs(kb_dir)
        nodes = [TextNode(text=f"{p['title']}. {p['text']}", id_=pid, metadata={"id": pid}) for pid, p in self.paras.items()]
        self.top_k = top_k
        self.retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)

    def search(self, query: str, k: int | None = None, docs: list[str] | None = None) -> list[dict]:
        """Top paragraphs for a query. `docs` restricts the search to those documents (the intent classifier's hint)."""
        k = k or self.top_k
        self.retriever.similarity_top_k = len(self.paras) if docs else k
        hits = [{**self.paras[h.node.node_id], "score": float(h.score or 0.0)} for h in self.retriever.retrieve(query)]
        if docs:
            hits = [h for h in hits if h["id"].split("#")[0] in docs]
        return hits[:k]
