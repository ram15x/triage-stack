"""Sentence embeddings with plain transformers (already installed for fine-tuning), so no extra dependency.

from triage.dense import Embedder
KnowledgeBase(embedder=Embedder())        # downloads sentence-transformers/all-MiniLM-L6-v2 (~90 MB) on first use
"""

from __future__ import annotations

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, name: str = MODEL):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            b = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            v = torch.nn.functional.normalize(v, dim=1)
        return v.numpy()
