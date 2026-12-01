"""Intent classifier wrapper: trains the TF-IDF baseline on train+val (or loads it) and returns top intents with confidences."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import sklearn

from .baseline import build
from .data import load

# Pickles are only valid for the scikit-learn version that wrote them, so the version is part of the file name.
MODEL = Path(__file__).resolve().parents[2] / "results" / f"baseline-sk{sklearn.__version__}.pkl"


class Classifier:
    def __init__(self, model):
        self.model = model
        self.classes = list(model.classes_)

    @classmethod
    def trained(cls, path: Path = MODEL) -> Classifier:
        if path.exists():
            try:
                return cls(pickle.loads(path.read_bytes()))
            except (pickle.UnpicklingError, AttributeError, ImportError, ValueError, EOFError) as e:
                warnings.warn(f"cached model unreadable ({e}); retraining", stacklevel=2)
        fit, val, _ = load()
        import pandas as pd

        both = pd.concat([fit, val])
        m = build(20.0).fit(both.text, both.category)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(m))
        return cls(m)

    def predict(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        p = self.model.predict_proba([text])[0]
        idx = np.argsort(-p)[:k]
        return [(self.classes[i], float(p[i])) for i in idx]


class EnsembleClassifier:
    """Mean of the TF-IDF model's and the fine-tuned DistilBERT's probabilities (93.1% on the test set vs 90.8% for TF-IDF alone).

    Needs torch and transformers, plus `python -m triage.finetune` to have written results/finetuned_model/.
    `neural` is any function text -> probabilities in `neural_classes` order, which keeps this testable without a model.
    """

    def __init__(self, base: Classifier, neural, neural_classes: list[str]):
        if set(neural_classes) != set(base.classes):
            raise ValueError("the two models were trained on different intent sets")
        self.base, self.neural = base, neural
        self.classes = list(base.classes)
        self._order = [neural_classes.index(c) for c in self.classes]

    @classmethod
    def from_dir(cls, model_dir: Path | None = None, base: Classifier | None = None) -> EnsembleClassifier:
        import json

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        d = model_dir or MODEL.parent / "finetuned_model"
        if not d.exists():
            raise FileNotFoundError(f"{d} not found: run `python -m triage.finetune` first (about 80 minutes on CPU)")
        classes = json.loads((MODEL.parent / "finetuned.json").read_text(encoding="utf-8"))["classes"]
        tok, model = AutoTokenizer.from_pretrained(d), AutoModelForSequenceClassification.from_pretrained(d).eval()

        def neural(text: str) -> np.ndarray:
            with torch.no_grad():
                b = tok([text], truncation=True, max_length=64, return_tensors="pt")
                return torch.softmax(model(**b).logits, -1)[0].numpy()

        return cls(base or Classifier.trained(), neural, classes)

    def predict(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        p = (self.base.model.predict_proba([text])[0] + self.neural(text)[self._order]) / 2
        idx = np.argsort(-p)[:k]
        return [(self.classes[i], float(p[i])) for i in idx]
