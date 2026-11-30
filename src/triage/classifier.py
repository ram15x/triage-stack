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
