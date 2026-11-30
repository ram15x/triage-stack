"""Classical baseline: TF-IDF + logistic regression. Sets the bar the fine-tuned model and the LLM must beat."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .data import load
from .stats import wilson


def build(C: float = 20.0):
    feats = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
    )
    return make_pipeline(feats, LogisticRegression(C=C, max_iter=2000))


def selective_curve(conf: np.ndarray, correct: np.ndarray, thresholds) -> list[dict]:
    """For each confidence threshold: share of messages the model answers (coverage) and its accuracy on them."""
    rows = []
    for t in thresholds:
        m = conf >= t
        k, n = int(correct[m].sum()), int(m.sum())
        lo, hi = wilson(k, n) if n else (0.0, 1.0)
        rows.append({"threshold": float(t), "coverage": n / len(conf), "answered": n, "accuracy": k / n if n else None, "ci": [lo, hi]})
    return rows


def main() -> int:
    fit, val, te = load()
    best = None
    for C in (5.0, 20.0, 80.0):  # chosen on validation only
        t0 = time.time()
        model = build(C).fit(fit.text, fit.category)
        acc = float((model.predict(val.text) == val.category).mean())
        print(f"C={C}: val accuracy {acc:.4f} ({time.time() - t0:.0f}s)")
        if best is None or acc > best[0]:
            best = (acc, C, model)
    _, C, model = best
    proba = model.predict_proba(te.text)
    pred = model.classes_[proba.argmax(1)]
    correct = pred == te.category.values
    conf = proba.max(1)
    k, n = int(correct.sum()), len(te)
    lo, hi = wilson(k, n)
    print(f"\nTEST (C={C}): {k}/{n} = {k / n:.4f} (95% CI {lo:.4f}-{hi:.4f})")
    ths = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    cur = selective_curve(conf, correct, ths)
    for r in cur:
        print(
            f"  conf>={r['threshold']:.1f}: answers {r['coverage']:.0%} of messages, accuracy {r['accuracy']:.4f}"
            if r["accuracy"]
            else f"  conf>={r['threshold']:.1f}: none"
        )
    Path("results/baseline.json").write_text(json.dumps({"C": C, "test_accuracy": k / n, "ci": [lo, hi], "curve": cur}, indent=1))
    np.save("results/baseline_test_proba.npy", proba)
    Path("results/classes.json").write_text(json.dumps(list(model.classes_)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
