"""Banking77 loading. Validation is carved out of train; the test split is touched only for final numbers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[2] / "data"


def load(val_fraction: float = 0.15, seed: int = 0):
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    fit, val = train_test_split(tr, test_size=val_fraction, stratify=tr.category, random_state=seed)
    return fit.reset_index(drop=True), val.reset_index(drop=True), te
