"""Fine-tune DistilBERT on the 77 intents and save class probabilities in the baseline's format.

Run on a machine with PyTorch and access to HuggingFace (CPU is fine: ~10-25 minutes; a GPU takes a few):
    pip install torch transformers
    python -m triage.finetune

The epoch is chosen on the validation split only; the test split is scored once at the end.
Outputs (results/): finetuned_test_proba.npy, finetuned_val_proba.npy, finetuned.json, model in results/finetuned_model/
Columns follow results/classes.json, the same order as the TF-IDF baseline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load
from .stats import wilson

RES = Path(__file__).resolve().parents[2] / "results"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only N training rows (smoke test)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    fit, val, te = load()
    if a.limit:
        fit = fit.sample(a.limit, random_state=0)
    classes = sorted(set(fit.category) | set(val.category) | set(te.category))
    cid = {c: i for i, c in enumerate(classes)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}, {len(fit)} train / {len(val)} val / {len(te)} test rows, {len(classes)} classes")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(classes)).to(dev)

    def enc(texts):
        return tok(list(texts), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")

    def predict(texts, bs=128):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = {k: v.to(dev) for k, v in enc(texts[i : i + bs]).items()}
                out.append(torch.softmax(model(**b).logits, -1).cpu().numpy())
        return np.concatenate(out)

    y = np.array([cid[c] for c in fit.category])
    steps = a.epochs * ((len(fit) + a.batch - 1) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    texts = fit.text.tolist()
    yv = np.array([cid[c] for c in val.category])
    best, best_state, t0 = -1.0, None, time.time()
    for ep in range(a.epochs):
        model.train()
        order = np.random.permutation(len(texts))
        for i in range(0, len(order), a.batch):
            idx = order[i : i + a.batch]
            b = {k: v.to(dev) for k, v in enc([texts[j] for j in idx]).items()}
            loss = model(**b, labels=torch.tensor(y[idx]).to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        pv = predict(val.text.tolist())
        acc = float((pv.argmax(1) == yv).mean())
        print(f"epoch {ep + 1}/{a.epochs}: val accuracy {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, best_pv = acc, pv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pt = predict(te.text.tolist())
    k = int((pt.argmax(1) == np.array([cid[c] for c in te.category])).sum())
    lo, hi = wilson(k, len(te))
    print(f"\nTEST: {k}/{len(te)} = {k / len(te):.4f} (95% CI {lo:.4f}-{hi:.4f}), best val {best:.4f}")
    RES.mkdir(exist_ok=True)
    np.save(RES / "finetuned_test_proba.npy", pt)
    np.save(RES / "finetuned_val_proba.npy", best_pv)
    (RES / "finetuned.json").write_text(
        json.dumps(
            {
                "model": a.model,
                "epochs": a.epochs,
                "val_accuracy": best,
                "test_accuracy": k / len(te),
                "ci": [lo, hi],
                "classes": classes,
                "device": dev,
                "seconds": time.time() - t0,
            },
            indent=1,
        )
    )
    model.save_pretrained(RES / "finetuned_model")
    tok.save_pretrained(RES / "finetuned_model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
