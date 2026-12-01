"""Pick the confidence threshold with a statistical guarantee instead of by hand.

Question answered: "what is the lowest confidence at which I can let the classifier act alone and still promise that
at most `alpha` of the messages it handles are wrong?"

Method (fixed-sequence testing, the selective-classification case of Learn-then-Test, Bates et al. 2021):
  * Use a FIXED grid of thresholds, strictest first. It must not depend on the calibration data.
  * For each threshold t, look at the calibration messages with confidence >= t. Given which messages those are, the number
    wrong is Binomial(n, r(t)), where r(t) is the true error rate among messages the classifier would handle at t.
  * Reject "r(t) > alpha" when the exact one-sided Clopper-Pearson upper bound on r(t) is <= alpha, at level delta.
  * Walk down the grid and stop at the first threshold that fails. Stopping at the first failure is what makes testing every
    threshold free: no multiple-comparison penalty. The last threshold that passed is the answer.

Guarantee: with probability >= 1 - delta over the calibration sample, the error rate among messages handled on fresh data from
the same distribution is <= alpha. It says nothing about data that looks different from the calibration set (see README).

Run:  python -m triage.conformal            # checks the promise over many random calibration/test splits
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results"
GRID = np.round(np.arange(0.995, 0.099, -0.005), 3)  # strictest first; fixed in advance on purpose
_LG = np.array([math.lgamma(i + 1) for i in range(20001)])


def cp_upper(k: int, n: int, delta: float) -> float:
    """Exact one-sided upper confidence bound (level 1 - delta) on a binomial rate after k errors in n trials."""
    if n == 0 or k >= n:
        return 1.0
    i = np.arange(k + 1)

    def cdf(p: float) -> float:  # P(X <= k) when the true rate is p
        logpmf = _LG[n] - _LG[i] - _LG[n - i] + i * math.log(p) + (n - i) * math.log1p(-p)
        return float(np.exp(logpmf).sum())

    lo, hi = k / n, 1.0 - 1e-12
    for _ in range(60):  # cdf falls as p rises; find the p where it equals delta
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > delta else (lo, mid)
    return hi


def calibrate(conf: np.ndarray, correct: np.ndarray, alpha: float, delta: float = 0.1) -> dict | None:
    """Return {"threshold", "coverage", "errors", "n", "upper"} for the lowest threshold that passes, or None if none does."""
    best = None
    for t in GRID:
        m = conf >= t
        n = int(m.sum())
        if n == 0:
            continue  # nobody is handled this strictly; nothing to test yet
        k = int((~correct[m]).sum())
        up = cp_upper(k, n, delta)
        if up > alpha:
            break
        best = {"threshold": float(t), "coverage": n / len(conf), "errors": k, "n": n, "upper": up}
    return best


def certified(model: str, path: Path | None = None) -> list[dict]:
    """Thresholds written by `python -m triage.conformal` for `model`, rounded UP to the demo slider's 0.05 steps.

    Raising a threshold only makes it stricter, so the promise still holds; lowering it would not.
    """
    f = path or RES / "conformal.json"
    if not f.exists():
        return []
    d = json.loads(f.read_text(encoding="utf-8"))
    out = []
    for alpha, c in (d.get("final", {}).get(model) or {}).items():
        if c:
            out.append(
                {
                    "alpha": float(alpha),
                    "delta": d["delta"],
                    "threshold": float(min(0.95, max(0.3, math.ceil(c["threshold"] / 0.05 - 1e-9) * 0.05))),
                }
            )
    return sorted(out, key=lambda x: x["alpha"])


def evaluate(conf, correct, t):
    m = conf >= t
    n = int(m.sum())
    return {"coverage": n / len(conf), "error": float((~correct[m]).mean()) if n else 0.0, "n": n}


def trial_stats(P: np.ndarray, gold: np.ndarray, alpha: float, delta: float, trials: int, seed: int = 0) -> dict:
    """Calibrate on a random half, measure on the other half, repeat.

    The guarantee is about the TRUE error rate, but the other half is a finite sample (about 1,500 messages), so its realized
    error wobbles around the true rate by roughly half a point on its own. So two counts are reported: every trial whose
    realized error is above the target, and only those clearly above it (more than two standard errors). Trials where no
    threshold passes make no promise, so they count as neither.
    """
    conf, correct = P.max(1), P.argmax(1) == gold
    rng = np.random.default_rng(seed)
    N, rows = len(gold), []
    for _ in range(trials):
        perm = rng.permutation(N)
        cal, te = perm[: N // 2], perm[N // 2 :]
        c = calibrate(conf[cal], correct[cal], alpha, delta)
        if c is not None:
            rows.append(evaluate(conf[te], correct[te], c["threshold"]) | {"threshold": c["threshold"]})
    errs = np.array([r["error"] for r in rows])
    se = np.array([math.sqrt(alpha * (1 - alpha) / max(r["n"], 1)) for r in rows])
    return {
        "alpha": alpha,
        "delta": delta,
        "trials": trials,
        "promised": len(rows),
        "above_target": int((errs > alpha).sum()) if rows else 0,
        "clearly_above_target": int((errs > alpha + 2 * se).sum()) if rows else 0,
        "mean_error": float(errs.mean()) if rows else None,
        "worst_error": float(errs.max()) if rows else None,
        "mean_coverage": float(np.mean([r["coverage"] for r in rows])) if rows else None,
        "mean_threshold": float(np.mean([r["threshold"] for r in rows])) if rows else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alphas", default="0.01,0.02,0.05,0.10", help="target error rates among handled messages")
    ap.add_argument("--delta", type=float, default=0.1, help="the promise fails at most this often over calibration samples")
    ap.add_argument("--trials", type=int, default=300)
    a = ap.parse_args()
    from .data import load
    from .evaluate import load_probas

    _, _, te = load()
    probas, classes = load_probas()
    gold = np.array([classes.index(c) for c in te.category])
    out: dict = {"delta": a.delta, "trials": a.trials, "n_test": len(gold), "models": {}, "final": {}}
    for name in ("baseline", "ensemble"):
        if name not in probas:
            continue
        P = probas[name]
        out["models"][name] = [trial_stats(P, gold, float(x), a.delta, a.trials) for x in a.alphas.split(",")]
        # the threshold you would actually ship: calibrate on every test message
        conf, correct = P.max(1), P.argmax(1) == gold
        out["final"][name] = {x: calibrate(conf, correct, float(x), a.delta) for x in a.alphas.split(",")}
        print(f"\n{name}: calibrate on a random half, measure on the other half, {a.trials} times")
        print("  target  promise made  handled  wrong-of-handled  above target  clearly above")
        for r in out["models"][name]:
            if not r["promised"]:
                print(f"  {r['alpha']:>5.0%}  {'never':>12}  (no threshold passes with this much calibration data)")
                continue
            print(
                f"  {r['alpha']:>5.0%}  {r['promised']:>6}/{a.trials:<5}  {r['mean_coverage']:>7.1%}  {r['mean_error']:>15.2%}  "
                f"{r['above_target'] / a.trials:>11.1%}  {r['clearly_above_target'] / a.trials:>12.1%}"
            )
    RES.mkdir(exist_ok=True)
    (RES / "conformal.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwrote", RES / "conformal.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
