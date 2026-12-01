"""Draw the trade-off figure from results/evaluation.json: accuracy against LLM calls per 1000 messages."""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results"
DOCS = Path(__file__).resolve().parents[2] / "docs"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = json.loads((RES / "evaluation.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colors = {"baseline": "#4c78a8", "finetuned": "#e58a2b", "ensemble": "#2a9d6f"}
    for name, col in colors.items():
        pts = sorted((r for r in ev["hybrid"] if r["model"] == name), key=lambda r: r["llm_calls_per_1000"])
        ax.plot(
            [p["llm_calls_per_1000"] for p in pts],
            [100 * p["accuracy"] for p in pts],
            "-o",
            color=col,
            label=f"{name} + LLM fallback",
            ms=4,
        )
    llm = ev["llm_only"]
    ax.scatter(
        [1000], [100 * llm["correct"] / llm["n"]], color="#b0413e", marker="s", zorder=5, label="LLM alone (all 77 intents in prompt)"
    )
    ax.set_xlabel("LLM calls per 1000 messages")
    ax.set_ylabel("Accuracy on Banking77 test sample (%)")
    ax.set_title("Sending more messages to the LLM did not raise accuracy")
    ax.set_ylim(78, 96)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    DOCS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(DOCS / "tradeoff.png", dpi=150)
    print("wrote", DOCS / "tradeoff.png")


if __name__ == "__main__":
    main()
