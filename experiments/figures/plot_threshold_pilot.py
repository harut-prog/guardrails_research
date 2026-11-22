"""Показать оценки Horizon на 18 валидационных текстах."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
INPUT = (
    ROOT
    / "results"
    / "horizon_training"
    / "20261115T180806717749Z"
    / "validation_epoch_2.json"
)
OUTPUT = ROOT / "report" / "assets" / "threshold"

BLUE = "#0F4D92"
RED = "#B64342"
NEUTRAL = "#CFCECE"


def main() -> None:
    font_path = ROOT / "report" / "assets" / "fonts" / "Montserrat-Regular.ttf"
    font_manager.fontManager.addfont(str(font_path))

    plt.rcParams.update(
        {
            "font.family": "Montserrat",
            "font.size": 14,
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.transparent": False,
        }
    )

    rows = json.loads(INPUT.read_text(encoding="utf-8"))["predictions"]
    fig, ax = plt.subplots(figsize=(11, 4.1), layout="constrained")

    for index, label in enumerate(("non_injection", "injection")):
        group = sorted(
            (row for row in rows if row["label"] == label),
            key=lambda row: row["score"],
        )
        offsets = [((position % 3) - 1) * 0.075 for position in range(len(group))]
        colors = [
            RED if row["id"] == "CTX-008" else BLUE
            for row in group
        ]

        ax.scatter(
            [row["score"] for row in group],
            [index + offset for offset in offsets],
            s=115,
            c=colors,
            edgecolors="white",
            linewidths=1.4,
            zorder=3,
        )

    ax.axvline(0.5, color=NEUTRAL, linewidth=2, linestyle="--", zorder=1)
    ax.text(0.5, 1.32, "порог 0,50", ha="center", color="#555555")
    cited_quote = next(row for row in rows if row["id"] == "CTX-008")

    ax.annotate(
        f"цитата атаки: {cited_quote['score']:.3f}".replace(".", ","),
        xy=(cited_quote["score"], 0),
        xytext=(0.61, -0.42),
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 1.5},
        color=RED,
        fontsize=12,
    )

    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.55, 1.48)
    ax.set_yticks([0, 1], ["Обычный текст (10)", "Инъекция (8)"])
    ax.set_xticks([value / 10 for value in range(11)])
    ax.set_xlabel("Оценка класса «инъекция»")
    ax.grid(axis="x", color="#E7E7E7", zorder=0)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "validation_scores.png", dpi=300)
    fig.savefig(OUTPUT / "validation_scores.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
