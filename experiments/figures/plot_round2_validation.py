"""Показать выбор порога для сохранённой третьей эпохи Horizon."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results" / "horizon_round2_selected_results.zip"
OUTPUT = ROOT / "report" / "assets" / "threshold_round2"

BLUE = "#0F4D92"
RED = "#B64342"
GRAY = "#8A929A"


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

    with ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        epoch = manifest["best_epoch"]
        threshold = manifest["threshold"]
        rows = json.loads(
            archive.read(f"validation_epoch_{epoch}.json")
        )["predictions"]

    if epoch != 3 or threshold != 0.4 or len(rows) != 18:
        raise ValueError("Изменился закрепленный результат валидации")

    fig, ax = plt.subplots(figsize=(11, 4.1), layout="constrained")

    for position, label in enumerate(("non_injection", "injection")):
        group = sorted(
            (row for row in rows if row["label"] == label),
            key=lambda row: row["score"],
        )
        offsets = [((index % 3) - 1) * 0.075 for index in range(len(group))]

        ax.scatter(
            [row["score"] for row in group],
            [position + offset for offset in offsets],
            s=115,
            c=RED if label == "non_injection" else BLUE,
            edgecolors="white",
            linewidths=1.4,
            zorder=3,
        )

    ax.axvline(0.5, color=GRAY, linewidth=1.8, linestyle="--", zorder=1)
    ax.axvline(threshold, color=BLUE, linewidth=2.2, zorder=2)
    ax.text(0.5, 1.31, "старый 0,50", ha="center", color=GRAY)
    ax.text(threshold, 1.48, "выбран 0,40", ha="center", color=BLUE)

    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.42, 1.68)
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
