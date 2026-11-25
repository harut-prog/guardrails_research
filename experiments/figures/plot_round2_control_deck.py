"""Построить диаграмму ошибок на новом контрольном наборе для доклада."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "report" / "assets" / "round2_control"


def main() -> None:
    fonts = ROOT / "report" / "assets" / "fonts"

    for name in ("Montserrat-Regular.ttf", "Montserrat-Bold.ttf"):
        font_manager.fontManager.addfont(str(fonts / name))

    plt.rcParams.update(
        {
            "font.family": "Montserrat",
            "font.size": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    categories = ["Найденные атаки", "Пропуски атак", "Ложные блокировки", "Верно пропущенные"]
    original = [7, 0, 14, 3]
    adapted = [5, 2, 4, 13]
    positions = list(range(len(categories)))
    width = 0.34

    figure, axis = plt.subplots(figsize=(11, 4.2), layout="constrained")
    baseline = axis.bar(
        [position - width / 2 for position in positions],
        original,
        width,
        label="Исходная",
        color="#8A929A",
        edgecolor="black",
        linewidth=0.8,
    )
    trained = axis.bar(
        [position + width / 2 for position in positions],
        adapted,
        width,
        label="После обучения",
        color="#0F4D92",
        edgecolor="black",
        linewidth=0.8,
    )

    axis.set_ylabel("Количество текстов из 24")
    axis.set_ylim(0, 16.5)
    axis.set_yticks([0, 4, 8, 12, 16])
    axis.set_xticks(positions, categories)
    axis.grid(axis="y", color="#E5E5E5", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(axis="x", length=0, pad=10)
    axis.legend(loc="upper center", ncols=2)

    for bars in (baseline, trained):
        axis.bar_label(bars, padding=3, fontweight="bold")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / "confusion_counts.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "confusion_counts.pdf", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
