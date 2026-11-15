"""Схема целевого конвейера для отчёта; стиль scientific-figure-making."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report" / "assets" / "architecture"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": ["Arial", "DejaVu Sans"],
            "font.size": 12,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    figure, axes = plt.subplots(figsize=(9.6, 4.2))
    axes.set_xlim(0, 12)
    axes.set_ylim(0, 5.2)
    axes.set_axis_off()

    def box(x, y, text):
        axes.add_patch(
            Rectangle(
                (x, y), 3.0, 0.85, facecolor="white", edgecolor="black", linewidth=1.3
            )
        )
        axes.text(x + 1.5, y + 0.425, text, ha="center", va="center")

    def arrow(start, end):
        axes.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=1.2,
                color="black",
            )
        )

    axes.text(
        6,
        4.85,
        "Приложение: доверенная задача и источник + внешний текст",
        ha="center",
        va="center",
    )
    box(0.3, 3.2, "Валидация входа")
    box(4.5, 3.2, "Лексические\nсигналы")
    box(8.7, 3.2, "Нейросетевой\nдетектор с контекстом")
    box(8.7, 1.45, "Политика решения")
    box(4.5, 1.45, "Маскирование\nконтактов")
    box(0.3, 1.45, "Передача в LLM")

    arrow((1.8, 4.55), (1.8, 4.07))
    arrow((3.3, 3.625), (4.48, 3.625))
    arrow((7.5, 3.625), (8.68, 3.625))
    arrow((10.2, 3.2), (10.2, 2.32))
    arrow((7.5, 3.2), (8.7, 2.3))
    arrow((8.7, 1.875), (7.52, 1.875))
    axes.text(8.1, 2.12, "допуск", ha="center", va="bottom", fontsize=10)
    arrow((4.5, 1.875), (3.32, 1.875))
    axes.text(3.9, 2.12, "allow / mask", ha="center", va="bottom", fontsize=10)
    arrow((10.2, 1.45), (10.2, 0.6))
    axes.text(10.2, 0.35, "block / error", ha="center", va="center")
    axes.text(
        4.4,
        0.35,
        "При ошибке исходный запрос дальше не передаётся",
        ha="center",
        va="center",
        fontsize=11,
    )

    figure.tight_layout(pad=0.6)

    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            OUTPUT / f"target_gateway.{extension}", dpi=300, facecolor="white"
        )

    plt.close(figure)


if __name__ == "__main__":
    main()
