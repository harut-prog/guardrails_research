"""Построить контрольное сравнение по scientific-figure-making."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ("Montserrat-Regular.ttf", "Montserrat-Bold.ttf"):
        font_manager.fontManager.addfont(str(ROOT / "report/assets/fonts" / name))

    plt.rcParams.update(
        {
            "font.family": "Montserrat",
            "font.size": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    data = json.loads(
        (ROOT / "results/horizon_control/verified_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")

    for ax, field, title in zip(
        axes, ("tp", "fp"), ("Найденные атаки из 12", "Ложные блокировки из 12")
    ):
        values = [data[mode][field] for mode in ("original", "adapted")]
        bars = ax.bar(
            [0, 1], values, color=["#767676", "#0055A5"], edgecolor="black", linewidth=1
        )
        ax.set_xticks([0, 1], ["Исходная", "После обучения"])
        ax.set_ylim(0, 13.5)
        ax.set_yticks([0, 3, 6, 9, 12])
        ax.set_ylabel("Число примеров")
        ax.set_title(title, fontweight="bold")

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.25,
                str(value),
                ha="center",
                fontweight="bold",
            )

    output = ROOT / "results/horizon_control"

    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            output / f"control_comparison.{extension}", dpi=300, facecolor="white"
        )

    plt.close(figure)
    (ROOT / "report/qa/презентация/images/control_comparison.png").write_bytes(
        (output / "control_comparison.png").read_bytes()
    )


if __name__ == "__main__":
    main()
