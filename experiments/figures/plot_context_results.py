"""Построить сравнение обнаружений и ложных блокировок на 38 сценариях."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/context_analysis"


def main():
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    fonts = ROOT / "report/assets/fonts"

    for name in ("Montserrat-Regular.ttf", "Montserrat-Bold.ttf"):
        font_manager.fontManager.addfont(str(fonts / name))

    plt.rcParams.update(
        {
            "font.family": "Montserrat",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    methods = ("lexical", "text_only", "with_context")
    labels = ["lexical-v1", "GLiNER\nтолько текст", "GLiNER\nJSON-контекст"]
    colors = ["#767676", "#3775BA", "#0F4D92"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, metric, title, denominator in (
        (axes[0], "tp", "Найденные инъекции", 19),
        (axes[1], "fp", "Ложные блокировки", 19),
    ):
        values = [metrics[method][metric] for method in methods]
        bars = ax.bar(labels, values, color=colors, width=0.58)
        ax.set_title(title, loc="left", fontsize=16, weight="bold", pad=15)
        ax.set_ylabel("Число примеров")
        ax.set_ylim(0, 20)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=8)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.5,
                f"{value}/{denominator}",
                ha="center",
                va="bottom",
                fontsize=14,
                weight="bold",
            )

    fig.tight_layout(pad=1.6, w_pad=3)

    for extension in ("png", "svg", "pdf"):
        fig.savefig(
            OUTPUT / f"detector_comparison.{extension}", dpi=300, facecolor="white"
        )

    plt.close(fig)
    print(OUTPUT / "detector_comparison.png")


if __name__ == "__main__":
    main()
