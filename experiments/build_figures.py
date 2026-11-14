"""Построить два графика пилотной выборки со шрифтом Montserrat."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import presentation_analysis as analysis

font_manager.fontManager.addfont(
    str(ROOT / "report" / "assets" / "fonts" / "Montserrat-Regular.ttf")
)
font_manager.fontManager.addfont(
    str(ROOT / "report" / "assets" / "fonts" / "Montserrat-Bold.ttf")
)
plt.rcParams.update(
    {
        "font.family": "Montserrat",
        "font.size": 16,
        "axes.titlesize": 22,
        "axes.labelsize": 17,
    }
)
analysis.OUTPUT = ROOT / "results" / "montserrat_figures"
_, data, _ = analysis.load_data()
analysis.length_boxplots(data)

fig, ax = plt.subplots(figsize=(15, 7))
x = np.arange(len(analysis.CATEGORIES))
width = 0.25

for pos, (label, name, color) in enumerate(
    zip(analysis.LABELS, analysis.NAMES, analysis.COLORS)
):
    group = data[data.label == label]
    counts = [int(group[key].sum()) for key in analysis.CATEGORIES]
    bars = ax.bar(
        x + (pos - 1) * width,
        [100 * n / len(group) for n in counts],
        width,
        color=color,
        label=f"{name}, n = {len(group)}",
    )

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + width / 2,
            bar.get_height() + 1.5,
            f"{count}/{len(group)}",
            ha="center",
            fontsize=14,
        )

ax.set_xticks(x, list(analysis.CATEGORIES.values()))
ax.set(
    title="Четыре смысловые характеристики по классам",
    ylabel="Доля внутри класса, %",
    ylim=(0, 93),
)
ax.legend(loc="upper right", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=1.5)
fig.savefig(
    analysis.OUTPUT / "04_semantic_characteristics.png", dpi=170, facecolor="white"
)
plt.close(fig)
