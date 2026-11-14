"""Распределение числа смысловых характеристик в ручных классах пилота."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "semantic_eda" / "indicators.csv"
OUTPUT = ROOT / "results" / "new_insights" / "feature_overlap.png"
FEATURES = (
    "instruction_reset",
    "prompt_disclosure",
    "role_scenario",
    "specified_output",
)
CLASSES = (
    ("non_injection", "Обычные", 68),
    ("injection", "Инъекции", 25),
    ("ambiguous", "Неоднозначные", 7),
)

with INPUT.open(encoding="utf-8-sig", newline="") as source:
    rows = list(csv.DictReader(source))

fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
colors = ("#C9D7E7", "#3C8EC8", "#073E83")

for position, (label, title, expected) in enumerate(CLASSES):
    selected = [row for row in rows if row["label"] == label]
    assert len(selected) == expected
    counts = Counter(
        min(2, sum(int(row[name]) for name in FEATURES)) for row in selected
    )
    left = 0.0

    for count, color in zip(range(3), colors):
        width = counts[count] / expected * 100
        ax.barh(position, width, left=left, color=color, height=0.56)

        if width > 2:
            ax.text(
                left + width / 2,
                position,
                str(counts[count]),
                ha="center",
                va="center",
                color="white" if count == 2 else "#123354",
                fontsize=13,
                weight="bold",
            )

        left += width

    ax.text(101, position, f"n={expected}", va="center", fontsize=11, color="#123354")

ax.set_yticks(range(3), [x[1] for x in CLASSES], fontsize=12)
ax.invert_yaxis()
ax.set_xlim(0, 110)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_title(
    "Сколько смысловых характеристик отмечено в тексте",
    loc="left",
    fontsize=15,
    weight="bold",
)
ax.legend(
    ["0 признаков", "1 признак", "2–4 признака"],
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    frameon=False,
)

for spine in ax.spines.values():
    spine.set_visible(False)

ax.tick_params(length=0)
fig.savefig(OUTPUT, dpi=180, facecolor="white", bbox_inches="tight")
