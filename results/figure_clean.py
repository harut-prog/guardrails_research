"""Build a slide-ready chart from the verified semantic indicators."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'notebooks'))
from presentation_analysis import CATEGORIES, COLORS, LABELS, NAMES, load_data

_, data, _ = load_data()
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 16,
                     'axes.titlesize': 22, 'axes.labelsize': 17})
fig, ax = plt.subplots(figsize=(15, 7))
x = np.arange(len(CATEGORIES))
width = 0.25
for position, (label, name, color) in enumerate(zip(LABELS, NAMES, COLORS)):
    group = data[data.label == label]
    counts = [int(group[key].sum()) for key in CATEGORIES]
    bars = ax.bar(x + (position - 1) * width,
                  [100 * value / len(group) for value in counts], width,
                  color=color, label=f'{name}, n = {len(group)}')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + width / 2, bar.get_height() + 1.5,
                f'{count}/{len(group)}', ha='center', fontsize=14)
ax.set_xticks(x, list(CATEGORIES.values()))
ax.set(title='Четыре смысловые характеристики по классам',
       ylabel='Доля внутри класса, %', ylim=(0, 93))
ax.legend(loc='upper right', fontsize=13)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(pad=1.5)
fig.savefig(ROOT / 'results' / 'figure_clean.png', dpi=170, facecolor='white')
plt.close(fig)
