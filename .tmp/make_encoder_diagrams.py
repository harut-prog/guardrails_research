"""Схемы энкодеров для слайдов 9 и 14. Подписи на русском языке."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma\report\assets\schemes")
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#132744"
BLUE = "#0054A9"
LIGHT = "#E8F0F8"
MID = "#B9CFE6"
GRAY = "#435367"

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 13


def box(ax, x, y, w, h, text, face=LIGHT, edge=BLUE, size=13, bold=False, color=NAVY):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.6, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=size,
        fontweight="bold" if bold else "normal", color=color,
        linespacing=1.2,
    )
    return patch


def arrow(ax, x1, y1, x2, y2, color=BLUE):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=16,
        linewidth=1.8, color=color, shrinkA=2, shrinkB=2,
    ))


def horizon():
    fig, ax = plt.subplots(figsize=(12.8, 5.6), dpi=220)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    box(ax, 0.15, 2.05, 1.85, 1.5, "Входные\nтокены", size=14)
    box(ax, 2.25, 1.95, 2.15, 1.7, "Эмбеддинги\nи позиции", size=14)
    arrow(ax, 2.0, 2.8, 2.25, 2.8)

    sx, sy, sw, sh = 4.7, 0.65, 3.8, 4.25
    ax.add_patch(FancyBboxPatch(
        (sx, sy), sw, sh,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=2.0, edgecolor=NAVY, facecolor="white",
    ))
    ax.text(sx + sw / 2, sy + sh - 0.30, "Энкодер ModernBERT",
            ha="center", va="center", fontsize=16, fontweight="bold", color=NAVY)
    ax.text(sx + sw / 2, sy + sh - 0.62, "22 блока, размерность 384",
            ha="center", va="center", fontsize=13, color=GRAY)

    inner_x, inner_w = sx + 0.25, sw - 0.5
    rows = [
        (3.10, "Многоголовое\nвнимание"),
        (2.40, "Сложение\nи нормализация"),
        (1.70, "Полносвязный\nслой"),
        (1.00, "Сложение\nи нормализация"),
    ]
    for y, label in rows:
        box(ax, inner_x, y, inner_w, 0.58, label, size=12)
    for i in range(3):
        arrow(ax, sx + sw / 2, rows[i][0], sx + sw / 2, rows[i + 1][0] + 0.58)

    arrow(ax, 4.4, 2.8, 4.7, 2.8)
    arrow(ax, 8.5, 2.8, 8.75, 2.8)

    box(ax, 8.75, 2.0, 1.8, 1.6, "Среднее\nпо токенам\nс маской", size=13)
    arrow(ax, 10.55, 2.8, 10.8, 2.8)
    box(ax, 10.8, 2.0, 1.8, 1.6, "Голова:\nдва логита", size=13)
    arrow(ax, 11.7, 2.0, 11.7, 1.55)
    ax.text(11.7, 1.22, "оценка инъекции", ha="center", va="center",
            fontsize=13, color=GRAY)

    ax.text(6.4, 0.15, "Дообучали два последних блока и классификационную голову",
            ha="center", va="center", fontsize=13, color=GRAY)

    fig.savefig(OUT / "horizon_encoder_ru.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def wolf():
    fig, ax = plt.subplots(figsize=(13.0, 4.4), dpi=220)
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    box(ax, 0.15, 1.25, 1.9, 1.9, "Входной\nтекст", size=14)
    arrow(ax, 2.05, 2.2, 2.3, 2.2)
    box(ax, 2.3, 1.25, 2.1, 1.9, "Токенизация", size=14)
    arrow(ax, 4.4, 2.2, 4.65, 2.2)

    sx, sw = 4.65, 3.5
    ax.add_patch(FancyBboxPatch(
        (sx, 0.55), sw, 3.3,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=2.0, edgecolor=NAVY, facecolor="white",
    ))
    ax.text(sx + sw / 2, 3.50, "Энкодер mmBERT-small", ha="center", va="center",
            fontsize=15, fontweight="bold", color=NAVY)
    ax.text(sx + sw / 2, 3.18, "компактный двунаправленный", ha="center", va="center",
            fontsize=12, color=GRAY)
    for i, label in enumerate(("Внимание", "Нормализация", "Полносвязный слой")):
        box(ax, sx + 0.25, 2.25 - i * 0.62, sw - 0.5, 0.48, label, size=12,
            face="white" if i == 2 else LIGHT)
    arrow(ax, sx + sw / 2, 2.25, sx + sw / 2, 2.13)
    arrow(ax, sx + sw / 2, 1.63, sx + sw / 2, 1.51)

    arrow(ax, 8.15, 2.2, 8.4, 2.2)
    box(ax, 8.4, 1.25, 2.0, 1.9, "Голова:\nдва класса", size=14)
    arrow(ax, 10.4, 2.2, 10.65, 2.2)
    box(ax, 10.65, 1.25, 2.2, 1.9, "Вероятность\nинъекции", size=14, bold=True)

    ax.text(6.4, 0.15, "Модель получает только внешний текст, без доверенной задачи",
            ha="center", va="center", fontsize=13, color=GRAY)

    fig.savefig(OUT / "wolf_encoder_ru.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    horizon()
    wolf()
    print("saved", OUT)
