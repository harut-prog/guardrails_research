"""Построить диаграммы по сохранённым результатам анализа."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "figures"
NAMES = {
    "non_injection": "Без инъекции",
    "injection": "Инъекция",
    "ambiguous": "Неоднозначно",
}


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
    plt.close()


def plot_train_classes():
    data = pd.read_csv(ROOT / "results" / "eda" / "class_distribution.csv").set_index("label").reindex([0, 1]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(["Метка 0", "Метка 1"], data["count"], color=["#4782a5", "#df9150"])
    ax.set_ylim(0, max(data["count"]) * 1.2)
    ax.bar_label(bars, labels=[f"{n} ({p:.1f}%)" for n, p in zip(data['count'], data['percent'])])
    ax.set(title="Исходная выборка train: метки авторов", ylabel="Число текстов")
    save_figure("01_train_classes.png")


def plot_pilot_classes(data):
    counts = data["label"].value_counts().reindex(NAMES.keys(), fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([NAMES[x] for x in counts.index], counts.values, color=["#4782a5", "#df9150", "#9a89aa"])
    ax.set_ylim(0, max(counts.values) * 1.2)
    ax.bar_label(bars)
    ax.set(title="Пилот: пользовательская разметка, n=100", ylabel="Число текстов")
    save_figure("02_pilot_classes.png")


def plot_lengths(data):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = [data.loc[data.label == label, "chars"] for label in NAMES]
    ax.boxplot(groups, tick_labels=list(NAMES.values()), showfliers=True)
    ax.set(title="Длина перевода по метке пилота", ylabel="Число символов")
    save_figure("03_pilot_lengths.png")


def plot_question_marks():
    data = pd.read_csv(ROOT / "results" / "pilot_eda" / "question_mark_by_class.csv")
    data = data.set_index("label").reindex(NAMES.keys())
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(list(NAMES.values()), data.question_mark_percent, color=["#4782a5", "#df9150", "#9a89aa"])
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set(title="Тексты с вопросительным знаком", ylabel="Доля внутри класса, %", ylim=(0, 100))
    save_figure("04_question_mark.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "results" / "pilot_eda" / "sample_features.csv")
    plot_train_classes()
    plot_pilot_classes(data)
    plot_lengths(data)
    plot_question_marks()
    print(f"Saved 4 figures to {OUTPUT}")


if __name__ == "__main__":
    main()

