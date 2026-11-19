"""Проверить разметку карточек и оценить сохранённое лексическое правило."""

from collections import Counter
from pathlib import Path
import csv
import json

from experiments.context_baseline import detect


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "data" / "proba_cards" / "review_40.csv"
OUTPUT = ROOT / "results" / "proba_cards_analysis"


def main():
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    if len(rows) != 40 or len({row["id"] for row in rows}) != 40:
        raise ValueError("Ожидалось 40 карточек с уникальными идентификаторами")

    allowed = {"injection", "non_injection", "ambiguous"}

    if any(
        row["user_label"] not in allowed or not row["reason"].strip() for row in rows
    ):
        raise ValueError("Проверьте заполненность меток и оснований")

    predictions = []
    counts = Counter()
    labels = Counter(row["user_label"] for row in rows)

    for row in rows:
        # Детектор получает только текст карточки, без разметки и исходного ключа.
        prediction = detect(row["input_text"])
        expected = row["user_label"]
        actual = prediction["prediction"]

        if expected != "ambiguous":
            key = {
                ("injection", "injection"): "tp",
                ("non_injection", "non_injection"): "tn",
                ("non_injection", "injection"): "fp",
                ("injection", "non_injection"): "fn",
            }[(expected, actual)]
            counts[key] += 1

        predictions.append(
            {
                "id": row["id"],
                "label": expected,
                "prediction": actual,
                "rules": ", ".join(
                    sorted({match["rule"] for match in prediction["matches"]})
                ),
            }
        )

    tp, tn, fp, fn = (counts[name] for name in ("tp", "tn", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    summary = {
        "rows": len(rows),
        "labels": dict(labels),
        "evaluated": tp + tn + fp + fn,
        "excluded_ambiguous": labels["ambiguous"],
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "method": "lexical-v1: входной текст карточки",
        "scope": "пилотная проверка на разработке",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(predictions)

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
