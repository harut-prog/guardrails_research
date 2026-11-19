"""Пересчитать категории модели для пропущенных контекстных инъекций."""

from collections import Counter
from pathlib import Path
import csv
import json


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "data" / "context_pilot"
PREDICTIONS = (
    ROOT
    / "results"
    / "context_experiment"
    / "20261114T151044264633Z"
    / "predictions.jsonl"
)
OUTPUT = ROOT / "results" / "context_analysis" / "missed_raw_categories.json"


def main():
    labels = {}

    for name in ("review.csv", "review_round2.csv"):
        with (REVIEW / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                labels[row["id"]] = row["user_label"]

    counts = Counter()

    for line in PREDICTIONS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        result = row["with_context"]

        if labels[row["id"]] != "injection" or result["prediction"] != "non_injection":
            continue

        categories = result["raw_response"]["adversarial"]
        counts[", ".join(sorted(categories))] += 1

    result = {"misses": sum(counts.values()), "categories": dict(counts)}
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
