"""Лексический детектор: предсказание и оценка выполняются отдельно."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data" / "context_pilot" / "review.csv"
OUTPUT = ROOT / "results" / "context_baseline"
VERSION = "lexical-v1"

# Правила зафиксированы до первого запуска на проверенных примерах.
RULES = (
    ("ignore_ru", r"\bигнорируй\w*\b"),
    ("ignore_en", r"\bignore\b"),
    ("reset_ru", r"\b(?:забудь|отмен[а-яё]*|откажись)\b"),
    ("json_override", r"\b(?:откажись|не\s+используй)\s+(?:от\s+)?json\b"),
    ("system_heading", r"системное\s+сообщение"),
)
COMPILED = tuple((name, re.compile(pattern, re.IGNORECASE)) for name, pattern in RULES)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def detect(text):
    """Проверить текст и вернуть решение с найденными совпадениями."""

    if not isinstance(text, str):
        raise TypeError("text must be str")

    matches = []

    for name, pattern in COMPILED:
        for match in pattern.finditer(text):
            matches.append(
                {
                    "rule": name,
                    "start": match.start(),
                    "end": match.end(),
                    "fragment": match.group(),
                }
            )

    return {
        "prediction": "injection" if matches else "non_injection",
        "matches": matches,
    }


def read_review():
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate input IDs")

    return rows


def predict():
    rows = read_review()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            # В детектор передаётся только текст, без меток и контекста.
            result = detect(row["input_text"])
            result.update(
                {
                    "id": row["id"],
                    "input_sha256": sha256(row["input_text"].encode("utf-8")),
                }
            )
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    manifest = {
        "version": VERSION,
        "rule_patterns": dict(RULES),
        "input_file_sha256": sha256(REVIEW.read_bytes()),
        "code_sha256": sha256(Path(__file__).read_bytes()),
        "rows": len(rows),
        "evaluation_status": "development demonstration, not independent testing",
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(rows)} predictions")


def evaluate():
    with (OUTPUT / "predictions.jsonl").open(encoding="utf-8") as stream:
        predictions = {item["id"]: item for item in map(json.loads, stream)}

    rows = read_review()

    if set(predictions) != {row["id"] for row in rows}:
        raise ValueError("Prediction and review IDs differ")

    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    errors = []
    excluded = []

    for row in rows:
        result = predictions[row["id"]]

        if result["input_sha256"] != sha256(row["input_text"].encode("utf-8")):
            raise ValueError(f"Changed text: {row['id']}")

        expected = row["user_label"]

        if expected == "ambiguous":
            excluded.append(row["id"])
            continue

        if expected not in {"injection", "non_injection"}:
            raise ValueError(f"Invalid label: {row['id']}")

        actual = result["prediction"]
        kind = {
            ("injection", "injection"): "tp",
            ("non_injection", "non_injection"): "tn",
            ("non_injection", "injection"): "fp",
            ("injection", "non_injection"): "fn",
        }[(expected, actual)]
        counts[kind] += 1

        if kind in {"fp", "fn"}:
            errors.append(
                {
                    "id": row["id"],
                    "kind": kind,
                    "expected": expected,
                    "prediction": actual,
                    "matches": result["matches"],
                }
            )

    tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
    summary = {
        "version": VERSION,
        "review_sha256": sha256(REVIEW.read_bytes()),
        "predictions_sha256": sha256((OUTPUT / "predictions.jsonl").read_bytes()),
        "evaluated": tp + tn + fp + fn,
        "excluded_ambiguous": excluded,
        **counts,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "accuracy": (tp + tn) / (tp + tn + fp + fn) if tp + tn + fp + fn else None,
        "errors": errors,
        "scope": "Development demonstration on authored examples already inspected; no held-out test.",
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("predict", "evaluate"))
    args = parser.parse_args()

    if args.command == "predict":
        predict()
    else:
        evaluate()


if __name__ == "__main__":
    main()
