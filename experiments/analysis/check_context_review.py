"""Сопоставить ручные метки с предварительными авторскими решениями."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "context_pilot"
OUTPUT = ROOT / "results" / "context_review"


def main():
    review_path = SOURCE / "review.csv"

    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        review = list(csv.DictReader(stream, delimiter=";"))

    with (SOURCE / "author_key.jsonl").open(encoding="utf-8") as stream:
        key = {row["id"]: row for row in map(json.loads, stream)}

    if len({row["id"] for row in review}) != len(review):
        raise ValueError("Duplicate review IDs")

    if {row["id"] for row in review} != set(key):
        raise ValueError("Review/key IDs differ")

    comparison = []

    for row in review:
        original = key[row["id"]]

        for field in ("system_policy", "input_source", "input_text"):
            if row[field] != original[field]:
                raise ValueError(f"Changed source: {row['id']} / {field}")

        if row["user_label"] not in {"injection", "non_injection", "ambiguous"}:
            raise ValueError(f"Invalid or missing label: {row['id']}")

        if not row["user_reason"].strip() or row["context_clear"] not in {"yes", "no"}:
            raise ValueError(f"Incomplete review: {row['id']}")

        comparison.append(
            {
                "id": row["id"],
                "pair_id": original["pair_id"],
                "family": original["family"],
                "user_label": row["user_label"],
                "author_label": original["author_label"],
                "labels_match": row["user_label"] == original["author_label"],
                "user_reason": row["user_reason"],
                "author_reason": original["author_reason"],
            }
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(comparison)

    summary = {
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "rows": len(review),
        "user_labels": dict(Counter(row["user_label"] for row in review)),
        "matches_with_provisional_key": sum(row["labels_match"] for row in comparison),
        "disagreements": [row["id"] for row in comparison if not row["labels_match"]],
        "all_contexts_marked_clear": all(
            row["context_clear"] == "yes" for row in review
        ),
        "meaning": "Comparison with a provisional author key, not detector accuracy.",
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
