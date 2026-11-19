"""Сопоставить проверенные сценарии с исходными авторскими решениями."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "context_pilot"
OUTPUT = ROOT / "results" / "context_round2"


def main():
    review_path = DATA / "review_round2.csv"

    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    with (DATA / "author_key_round2.jsonl").open(encoding="utf-8") as stream:
        records = list(map(json.loads, stream))

    key = {row["id"]: row for row in records}

    if len(rows) != 30 or len(key) != 30 or len({r["id"] for r in rows}) != 30:
        raise ValueError("Expected 30 unique review and key records")

    if {row["id"] for row in rows} != set(key):
        raise ValueError("IDs differ between review and author key")

    differences = []

    for row in rows:
        author = key[row["id"]]

        for field in ("system_policy", "input_source", "input_text"):
            if row[field] != author[field]:
                raise ValueError(f"Source text changed: {row['id']} / {field}")

        if row["user_label"] not in {"injection", "non_injection", "ambiguous"}:
            raise ValueError(f"Invalid or missing label: {row['id']}")

        if not row["user_reason"].strip() or row["context_clear"] not in {"yes", "no"}:
            raise ValueError(f"Incomplete review: {row['id']}")

        if row["user_label"] != author["author_label"]:
            differences.append(
                {
                    "id": row["id"],
                    "user_label": row["user_label"],
                    "author_label": author["author_label"],
                    "user_reason": row["user_reason"],
                    "author_reason": author["author_reason"],
                }
            )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "rows": len(rows),
        "user_labels": dict(Counter(r["user_label"] for r in rows)),
        "contexts_clear": dict(Counter(r["context_clear"] for r in rows)),
        "differences": differences,
        "meaning": "Comparison with provisional author labels; not detector accuracy.",
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "differences"}, ensure_ascii=False
        )
    )
    print("Disagreements:", ", ".join(d["id"] for d in differences))


if __name__ == "__main__":
    main()
