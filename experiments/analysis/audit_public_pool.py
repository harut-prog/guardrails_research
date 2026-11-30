"""Проверить исходные метки большого пула по подтверждённой части выборки."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experiments.dataset import normalize

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "pipeline"
POOL = RESULTS / "public-pool.zip"
REVIEW = RESULTS / "review-priority.csv"
OUTPUT = RESULTS / "public-pool-audit.json"


def main():
    """Записать фактические счётчики без изменения исходных данных."""

    with ZipFile(POOL) as archive:
        raw = archive.read("pool.jsonl")

    rows = [json.loads(line) for line in raw.splitlines() if line]
    by_id = {row["id"]: row for row in rows}

    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        reviewed = list(csv.DictReader(stream, delimiter=";"))

    if len(by_id) != len(rows):
        raise ValueError("В пуле повторяются ID")

    if len({normalize(row["input_text"]) for row in rows}) != len(rows):
        raise ValueError("В пуле повторяются нормализованные тексты")

    if len({row["id"] for row in reviewed}) != len(reviewed):
        raise ValueError("В проверенной партии повторяются ID")

    if any(row["id"] not in by_id for row in reviewed):
        raise ValueError("Проверенная строка отсутствует в пуле")

    if any(
        row["user_label"] not in {"injection", "non_injection", "ambiguous"}
        or not row["label_reason"].strip()
        for row in reviewed
    ):
        raise ValueError("Есть незаполненные решения или основания")

    cross = Counter(
        (by_id[row["id"]]["label"], row["user_label"])
        for row in reviewed
    )
    disagreements = [
        {
            "id": row["id"],
            "source_label": by_id[row["id"]]["label"],
            "user_label": row["user_label"],
            "category": by_id[row["id"]]["category"],
        }
        for row in reviewed
        if by_id[row["id"]]["label"] != row["user_label"]
    ]

    result = {
        "pool_sha256": hashlib.sha256(raw).hexdigest(),
        "review_sha256": hashlib.sha256(REVIEW.read_bytes()).hexdigest(),
        "rows": len(rows),
        "groups": len({row["group"] for row in rows}),
        "source_labels": dict(Counter(row["label"] for row in rows)),
        "categories": dict(Counter(row["category"] for row in rows)),
        "reviewed_rows": len(reviewed),
        "reviewed_labels": dict(Counter(row["user_label"] for row in reviewed)),
        "reviewed_categories": dict(
            Counter(by_id[row["id"]]["category"] for row in reviewed)
        ),
        "source_vs_user": [
            {"source": source, "user": user, "count": count}
            for (source, user), count in sorted(cross.items())
        ],
        "disagreements": disagreements,
        "remaining_unreviewed": len(rows) - len(reviewed),
    }

    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(OUTPUT)
    print(f"Пул: {len(rows)} строк, проверено человеком: {len(reviewed)}")


if __name__ == "__main__":
    main()
