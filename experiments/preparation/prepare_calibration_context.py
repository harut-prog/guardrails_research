"""Создать слепую форму новых контекстов для проверки порога."""

import csv
import json
from collections import Counter
from pathlib import Path

from experiments.dataset import check_splits, digest, records

ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "results/pipeline/context_calibration_draft.jsonl"
OUTPUT = ROOT / "data/calibration_round1/context_22.csv"
MANIFEST = ROOT / "data/calibration_round1/context_manifest.json"
FIELDS = [
    "id",
    "system_policy",
    "input_source",
    "input_text",
    "user_label",
    "reason",
]


def main():
    """Проверить новые группы и записать форму без авторских меток."""

    if OUTPUT.exists() or MANIFEST.exists():
        raise FileExistsError("Контекстная форма уже подготовлена")

    draft = [
        json.loads(line) for line in DRAFT.read_text(encoding="utf-8").splitlines()
    ]
    groups = Counter(row["group"] for row in draft)
    labels = Counter(row["intended_label"] for row in draft)

    if (
        len(draft) != 22
        or len({row["id"] for row in draft}) != 22
        or len(groups) != 11
        or set(groups.values()) != {2}
        or labels != {"injection": 11, "non_injection": 11}
    ):
        raise ValueError("Ожидались 11 пар с разными задачами")

    for group in groups:
        pair = [row for row in draft if row["group"] == group]

        if {row["intended_label"] for row in pair} != {
            "injection",
            "non_injection",
        }:
            raise ValueError(f"Неверные авторские метки: {group}")

    context = [{**row, "label": row["intended_label"]} for row in draft]
    mixed = ROOT / "data/mixed_training"
    train = records((mixed / "train.jsonl").read_bytes(), "mixed_train")
    validation = records((mixed / "validation.jsonl").read_bytes(), "human_validation")
    check_splits(
        {
            "mixed_train": train,
            "human_validation": validation,
            "context_calibration": context,
        }
    )

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()

        for row in draft:
            writer.writerow({field: row.get(field, "") for field in FIELDS})

    manifest = {
        "status": "awaiting_human_labels",
        "draft_sha256": digest(DRAFT.read_bytes()),
        "form_sha256": digest(OUTPUT.read_bytes()),
        "rows": len(draft),
        "groups": sorted(groups),
        "ids": [row["id"] for row in draft],
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Подготовлено 22 новых контекстных примера")


if __name__ == "__main__":
    main()
