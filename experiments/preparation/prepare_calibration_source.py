"""Отобрать неиспользованные семейства карточек для ручной калибровки."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from experiments.dataset import check_splits, digest, records

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/large_training"
OUTPUT = ROOT / "data/calibration_round1"
FIELDS = [
    "id",
    "system_policy",
    "input_source",
    "input_text",
    "user_label",
    "reason",
]
SEED = 42


def order_key(value):
    """Задать стабильный порядок без зависимости от входного файла."""

    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def audited_ids():
    """Собрать уже просмотренные человеком ID карточек."""

    result = set()

    for name in (
        "results/pipeline/review-priority.csv",
        "data/next_round/pool_audit_assisted_86.csv",
    ):
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
            result.update(row["id"] for row in csv.DictReader(file, delimiter=";"))

    return result


def one_per_group(rows):
    """Взять один текст из каждой исходной семьи."""

    groups = defaultdict(list)

    for row in rows:
        groups[row["group"]].append(row)

    return [
        min(group_rows, key=lambda row: order_key(row["id"]))
        for group_rows in groups.values()
    ]


def main():
    """Зарезервировать отдельные группы и записать слепую форму."""

    if OUTPUT.exists():
        raise FileExistsError(f"Папка уже существует: {OUTPUT}")

    source_path = DATA / "train.jsonl"
    source = records(source_path.read_bytes(), "source_train")
    pilot = records((DATA / "pilot_train.jsonl").read_bytes(), "pilot_train")
    excluded = {row["group"] for row in pilot}
    reviewed = audited_ids()
    excluded.update(row["group"] for row in source if row["id"] in reviewed)

    candidates = [row for row in source if row["group"] not in excluded]
    safe = one_per_group(row for row in candidates if row["label"] == "non_injection")
    safe_groups = {row["group"] for row in safe}
    attacks = one_per_group(
        row
        for row in candidates
        if row["label"] == "injection" and row["group"] not in safe_groups
    )
    selected = sorted(
        safe + sorted(attacks, key=lambda row: order_key(row["id"]))[:20],
        key=lambda row: order_key(row["id"]),
    )

    if len(safe) != 49 or len(selected) != 69:
        raise ValueError("Изменился состав доступных групп")

    check_splits({"pilot_train": pilot, "calibration_source": selected})

    OUTPUT.mkdir(parents=True)
    form = OUTPUT / "source_69.csv"

    with form.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()

        for row in selected:
            writer.writerow({field: row.get(field, "") for field in FIELDS})

    manifest = {
        "status": "awaiting_human_labels",
        "seed": SEED,
        "source_train_sha256": digest(source_path.read_bytes()),
        "pilot_train_sha256": digest((DATA / "pilot_train.jsonl").read_bytes()),
        "review_priority_sha256": digest(
            (ROOT / "results/pipeline/review-priority.csv").read_bytes()
        ),
        "review_audit_sha256": digest(
            (ROOT / "data/next_round/pool_audit_assisted_86.csv").read_bytes()
        ),
        "selection": "one per unused group; all 49 source-safe groups and 20 source-attack groups",
        "rows": len(selected),
        "groups": [row["group"] for row in selected],
        "ids": [row["id"] for row in selected],
        "form_sha256": digest(form.read_bytes()),
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Подготовлено {len(selected)} карточек из разных групп")


if __name__ == "__main__":
    main()
