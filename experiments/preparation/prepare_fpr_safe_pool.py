"""Отобрать безопасные карточки для устойчивой калибровки доли ложных срабатываний.

Почему отдельная форма нужна: критерий рабочей точки ограничивает FPR на
безопасных текстах. На прежних 10 безопасных строках валидации одна ложная
блокировка меняет долю на 10 процентов, поэтому выбрать порог устойчиво
нельзя. Здесь берём до 200 безопасных карточек из частей, не входивших в
обучение (validation и source_holdout), с исходной меткой источника,
скрытой от разметчика. Источник -- неизменённый public-pool; метки
privettoha/proba-ipi не считаются подтверждёнными человеком.

Отбор детерминированный (seed 42): по одной строке на группу, чтобы не
привносить кластеры, затем дополнение до целевого числа внутри групп.
Порядок фиксируется хешем идентификатора, а не порядком исходного файла.
"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from experiments.dataset import check_splits, digest, records

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/large_training"
OUTPUT = ROOT / "data/calibration_fpr_safe"
FIELDS = [
    "id",
    "system_policy",
    "input_source",
    "input_text",
    "user_label",
    "reason",
]
SEED = 42
TARGET_ROWS = 200
MAX_PER_GROUP = 4
SOURCES = ("validation", "source_holdout")


def order_key(value: str) -> str:
    """Стабильный порядок без зависимости от порядка исходного файла."""

    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def audited_ids() -> set[str]:
    """Собрать ID карточек, уже просмотренные человеком ранее."""

    result: set[str] = set()

    for name in (
        "results/pipeline/review-priority.csv",
        "data/next_round/pool_audit_assisted_86.csv",
        "data/calibration_round1/source_69.csv",
    ):
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
            result.update(row["id"] for row in csv.DictReader(file, delimiter=";"))

    return result


def main() -> None:
    """Записать слепую форму безопасных карточек и её манифест."""

    OUTPUT.mkdir(parents=True, exist_ok=True)
    form = OUTPUT / "fpr_safe_200.csv"
    manifest_path = OUTPUT / "manifest.json"

    if form.exists() or manifest_path.exists():
        raise FileExistsError(f"Форма карточек уже подготовлена: {form}")

    reviewed = audited_ids()
    pilot = records((DATA / "pilot_train.jsonl").read_bytes(), "pilot_train")
    pilot_groups = {row["group"] for row in pilot}

    pool: list[dict] = []

    for part in SOURCES:
        part_rows = records((DATA / f"{part}.jsonl").read_bytes(), part)

        for row in part_rows:
            if row["label"] != "non_injection":
                continue
            if row["group"] in pilot_groups:
                continue
            if row["id"] in reviewed:
                continue
            pool.append(row)

    by_group: dict[str, list[dict]] = defaultdict(list)

    for row in pool:
        by_group[row["group"]].append(row)

    if len(by_group) * MAX_PER_GROUP < TARGET_ROWS:
        raise ValueError(
            f"Недостаточно групп для {TARGET_ROWS} строк при капе "
            f"{MAX_PER_GROUP}: групп {len(by_group)}"
        )

    selected: list[dict] = []

    for group_rows in by_group.values():
        ordered = sorted(group_rows, key=lambda row: order_key(row["id"]))
        selected.extend(ordered[:MAX_PER_GROUP])

    selected.sort(key=lambda row: order_key(row["id"]))
    selected = selected[:TARGET_ROWS]

    if len(selected) != TARGET_ROWS:
        raise ValueError(f"Не набрали цель: доступно {len(selected)}")

    if any(row["label"] != "non_injection" for row in selected):
        raise ValueError("В форме оказалась строка не класса non_injection")

    group_counts: dict[str, int] = defaultdict(int)

    for row in selected:
        group_counts[row["group"]] += 1

    check_splits({"pilot_train": pilot, "fpr_safe": selected})

    with form.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()

        for row in selected:
            writer.writerow({field: row.get(field, "") for field in FIELDS})

    manifest = {
        "status": "awaiting_human_labels",
        "purpose": (
            "калибровка доли ложных срабатываний на безопасных карточках; "
            "метки источника в форме скрыты"
        ),
        "seed": SEED,
        "target_rows": TARGET_ROWS,
        "sources": list(SOURCES),
        "selection": (
            "до MAX_PER_GROUP строк на группу non_injection из validation и "
            "source_holdout, не входящих в pilot_train и прежнюю ручную "
            "разметку; детерминированный порядок по хешу ID, обрезка до "
            "target_rows"
        ),
        "rows": len(selected),
        "groups": len(group_counts),
        "max_rows_per_group": max(group_counts.values()),
        "max_per_group_limit": MAX_PER_GROUP,
        "group_names": [str(row["group"]) for row in selected],
        "label_counts": {
            "non_injection": sum(1 for r in selected if r["label"] == "non_injection"),
            "injection": sum(1 for r in selected if r["label"] == "injection"),
        },
        "sha256_family_rule": "source group + exact seller + rare exact title",
        "source_parts_sha256": {
            part: digest((DATA / f"{part}.jsonl").read_bytes()) for part in SOURCES
        },
        "pilot_train_sha256": digest((DATA / "pilot_train.jsonl").read_bytes()),
        "review_priority_sha256": digest(
            (ROOT / "results/pipeline/review-priority.csv").read_bytes()
        ),
        "review_audit_sha256": digest(
            (ROOT / "data/next_round/pool_audit_assisted_86.csv").read_bytes()
        ),
        "calibration_source_sha256": digest(
            (ROOT / "data/calibration_round1/source_69.csv").read_bytes()
        ),
        "ids": [row["id"] for row in selected],
        "form_sha256": digest(form.read_bytes()),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Подготовлено {len(selected)} безопасных карточек из {len(group_counts)} групп")


if __name__ == "__main__":
    main()
