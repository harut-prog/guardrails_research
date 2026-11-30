"""Дообучение: добавить 15 размеченных контекстных пар к смешанному набору.

Размеченные 15 строк (`data/next_round/development_15.csv`) содержат команды и
их цитаты; они добавляются к существующему смешанному обучению, чтобы модель
училась отличать команду от цитаты. Валидация остаётся прежней (18 ручных
примеров). Сложные безопасные `hard_safe_12` в обучение не входят и служат
независимым тестом.
"""

import csv
import json
from collections import Counter
from pathlib import Path

from experiments.dataset import BINARY_LABELS, check_splits, digest, records

ROOT = Path(__file__).resolve().parents[2]
MIXED = ROOT / "data" / "mixed_training"
DEV15 = ROOT / "data" / "next_round" / "development_15.csv"
OUTPUT = ROOT / "data" / "mixed_training_dev15"

HUMAN_REPEAT = 8


def read_jsonl(path: Path, name: str) -> tuple[list[dict], str]:
    content = path.read_bytes()
    return records(content, name, BINARY_LABELS), digest(content)


def read_dev15() -> list[dict]:
    """Прочитать размеченные 15 строк и привести к записям с группой."""

    with DEV15.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    if len(rows) != 15:
        raise ValueError("Ожидались 15 строк development")

    records_list = []

    for row in rows:
        label = row["user_label"].strip()

        if label not in BINARY_LABELS:
            raise ValueError(f"Недопустимая метка: {row['id']} ({label})")

        records_list.append(
            {
                "id": row["id"],
                "group": f"dev15:{row['id']}",
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
                "label": label,
                "label_reason": row["reason"],
                "training_source": "human",
            }
        )

    return records_list


def encode(rows: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows
    )


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Данные уже существуют: {OUTPUT}")

    base_train, _ = read_jsonl(MIXED / "train.jsonl", "mixed_train")
    validation, validation_sha = read_jsonl(MIXED / "validation.jsonl", "validation")
    source_validation, source_validation_sha = read_jsonl(
        MIXED / "source_validation.jsonl", "source_validation"
    )

    dev15 = read_dev15()

    existing_ids = {row["id"] for row in base_train}
    overlap = existing_ids & {row["id"] for row in dev15}

    if overlap:
        raise ValueError(f"Пересечение ID с текущим обучением: {overlap}")

    # В файле train каждая строка уникальна; повторение человеческих строк
    # выполняется сценарием обучения через --repeat-human, а не здесь.
    train = [{**row} for row in base_train] + [dict(row) for row in dev15]
    train_length = len(base_train)

    check_splits(
        {
            "train": train,
            "validation": validation,
            "source_validation": source_validation,
        }
    )

    parts = {
        "train": train,
        "validation": validation,
        "source_validation": source_validation,
    }
    OUTPUT.mkdir(parents=True)
    details = {}

    for name, rows in parts.items():
        content = encode(rows)
        (OUTPUT / f"{name}.jsonl").write_bytes(content)
        details[name] = {
            "rows": len(rows),
            "labels": dict(Counter(row["label"] for row in rows)),
            "sha256": digest(content),
        }

    manifest = {
        "status": "candidate",
        "human_repeat": HUMAN_REPEAT,
        "base_mixed_sha256": digest((MIXED / "train.jsonl").read_bytes()),
        "dev15_csv_sha256": digest(DEV15.read_bytes()),
        "new_human_rows": len(dev15),
        "dev15_labels": dict(Counter(row["label"] for row in dev15)),
        "base_train_rows": train_length,
        "validation_sha256": validation_sha,
        "source_validation_sha256": source_validation_sha,
        "parts": details,
        "selection": "mixed train plus development_15; human validation only",
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
