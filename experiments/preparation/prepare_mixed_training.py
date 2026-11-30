"""Смешать карточки источника с подтверждёнными контекстными примерами."""

import json
from collections import Counter
from pathlib import Path

from experiments.dataset import BINARY_LABELS, check_splits, digest, records

ROOT = Path(__file__).resolve().parents[2]
LARGE = ROOT / "data" / "large_training"
HUMAN = ROOT / "data" / "adaptation_round2"
OUTPUT = ROOT / "data" / "mixed_training"


def read(path, name):
    """Загрузить закреплённую часть с проверкой формата."""

    content = path.read_bytes()
    return records(content, name, BINARY_LABELS), digest(content)


def encode(rows):
    """Сохранить строки без изменения текстов и меток."""

    return b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        for row in rows
    )


def main():
    """Создать обучающую часть и две раздельные части проверки."""

    if OUTPUT.exists():
        raise FileExistsError(f"Данные уже существуют: {OUTPUT}")

    source_train, source_sha = read(LARGE / "pilot_train.jsonl", "source_train")
    human_train, human_sha = read(HUMAN / "train.jsonl", "human_train")
    validation, validation_sha = read(HUMAN / "validation.jsonl", "validation")
    source_validation, source_validation_sha = read(
        LARGE / "validation.jsonl", "source_validation"
    )

    train = [
        {**row, "training_source": "source"}
        for row in source_train
    ] + [
        {**row, "training_source": "human"}
        for row in human_train
    ]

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
    source_hashes = {
        "source_train": source_sha,
        "human_train": human_sha,
        "human_validation": validation_sha,
        "source_validation": source_validation_sha,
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
        "human_repeat": 8,
        "source_parts_sha256": source_hashes,
        "parts": details,
        "selection": "human validation only; source validation is diagnostic",
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
