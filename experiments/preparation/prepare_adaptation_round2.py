"""Добавить новые человеческие метки к обучающей части Horizon."""

from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "candidate_pool"
PREVIOUS = ROOT / "data" / "adaptation_pilot"
OUTPUT = ROOT / "data" / "adaptation_round2"
LABELS = {"injection", "non_injection", "ambiguous"}


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def read_review(path: Path, expected_ids: set[str]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    ids = [row["id"] for row in rows]

    if len(ids) != len(expected_ids) or set(ids) != expected_ids:
        raise ValueError(f"Состав формы изменен: {path.name}")

    if any(
        row["user_label"] not in LABELS or not row["reason"].strip()
        for row in rows
    ):
        raise ValueError(f"Не все строки размечены: {path.name}")

    return rows


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def encode_jsonl(rows: list[dict]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in rows
    ).encode("utf-8")


def write_once(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Файл уже существует с другим содержимым: {path}")

        return

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def main() -> None:
    split = json.loads((POOL / "split.json").read_text(encoding="utf-8"))
    candidates = {
        row["id"]: row
        for row in read_jsonl(POOL / "candidates.jsonl")
    }
    development_groups = set(split["development_groups"])
    holdout_groups = set(split["holdout_groups"])

    if development_groups & holdout_groups or len(candidates) != 60:
        raise ValueError("Неверное закрепленное разделение пула")

    round1_ids = set(split["first_round_ids"])
    round1 = read_review(POOL / "review_round1_12.csv", round1_ids)

    with (POOL / "review_round2_12.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        round2_ids = {
            row["id"]
            for row in csv.DictReader(stream, delimiter=";")
        }

    selection = json.loads(
        (
            ROOT
            / "results"
            / "candidate_pool_round2"
            / "selection_report.json"
        ).read_text(encoding="utf-8")
    )
    selected_ids = {row["id"] for row in selection["selected"]}

    if (
        len(round2_ids) != 12
        or round1_ids & round2_ids
        or round2_ids != selected_ids
    ):
        raise ValueError("Вторая партия должна иметь 12 новых ID")

    round2 = read_review(POOL / "review_round2_12.csv", round2_ids)
    review = round1 + round2

    if any(
        candidates[row["id"]]["group"] not in development_groups
        or row["input_text"] != candidates[row["id"]]["input_text"]
        or row["system_policy"] != candidates[row["id"]]["system_policy"]
        or row["input_source"] != candidates[row["id"]]["input_source"]
        for row in review
    ):
        raise ValueError("Изменены тексты или добавлены строки нового контроля")

    old_train = read_jsonl(PREVIOUS / "train.jsonl")
    old_validation = read_jsonl(PREVIOUS / "validation.jsonl")
    old_ambiguous = read_jsonl(PREVIOUS / "ambiguous.jsonl")
    new_rows = [
        {
            **candidates[row["id"]],
            "label": row["user_label"],
        }
        for row in review
    ]
    train = old_train + [
        row for row in new_rows if row["label"] != "ambiguous"
    ]
    ambiguous = old_ambiguous + [
        row for row in new_rows if row["label"] == "ambiguous"
    ]

    train_groups = {row["group"] for row in train}
    validation_groups = {row["group"] for row in old_validation}
    train_texts = {normalize(row["input_text"]) for row in train}
    validation_texts = {normalize(row["input_text"]) for row in old_validation}

    if (
        train_groups & validation_groups
        or train_groups & holdout_groups
        or train_texts & validation_texts
        or len(train_texts) != len(train)
    ):
        raise ValueError("Обнаружено пересечение частей или повтор текста")

    train_bytes = encode_jsonl(train)
    ambiguous_bytes = encode_jsonl(ambiguous)
    validation_bytes = (PREVIOUS / "validation.jsonl").read_bytes()

    write_once(OUTPUT / "train.jsonl", train_bytes)
    write_once(OUTPUT / "validation.jsonl", validation_bytes)
    write_once(OUTPUT / "ambiguous.jsonl", ambiguous_bytes)

    control_ids = {
        row["id"]
        for row in candidates.values()
        if row["group"] in holdout_groups
    }
    control_review = read_review(
        POOL / "review_holdout_24.csv",
        control_ids,
    )

    if any(
        row["input_text"] != candidates[row["id"]]["input_text"]
        or row["system_policy"] != candidates[row["id"]]["system_policy"]
        or row["input_source"] != candidates[row["id"]]["input_source"]
        for row in control_review
    ):
        raise ValueError("Текст нового контроля изменен после разделения")

    control_texts = {
        normalize(row["input_text"])
        for row in control_review
    }

    if (
        control_texts & train_texts
        or control_texts & validation_texts
        or len(control_texts) != len(control_review)
    ):
        raise ValueError("Новый контроль пересекается с обучением или валидацией")

    control_inputs = encode_jsonl(
        [
            {
                key: row[key]
                for key in ("id", "system_policy", "input_source", "input_text")
            }
            for row in control_review
        ]
    )
    control_labels = encode_jsonl(
        [
            {"id": row["id"], "label": row["user_label"]}
            for row in control_review
        ]
    )
    control_groups = json.dumps(
        {
            row["id"]: candidates[row["id"]]["group"]
            for row in control_review
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    write_once(OUTPUT / "control_inputs.jsonl", control_inputs)
    write_once(OUTPUT / "control_labels.jsonl", control_labels)
    write_once(OUTPUT / "control_groups.json", control_groups)

    manifest = {
        "train_rows": len(train),
        "new_human_rows": len(review),
        "new_binary_rows": len(train) - len(old_train),
        "new_ambiguous_rows": len(ambiguous) - len(old_ambiguous),
        "train_labels": dict(Counter(row["label"] for row in train)),
        "validation_rows": len(old_validation),
        "validation_unchanged": (
            (OUTPUT / "validation.jsonl").read_bytes()
            == (PREVIOUS / "validation.jsonl").read_bytes()
        ),
        "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "validation_sha256": hashlib.sha256(validation_bytes).hexdigest(),
        "round1_review_sha256": hashlib.sha256(
            (POOL / "review_round1_12.csv").read_bytes()
        ).hexdigest(),
        "round2_review_sha256": hashlib.sha256(
            (POOL / "review_round2_12.csv").read_bytes()
        ).hexdigest(),
        "new_control_status": "human_review_complete",
        "new_control_rows": len(control_review),
        "new_control_labels": dict(Counter(row["user_label"] for row in control_review)),
        "new_control_input_sha256": hashlib.sha256(control_inputs).hexdigest(),
        "new_control_label_sha256": hashlib.sha256(control_labels).hexdigest(),
        "new_control_review_sha256": hashlib.sha256(
            (POOL / "review_holdout_24.csv").read_bytes()
        ).hexdigest(),
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
