"""Добавить новые человеческие метки к обучающей части Horizon."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "candidate_pool"
PREVIOUS = ROOT / "data" / "adaptation_pilot"
OUTPUT = ROOT / "data" / "adaptation_round2"
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.dataset import (
    LABELS,
    check_splits,
    load_control,
    load_development,
    normalize,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_review(path: Path, expected_ids: set[str]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    ids = [row["id"] for row in rows]

    if len(ids) != len(expected_ids) or set(ids) != expected_ids:
        raise ValueError(f"Состав формы изменен: {path.name}")

    if any(
        row["user_label"] not in LABELS or not row["reason"].strip() for row in rows
    ):
        raise ValueError(f"Не все строки размечены: {path.name}")

    return rows


def encode_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode(
        "utf-8"
    )


def write_once(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Файл уже существует с другим содержимым: {path}")

        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    split = json.loads((POOL / "split.json").read_text(encoding="utf-8"))
    candidates = {row["id"]: row for row in read_jsonl(POOL / "candidates.jsonl")}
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
        round2_ids = {row["id"] for row in csv.DictReader(stream, delimiter=";")}

    selection = json.loads(
        (
            ROOT / "results" / "candidate_pool_round2" / "selection_report.json"
        ).read_text(encoding="utf-8")
    )
    selected_ids = {row["id"] for row in selection["selected"]}

    if len(round2_ids) != 12 or round1_ids & round2_ids or round2_ids != selected_ids:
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

    _, parts, contents = load_development(PREVIOUS / "manifest.json")
    old_train = parts["train"]
    old_validation = parts["validation"]
    old_ambiguous = read_jsonl(PREVIOUS / "ambiguous.jsonl")
    new_rows = [
        {
            **candidates[row["id"]],
            "label": row["user_label"],
        }
        for row in review
    ]
    train = old_train + [row for row in new_rows if row["label"] != "ambiguous"]
    ambiguous = old_ambiguous + [row for row in new_rows if row["label"] == "ambiguous"]

    train_texts = {normalize(row["input_text"]) for row in train}
    if len(train_texts) != len(train):
        raise ValueError("Обнаружен повтор текста внутри обучения")

    train_bytes = (
        contents["train"].rstrip(b"\n") + b"\n" + encode_jsonl(train[len(old_train) :])
    )
    ambiguous_bytes = encode_jsonl(ambiguous)
    validation_bytes = contents["validation"]

    control_ids = {
        row["id"] for row in candidates.values() if row["group"] in holdout_groups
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

    control_texts = {normalize(row["input_text"]) for row in control_review}

    if len(control_texts) != len(control_review):
        raise ValueError("Обнаружен повтор текста внутри контроля")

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
        [{"id": row["id"], "label": row["user_label"]} for row in control_review]
    )
    control_groups = json.dumps(
        {row["id"]: candidates[row["id"]]["group"] for row in control_review},
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    control = load_control(control_inputs, control_labels, json.loads(control_groups))
    check_splits({"train": train, "validation": old_validation, "control": control})

    write_once(output / "train.jsonl", train_bytes)
    write_once(output / "validation.jsonl", validation_bytes)
    write_once(output / "ambiguous.jsonl", ambiguous_bytes)
    write_once(output / "control_inputs.jsonl", control_inputs)
    write_once(output / "control_labels.jsonl", control_labels)
    write_once(output / "control_groups.json", control_groups)

    manifest = {
        "train_rows": len(train),
        "new_human_rows": len(review),
        "new_binary_rows": len(train) - len(old_train),
        "new_ambiguous_rows": len(ambiguous) - len(old_ambiguous),
        "train_labels": dict(Counter(row["label"] for row in train)),
        "validation_rows": len(old_validation),
        "validation_unchanged": (
            (output / "validation.jsonl").read_bytes()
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
        "new_control_labels": dict(
            Counter(row["user_label"] for row in control_review)
        ),
        "new_control_input_sha256": hashlib.sha256(control_inputs).hexdigest(),
        "new_control_label_sha256": hashlib.sha256(control_labels).hexdigest(),
        "new_control_review_sha256": hashlib.sha256(
            (POOL / "review_holdout_24.csv").read_bytes()
        ).hexdigest(),
    }
    write_once(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
