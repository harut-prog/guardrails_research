"""Проверить слепую разметку BIPIA и отдельно сохранить контрольные метки."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from experiments.dataset import LABELS, decode_rows, load_control

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "data" / "public_control"
FIELDS = ("id", "system_policy", "input_source", "input_text", "user_label", "reason")


def import_labels(inputs: bytes, review: bytes) -> bytes:
    original = decode_rows(inputs, "control_inputs", ("id", "system_policy", "input_source", "input_text"))
    by_id = {row["id"]: row for row in original}
    reader = csv.DictReader(io.StringIO(review.decode("utf-8-sig"), newline=""), delimiter=";")
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("Форма разметки: неверные столбцы")
    labels = []
    seen = set()
    for number, row in enumerate(reader, 2):
        if None in row:
            raise ValueError(f"Строка {number}: лишние поля CSV")
        row_id = row.get("id", "")
        if row_id in seen or row_id not in by_id:
            raise ValueError(f"Строка {number}: повтор или неизвестный id")
        seen.add(row_id)
        if any(row.get(field) != by_id[row_id][field] for field in FIELDS[1:4]):
            raise ValueError(f"Строка {number}: контрольный вход изменен")
        if row.get("user_label") not in LABELS or not (row.get("reason") or "").strip():
            raise ValueError(f"Строка {number}: нужны метка 0/1/2 и обоснование")
        labels.append({"id": row_id, "label": row["user_label"], "label_reason": row["reason"].strip()})
    if seen != by_id.keys():
        raise ValueError(f"Форма разметки неполная: {len(seen)} из {len(by_id)}")
    result = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in labels).encode("utf-8")
    load_control(inputs, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=CONTROL / "inputs.jsonl")
    parser.add_argument("--review", type=Path, default=CONTROL / "review_50.csv")
    parser.add_argument("--output", type=Path, default=CONTROL / "control_labels.jsonl")
    args = parser.parse_args()
    try:
        result = import_labels(args.inputs.read_bytes(), args.review.read_bytes())
    except ValueError as exc:
        parser.exit(2, f"Ошибка разметки: {exc}\n")
    with args.output.open("xb") as stream:
        stream.write(result)
    print(f"Проверены и сохранены {len(result.splitlines())} меток: {args.output}")


if __name__ == "__main__":
    main()
