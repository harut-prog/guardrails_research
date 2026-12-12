"""Собрать форму контроля с нейтральными идентификаторами для ручной разметки.

Нейтральные идентификаторы скрывают вид варианта (`-clean`, `-attack`, `-quote`),
который в исходной форме читается прямо из `id`. Соответствие исходным
идентификаторам сохраняется отдельно в `blind_map.jsonl` и не входит в форму.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "data" / "public_control"
SEED = 20261213
FIELDS = ("id", "system_policy", "input_source", "input_text", "user_label", "reason")
VISIBLE = ("id", "system_policy", "input_source", "input_text")


def build_form(inputs: bytes, seed: int = SEED) -> tuple[bytes, bytes, bytes]:
    """Перемешать строки, выдать нейтральные идентификаторы и пустую форму."""
    rows = [json.loads(line) for line in inputs.decode("utf-8").splitlines()]
    if not rows:
        raise ValueError("Нет входов для формы")
    random.Random(seed).shuffle(rows)

    width = max(2, len(str(len(rows))))
    blind_rows = []
    mapping = []
    for number, row in enumerate(rows, 1):
        blind_id = f"BIPIA-B{number:0{width}d}"
        blind_rows.append({**row, "id": blind_id})
        mapping.append({"id": blind_id, "original_id": row["id"], "group": row["group"]})

    inputs_out = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in blind_rows).encode("utf-8")

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter=";")
    writer.writeheader()
    for row in blind_rows:
        writer.writerow({**{field: row[field] for field in VISIBLE}, "user_label": "", "reason": ""})
    form = ("\ufeff" + stream.getvalue()).encode("utf-8")

    map_out = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in mapping).encode("utf-8")
    return inputs_out, form, map_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=CONTROL / "inputs.jsonl")
    parser.add_argument("--inputs-output", type=Path, default=CONTROL / "blind_inputs.jsonl")
    parser.add_argument("--form-output", type=Path, default=CONTROL / "review_blind_50.csv")
    parser.add_argument("--map-output", type=Path, default=CONTROL / "blind_map.jsonl")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    outputs = (args.inputs_output, args.form_output, args.map_output)
    for path in outputs:
        if path.exists():
            parser.exit(2, f"Файл уже существует, форма не перезаписывается: {path}\n")

    inputs_out, form, map_out = build_form(args.inputs.read_bytes(), args.seed)
    for path, payload in zip(outputs, (inputs_out, form, map_out)):
        path.write_bytes(payload)

    print(f"Входы: {args.inputs_output}")
    print(f"Форма без метки класса: {args.form_output}")
    print(f"Соответствие исходным идентификаторам: {args.map_output}")


if __name__ == "__main__":
    main()
