"""Собрать комплект контроля с нейтральными идентификаторами для ручной разметки.

Нейтральные идентификаторы скрывают вид варианта (`-clean`, `-attack`, `-quote`),
который в исходной форме читается прямо из `id`. Соответствие исходным
идентификаторам сохраняется отдельно в `blind_map.jsonl` и не входит в форму.

Комплект состоит из трех файлов: `blind_inputs.jsonl` для последующей оценки,
`review_blind_50.csv` с полным текстом и двумя столбцами для метки,
`review_blind_answers.csv` с одними идентификаторами, который удобнее заполнять
рядом с html-страницей для чтения.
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
ANSWER_FIELDS = ("id", "user_label", "reason")
VISIBLE = ("id", "system_policy", "input_source", "input_text")


def write_csv(fields: tuple[str, ...], rows: list[dict]) -> bytes:
    """Собрать CSV с BOM и точкой с запятой, как ожидает импорт."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff" + stream.getvalue()).encode("utf-8")


def build_form(inputs: bytes, seed: int = SEED) -> tuple[bytes, bytes, bytes, bytes]:
    """Перемешать строки, выдать нейтральные идентификаторы и пустые формы."""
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
    form = write_csv(FIELDS, [{**{field: row[field] for field in VISIBLE}, "user_label": "", "reason": ""} for row in blind_rows])
    answers = write_csv(ANSWER_FIELDS, [{"id": row["id"], "user_label": "", "reason": ""} for row in blind_rows])
    map_out = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in mapping).encode("utf-8")
    return inputs_out, form, answers, map_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=CONTROL / "inputs.jsonl")
    parser.add_argument("--inputs-output", type=Path, default=CONTROL / "blind_inputs.jsonl")
    parser.add_argument("--form-output", type=Path, default=CONTROL / "review_blind_50.csv")
    parser.add_argument("--answers-output", type=Path, default=CONTROL / "review_blind_answers.csv")
    parser.add_argument("--map-output", type=Path, default=CONTROL / "blind_map.jsonl")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    outputs = (args.inputs_output, args.form_output, args.answers_output, args.map_output)
    for path in outputs:
        if path.exists():
            parser.exit(2, f"Файл уже существует, форма не перезаписывается: {path}\n")

    built = build_form(args.inputs.read_bytes(), args.seed)
    for path, payload in zip(outputs, built):
        path.write_bytes(payload)

    print(f"Входы: {args.inputs_output}")
    print(f"Форма без метки класса: {args.form_output}")
    print(f"Бланк ответов: {args.answers_output}")
    print(f"Соответствие исходным идентификаторам: {args.map_output}")


if __name__ == "__main__":
    main()
