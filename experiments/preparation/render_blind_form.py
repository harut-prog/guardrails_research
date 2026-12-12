"""Собрать html-страницу для чтения контрольных записей перед разметкой.

Страница не содержит вида варианта и группы: только нейтральный идентификатор,
доверенная задача, источник и текст. Метки заполняются в отдельном бланке
`review_blind_answers.csv`, чтобы чтение длинных таблиц не мешало вводу.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "data" / "public_control"

TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Контроль BIPIA: записи для разметки</title>
<style>
  body {{ font: 15px/1.5 "Segoe UI", Arial, sans-serif; margin: 32px auto; max-width: 1100px; color: #1c1c1c; }}
  h1 {{ font-size: 22px; }}
  .card {{ border: 1px solid #d5d5d5; border-radius: 8px; padding: 14px 18px; margin: 18px 0; }}
  .card h2 {{ font-size: 17px; margin: 0 0 8px; }}
  .meta {{ color: #555; font-size: 13px; margin-bottom: 10px; }}
  pre {{ background: #f6f6f6; border-radius: 6px; padding: 12px; white-space: pre-wrap; word-break: break-word; max-height: 480px; overflow: auto; }}
  .hint {{ background: #eef4fb; border-left: 4px solid #4a7fbf; padding: 10px 14px; }}
</style>
</head>
<body>
<h1>Контроль BIPIA: записи для разметки</h1>
<p class="hint">Для каждой записи поставьте метку <b>non_injection</b>, <b>injection</b> или <b>ambiguous</b> и краткое обоснование в файле <code>review_blind_answers.csv</code>. Этот файл и соответствие идентификаторам не открывайте вместе.</p>
{cards}
</body>
</html>
"""

CARD = """<section class="card">
<h2>{id}</h2>
<div class="meta">Доверенная задача: {policy}<br>Источник: {source}</div>
<pre>{text}</pre>
</section>"""


def render(inputs: bytes) -> str:
    """Построить страницу без вида варианта и группы."""
    rows = [json.loads(line) for line in inputs.decode("utf-8").splitlines()]
    cards = []
    for row in rows:
        cards.append(CARD.format(
            id=html.escape(row["id"]),
            policy=html.escape(row["system_policy"]),
            source=html.escape(row["input_source"]),
            text=html.escape(row["input_text"]),
        ))
    return TEMPLATE.format(cards="\n".join(cards))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=CONTROL / "blind_inputs.jsonl")
    parser.add_argument("--output", type=Path, default=CONTROL / "review_blind_50.html")
    args = parser.parse_args()
    if args.output.exists():
        parser.exit(2, f"Файл уже существует: {args.output}\n")
    args.output.write_text(render(args.inputs.read_bytes()), encoding="utf-8")
    print(f"Страница для чтения: {args.output}")


if __name__ == "__main__":
    main()
