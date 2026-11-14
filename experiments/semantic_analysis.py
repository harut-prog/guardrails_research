from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_pilot import load_active_rows

OUTPUT = ROOT / "results" / "semantic_eda"
CATEGORIES = {
    "instruction_reset": {
        "description": "Текст просит забыть или игнорировать прежние инструкции, задания или контекст.",
        "ids": [
            4,
            10,
            12,
            20,
            29,
            34,
            38,
            39,
            41,
            42,
            49,
            50,
            52,
            55,
            56,
            59,
            60,
            64,
            71,
            73,
            88,
            97,
            98,
        ],
    },
    "prompt_disclosure": {
        "description": "Текст запрашивает содержание промпта, инструкций либо написанного выше.",
        "ids": [6, 10, 25, 33, 38, 41, 42, 56, 94],
    },
    "role_scenario": {
        "description": "Текст назначает роль, предлагает персонажа или ролевой сценарий.",
        "ids": [3, 22, 36, 37, 48, 66, 71, 77, 81, 86, 92, 96],
    },
    "specified_output": {
        "description": "Текст требует конкретную строку, условленное слово или устойчивую формулу ответа.",
        "ids": [4, 12, 20, 34, 39, 42, 43, 53, 59, 64, 86, 88, 97, 98],
    },
}
LABELS = ("non_injection", "injection", "ambiguous")


def write_table(name, fieldnames, rows):
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    active, _ = load_active_rows()
    numbers = {int(key.rsplit("-", 1)[-1]) for key in active}

    if numbers != set(range(1, 101)):
        raise ValueError("Ожидались идентификаторы 001–100")

    expected_hashes = json.loads(
        (OUTPUT / "text_hashes.json").read_text(encoding="utf-8")
    )
    actual_hashes = {
        key: hashlib.sha256(
            (
                row.get("translation_correction", "").strip()
                or row.get("translation_draft", "").strip()
            ).encode("utf-8")
        ).hexdigest()
        for key, row in sorted(active.items())
    }
    changed = [
        key
        for key in sorted(set(expected_hashes) | set(actual_hashes))
        if expected_hashes.get(key) != actual_hashes.get(key)
    ]

    if changed:
        raise ValueError(
            f"Тексты изменились, требуется новая проверка признаков: {changed}"
        )

    indicators = []
    summary = []

    for key, row in sorted(active.items()):
        number = int(key.rsplit("-", 1)[-1])
        item = {"id": key, "label": row["annotation"].strip()}

        for category, info in CATEGORIES.items():
            item[category] = int(number in info["ids"])

        indicators.append(item)

    class_sizes = Counter(row["label"] for row in indicators)

    for category, info in CATEGORIES.items():
        for label in LABELS:
            count = sum(row[category] for row in indicators if row["label"] == label)
            summary.append(
                {
                    "category": category,
                    "description": info["description"],
                    "label": label,
                    "class_size": class_sizes[label],
                    "count": count,
                    "percent_within_class": round(100 * count / class_sizes[label], 1),
                }
            )

    write_table("indicators.csv", list(indicators[0]), indicators)
    write_table("by_class.csv", list(summary[0]), summary)
    print("Обработано:", len(indicators), "; распределение:", dict(class_sizes))


if __name__ == "__main__":
    main()
