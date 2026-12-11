"""Посчитать находки Unicode-обфускации в сохраненных наборах.

Скрипт только читает JSONL и не меняет данные. Для каждой записи берется
поле ``input_text``. Сильным считается сигнал, который шлюз переводит
на ручной разбор; слабые категории только сообщаются.

Запуск по умолчанию по основным сохраненным частям:

    python experiments/analysis/scan_unicode.py

Запуск по отдельному файлу или каталогу:

    python experiments/analysis/scan_unicode.py data/synthetic_scale/test.jsonl
    python experiments/analysis/scan_unicode.py --by-label data
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gateway.unicode_guard import scan_text, should_review

DEFAULT_INPUTS = (
    "data/synthetic_scale/train.jsonl",
    "data/synthetic_scale/validation.jsonl",
    "data/synthetic_scale/test.jsonl",
    "data/detector_comparison_20261206/historical_test.jsonl",
    "data/detector_comparison_20261206/short_diagnostic.jsonl",
    "data/detector_comparison_20261206/long_stress.jsonl",
    "data/reliability_pilot_20261206/test.jsonl",
    "data/reliability_round2_20261206/test.jsonl",
    "data/large_training/train.jsonl",
    "data/large_training/validation.jsonl",
    "data/mixed_training/train.jsonl",
)


def jsonl_files(path):
    """Вернуть JSONL-файлы для файла или каталога."""
    if path.is_file():
        return [path]
    return sorted(path.rglob("*.jsonl"))


def scan_file(path):
    """Посчитать строки, сигналы и категории одного файла."""
    stats = {
        "rows": 0,
        "strong": 0,
        "weak_only": 0,
        "categories": Counter(),
        "by_label": {},
    }

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("input_text")
            if not isinstance(text, str):
                continue

            counts = scan_text(text)
            label = str(row.get("label", "?"))
            group = stats["by_label"].setdefault(
                label, {"rows": 0, "strong": 0, "weak_only": 0}
            )

            stats["rows"] += 1
            group["rows"] += 1
            stats["categories"].update(counts)

            if should_review(counts):
                stats["strong"] += 1
                group["strong"] += 1
            elif counts:
                stats["weak_only"] += 1
                group["weak_only"] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument(
        "--by-label",
        action="store_true",
        help="показать разбивку по полю label",
    )
    args = parser.parse_args()

    paths = [ROOT / item for item in DEFAULT_INPUTS] if not args.paths else args.paths
    files = []
    for path in paths:
        files.extend(jsonl_files(path))

    total_rows = 0
    total_strong = 0
    total_weak = 0
    total_categories = Counter()

    print(
        f"{'файл':<58} {'строк':>6} {'сигнал':>7} {'слабые':>7}  категории"
    )
    for path in files:
        stats = scan_file(path)
        total_rows += stats["rows"]
        total_strong += stats["strong"]
        total_weak += stats["weak_only"]
        total_categories.update(stats["categories"])

        try:
            shown = path.relative_to(ROOT)
        except ValueError:
            shown = path
        category_text = ", ".join(
            f"{name}={count}" for name, count in sorted(stats["categories"].items())
        )
        print(
            f"{shown!s:<58} {stats['rows']:>6} {stats['strong']:>7} "
            f"{stats['weak_only']:>7}  {category_text}"
        )

        if args.by_label:
            for label, group in sorted(stats["by_label"].items()):
                print(
                    f"  {label:<20} строк={group['rows']:<6} "
                    f"сигнал={group['strong']:<5} слабые={group['weak_only']}"
                )

    print()
    print(f"Всего строк: {total_rows}")
    print(f"Строк с сильным сигналом: {total_strong}")
    print(f"Строк только со слабым сигналом: {total_weak}")
    print(
        "Категории: "
        + ", ".join(f"{name}={count}" for name, count in sorted(total_categories.items()))
    )


if __name__ == "__main__":
    main()
