"""Сравнить пороги по сохраненным оценкам валидационной части."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "results"
    / "horizon_training"
    / "20261115T180806717749Z"
    / "validation_epoch_2.json"
)
DEFAULT_OUTPUT = ROOT / "results" / "threshold_pilot"


def read_predictions(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["predictions"]

    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Нужны непустые предсказания с уникальными ID")

    for row in rows:
        if row["label"] not in {"injection", "non_injection"}:
            raise ValueError(f"Недопустимая метка: {row['id']}")

        score = float(row["score"])

        if not 0 <= score <= 1:
            raise ValueError(f"Оценка вне диапазона [0, 1]: {row['id']}")

    return rows


def measure(rows: list[dict], threshold: float) -> dict:
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}

    for row in rows:
        positive = float(row["score"]) >= threshold
        expected = row["label"] == "injection"

        if positive and expected:
            counts["tp"] += 1
        elif positive:
            counts["fp"] += 1
        elif expected:
            counts["fn"] += 1
        else:
            counts["tn"] += 1

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    return {
        "threshold": threshold,
        **counts,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = read_predictions(args.input)

    # Фиксированная сетка задана до просмотра нового контроля.
    thresholds = [step / 20 for step in range(1, 20)]
    comparison = [measure(rows, value) for value in thresholds]

    # При равном F1 сохраняем полноту, затем близость к исходному порогу.
    chosen = max(
        comparison,
        key=lambda item: (
            item["f1"],
            item["recall"],
            -abs(item["threshold"] - 0.5),
        ),
    )

    baseline = next(
        item for item in comparison if item["threshold"] == 0.5
    )

    result = {
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "rows": len(rows),
        "rule": "max F1, then recall, then proximity to 0.5",
        "baseline": baseline,
        "chosen": chosen,
    }

    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / "grid.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)

    (args.output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
