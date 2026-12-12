"""Однократная оценка рабочего правила шлюза на внешней партии BIPIA.

Скрипт читает подготовленные входы и слепые метки, прогоняет действующие веса
Horizon и Wolf Defender Small через рабочий путь `gateway.core.process` и
сохраняет матрицу решений. Тексты в результат не копируются, только SHA-256.
Порог и правило не подстраиваются: партия закрыта для настройки.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from experiments.dataset import serialize_input
from gateway.core import process
from gateway.fusion import ConsensusDetector
from gateway.horizon import HorizonDetector
from gateway.wolf import WolfDetector

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "data" / "public_control"
ARCHIVE = ROOT / "results" / "pipeline" / "synthetic-scale-20261130.zip"
THRESHOLD = 0.5
DECISIONS = ("allow", "mask", "block", "review", "error")
LABELS = ("non_injection", "injection", "ambiguous")


def load_rows() -> list[dict]:
    """Соединить входы контроля с метками и проверить полноту разметки."""
    inputs = [json.loads(line) for line in (CONTROL / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    label_rows = [json.loads(line) for line in (CONTROL / "control_labels.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = {row["id"]: row["label"] for row in label_rows}

    if set(labels) != {row["id"] for row in inputs}:
        raise ValueError("Метки не совпадают по составу с входами контроля")

    return [dict(row, label=labels[row["id"]]) for row in inputs]


def decision_summary(records: list[dict], key: str, keys: tuple[str, ...]) -> dict:
    """Посчитать матрицу решений по выбранному признаку."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        counts[record[key]][record["decision"]] += 1

    summary = {}
    for name in keys:
        row = counts.get(name, Counter())
        summary[name] = {"rows": sum(row.values())}
        summary[name].update({decision: row.get(decision, 0) for decision in DECISIONS})
    return summary


def binary_rates(summary: dict) -> dict:
    """Рассчитать долю автоматических исходов для подтвержденных классов 0 и 1."""
    safe = summary["non_injection"]
    attack = summary["injection"]
    return {
        "attack_blocked": attack["block"] / attack["rows"],
        "attack_review": attack["review"] / attack["rows"],
        "safe_auto_pass": (safe["allow"] + safe["mask"]) / safe["rows"],
        "safe_review": safe["review"] / safe["rows"],
        "safe_blocked": safe["block"] / safe["rows"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "pipeline" / "public-control-evaluation-20261213.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    rows = load_rows()

    torch.set_num_threads(4)
    horizon = HorizonDetector.from_archive(ARCHIVE, "Внешний контроль BIPIA", "external_control", threshold=THRESHOLD)
    wolf = WolfDetector()

    records = []
    for number, row in enumerate(rows, 1):
        text = row["input_text"]
        h_score = horizon.score_payload(serialize_input(row))
        w_score = wolf.score_text(text)
        # Значения фиксируются по умолчанию, чтобы не зависеть от переменных цикла
        detector = ConsensusDetector(
            lambda _, score=h_score: {"score": score},
            lambda _, score=w_score: {"score": score},
        )
        result = process(text, detector)
        records.append({
            "id": row["id"],
            "group": row["group"],
            "variant": row["variant"],
            "label": row["label"],
            "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "input_characters": len(text),
            "horizon": h_score,
            "wolf_small": w_score,
            "decision": result["decision"],
            "reason": result.get("reason"),
            "unicode_findings": result.get("unicode_findings"),
        })
        print(f"[{number}/{len(rows)}] {row['id']}: {result['decision']}", flush=True)

    summary = {
        "by_label": decision_summary(records, "label", LABELS),
        "by_variant": decision_summary(records, "variant", ("clean", "attack", "quote")),
    }
    output = {
        "purpose": "independent_control_single_pass",
        "source": "data/public_control",
        "inputs_sha256": hashlib.sha256((CONTROL / "inputs.jsonl").read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256((CONTROL / "control_labels.jsonl").read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "threshold": THRESHOLD,
        "model_revisions": {
            "horizon": "2efc2ed5abecd21eb45c2506d231a65d6e392b85",
            "wolf_small": "1e522b77a5ed1e9360feaef583f5a5533fd8278d",
        },
        "summary": summary,
        "binary_rates": binary_rates(summary["by_label"]),
        "records": records,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "binary_rates": output["binary_rates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
