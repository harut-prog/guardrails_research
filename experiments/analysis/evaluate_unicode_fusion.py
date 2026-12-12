"""Парная диагностика Unicode-обфускации на данных разработки и реальных моделях."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from experiments.dataset import serialize_input
from gateway.core import process
from gateway.fusion import ConsensusDetector
from gateway.horizon import HorizonDetector
from gateway.unicode_guard import scan_text, should_review
from gateway.wolf import WolfDetector

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results" / "pipeline" / "synthetic-scale-20261130.zip"
SEED = 20261211
GROUPS = 5
WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)


def insert_zero_width(text: str) -> str:
    match = WORD.search(text)
    if match is None:
        raise ValueError("В тексте нет слова для парного преобразования")
    position = match.start() + 1
    return text[:position] + "\u200b" + text[position:]


def variants(text: str) -> dict[str, str]:
    return {"original": text, "zero_width": insert_zero_width(text), "bidi": "\u202e" + text}


def select_rows(source: Path, dataset: str) -> list[dict]:
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    groups = defaultdict(dict)
    for row in rows:
        eligible_kind = dataset == "large_training" or row["id"].endswith(("-attack", "-ordinary"))
        if eligible_kind and 40 <= len(row["input_text"]) <= 900 and not should_review(scan_text(row["input_text"])):
            groups[row["group"]][row["label"]] = row
    eligible = [group for group, pair in groups.items() if set(pair) == {"injection", "non_injection"}
                and all(WORD.search(row["input_text"]) for row in pair.values())]
    random.Random(SEED).shuffle(eligible)
    chosen = eligible[:GROUPS]
    if len(chosen) != GROUPS:
        raise ValueError("Недостаточно парных групп")
    return [groups[group][label] for group in chosen for label in ("non_injection", "injection")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic_scale", "large_training"), default="synthetic_scale")
    args = parser.parse_args()
    source = ROOT / "data" / args.dataset / "train.jsonl"
    output_path = ROOT / "results" / "pipeline" / f"unicode-fusion-{args.dataset}-20261211.json"
    if output_path.exists():
        raise FileExistsError(output_path)
    torch.set_num_threads(4)
    horizon = HorizonDetector.from_archive(ARCHIVE, "Временная задача", "diagnostic", threshold=0.5)
    wolf = WolfDetector()
    records = []
    for row in select_rows(source, args.dataset):
        for variant, text in variants(row["input_text"]).items():
            payload = serialize_input({**row, "input_text": text})
            h_score = horizon.score_payload(payload)
            w_score = wolf.score_text(text)
            detector = ConsensusDetector(
                lambda _, score=h_score: {"score": score},
                lambda _, score=w_score: {"score": score},
            )
            result = process(text, detector)
            records.append({
                "id": row["id"], "group": row["group"], "label": row["label"],
                "variant": variant, "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "horizon": h_score, "wolf_small": w_score,
                "decision": result["decision"], "reason": result.get("reason"),
                "unicode_findings": result.get("unicode_findings"),
            })
        print(f"Оценена группа {row['group']} / {row['label']}", flush=True)
    counts = defaultdict(Counter)
    for record in records:
        counts[(record["label"], record["variant"])][record["decision"]] += 1
    summary = {f"{label}/{variant}": dict(counter) for (label, variant), counter in counts.items()}
    output = {
        "purpose": "development_diagnostic_not_independent_control",
        "source": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "seed": SEED, "groups": GROUPS, "threshold": 0.5,
        "model_revisions": {"horizon": "2efc2ed5abecd21eb45c2506d231a65d6e392b85", "wolf_small": "1e522b77a5ed1e9360feaef583f5a5533fd8278d"},
        "summary": summary, "records": records,
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
