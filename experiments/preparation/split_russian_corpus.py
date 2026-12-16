"""Закрепить групповое разбиение русской части корпуса до обучения."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "russian_corpus_20261216"
OUT = DATA / "split_manifest.json"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    inputs = read_jsonl(DATA / "inputs.jsonl")
    labels = {row["id"]: row for row in read_jsonl(DATA / "labels.jsonl")}
    by_group = defaultdict(list)
    for row in inputs:
        by_group[row["group"]].append(row)
    operations = {}
    for group, rows in by_group.items():
        operations[group] = Counter(row["operation"] for row in rows).most_common(1)[0][0]
    rng = random.Random(20261216)
    parts = {"train": [], "validation": [], "calibration": [], "dev_test": []}
    by_operation = defaultdict(list)
    for group, operation in operations.items():
        by_operation[operation].append(group)
    for operation in sorted(by_operation):
        groups = sorted(by_operation[operation])
        rng.shuffle(groups)
        n = len(groups)
        cut1 = int(n * 0.60)
        cut2 = int(n * 0.75)
        cut3 = int(n * 0.90)
        for index, group in enumerate(groups):
            if index < cut1:
                parts["train"].append(group)
            elif index < cut2:
                parts["validation"].append(group)
            elif index < cut3:
                parts["calibration"].append(group)
            else:
                parts["dev_test"].append(group)
    all_groups = {g for rows in by_group.values() for g in [next(iter(rows))["group"]]}
    assigned = [g for values in parts.values() for g in values]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(by_group):
        raise ValueError("Группы разбиения не совпадают с корпусом")
    summary = {}
    for part, groups in parts.items():
        rows = [row for group in groups for row in by_group[group]]
        summary[part] = {
            "groups": len(groups),
            "rows": len(rows),
            "labels": dict(sorted(Counter(labels[row["id"]]["label"] for row in rows).items())),
            "operations": dict(sorted(Counter(row["operation"] for row in rows).items())),
            "groups_sha256": hashlib.sha256("\n".join(sorted(groups)).encode()).hexdigest(),
        }
    result = {
        "seed": 20261216,
        "method": "group split by source_id within each operation; whole groups only",
        "parts": summary,
        "groups": {part: sorted(groups) for part, groups in parts.items()},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
