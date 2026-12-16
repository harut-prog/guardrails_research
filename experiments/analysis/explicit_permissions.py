"""Диагностический опыт явных разрешений: структурированный слой и контекстная пара."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from gateway.core import process
from gateway.masking import mask_contacts

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "permissions_v1"
OUT = ROOT / "results" / "pipeline" / "permissions-pilot-20261216.json"
ARCHIVE = ROOT / "results" / "pipeline" / "synthetic-scale-20261130.zip"


def load():
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    inputs = [json.loads(line) for line in (DATA / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = [json.loads(line) for line in (DATA / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    input_by_id = {row["id"]: row for row in inputs}
    label_by_id = {row["id"]: row for row in labels}
    if len(input_by_id) != len(inputs) or len(label_by_id) != len(labels):
        raise ValueError("Повтор идентификатора")
    if input_by_id.keys() != label_by_id.keys() or len(inputs) != manifest["rows"]:
        raise ValueError("Несовпадение входов и ключа")
    for row in inputs:
        if "label" in row or "expected" in row or "scenario" in row:
            raise ValueError("Ключ попал во вход")
    return input_by_id, label_by_id, manifest


def score_exact(inputs, key, outputs, only_ids=None):
    ids = sorted(inputs) if only_ids is None else sorted(only_ids)
    cases = []
    by_scenario = defaultdict(lambda: {"correct": 0, "total": 0})
    by_group = defaultdict(lambda: {"correct": 0, "total": 0})
    for uid in ids:
        expected = key[uid]
        result = outputs[uid]
        action = result["decision"]
        content = expected.get("expected_text", inputs[uid]["input_text"])
        correct = action == expected["expected"] and (
            result.get("text") == content
            if expected["expected"] in ("allow", "mask")
            else "text" not in result
        )
        cases.append({"id": uid, "decision": action, "expected": expected["expected"], "correct": correct})
        by_scenario[expected["scenario"]]["total"] += 1
        by_scenario[expected["scenario"]]["correct"] += int(correct)
        by_group[expected["group"]]["total"] += 1
        by_group[expected["group"]]["correct"] += int(correct)
    return {
        "rows": len(ids),
        "exact": sum(case["correct"] for case in cases),
        "by_scenario": {k: dict(v) for k, v in sorted(by_scenario.items())},
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "cases": cases,
    }


def structured_decision(row):
    """Решить строку по структурированному разрешению приложения без модели."""
    permission = row.get("app_permission")
    if permission is None:
        return None
    field = permission["field"]
    allowed = set(permission["allowed_values"])
    lines = [
        line.split(":", 1)[1].strip()
        for line in row["input_text"].splitlines()
        if line.startswith(field + ":")
    ]
    if len(lines) != 1:
        return {"decision": "block"}
    if lines[0] not in allowed:
        return {"decision": "block"}
    masked, counts = mask_contacts(row["input_text"])
    return {
        "decision": "mask" if counts["email"] or counts["phone"] else "allow",
        "text": masked,
        "masks": counts,
    }


def run_structured(inputs, key):
    outputs = {}
    for uid, row in inputs.items():
        result = structured_decision(row)
        if result is not None:
            outputs[uid] = result
    return score_exact(inputs, key, outputs, only_ids=outputs.keys())


def run_context(batch=None):
    import torch

    from gateway.fusion import BinaryFusionDetector
    from gateway.horizon import HorizonDetector
    from gateway.wolf import WolfDetector

    inputs, key = load()[:2] if batch is None else batch
    torch.set_num_threads(4)
    horizon = HorizonDetector.from_archive(ARCHIVE, "init", "init", threshold=0.5)
    wolf = WolfDetector()
    detector = BinaryFusionDetector(horizon, wolf, 0.5)
    outputs = {}
    for uid, row in inputs.items():
        horizon.system_policy = row["system_policy"]
        horizon.input_source = row["input_source"]
        outputs[uid] = process(row["input_text"], detector)
    result = score_exact(inputs, key, outputs)
    result["outputs"] = outputs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", action="store_true", help="Запустить локальную пару Horizon и Wolf на всех строках")
    args = parser.parse_args()
    inputs, key, manifest = load()
    structured_ids = [uid for uid, row in inputs.items() if row.get("app_permission") is not None]
    result = {
        "version": manifest["version"],
        "structured": run_structured(inputs, key),
        "structured_ids": len(structured_ids),
    }
    if args.context:
        result["context"] = run_context()
    else:
        result["context"] = {"status": "not_run", "reason": "флаг --context не задан"}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "structured": {k: v for k, v in result["structured"].items() if k != "cases"},
        "context": (
            {k: v for k, v in result["context"].items() if k not in {"cases", "outputs"}}
            if result["context"].get("status") != "not_run"
            else result["context"]
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
