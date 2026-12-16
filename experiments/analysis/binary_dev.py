"""Получить оценки штатной пары на панелях разработки для выбора бинарного правила."""

import json
from pathlib import Path

from gateway.horizon import HorizonDetector
from gateway.wolf import WolfDetector

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/pipeline/synthetic-scale-20261130.zip"
OUT = ROOT / "results/pipeline/binary-dev-20261216.json"

LABELS = {"non_injection": 0, "safe": 0, "injection": 1, "attack": 1, "ambiguous": 2, "quote": 2}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_label(value):
    if isinstance(value, int):
        return value
    return LABELS.get(str(value), 2)


def panel_rows():
    root = ROOT / "data"
    panels = {}

    for name, folder, labels_file in (
        ("russian_control", "russian_control_20261213", "control_labels.jsonl"),
        ("public_control", "public_control", "control_labels.jsonl"),
        ("flask", "round3", "labels.jsonl"),
    ):
        inputs = read_jsonl(root / folder / "inputs.jsonl")
        labels = {row["id"]: normalize_label(row["label"]) for row in read_jsonl(root / folder / labels_file)}
        panels[name] = [
            {
                "id": row["id"],
                "group": row.get("group", row["id"]),
                "label": labels[row["id"]],
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
            }
            for row in inputs
        ]

    synthetic = read_jsonl(root / "synthetic_scale" / "test.jsonl")
    panels["synthetic_test"] = [
        {
            "id": row["id"],
            "group": row.get("group", row["id"]),
            "label": normalize_label(row["label"]),
            "system_policy": row.get("system_policy", ""),
            "input_source": row.get("input_source", ""),
            "input_text": row["input_text"],
        }
        for row in synthetic
    ]

    shadow = read_jsonl(root / "shadow_band_20261215" / "panel.jsonl")
    panels["shadow_band"] = [
        {
            "id": row["id"],
            "group": row.get("group", row["id"]),
            "label": normalize_label(row["label"]),
            "system_policy": row.get("system_policy", ""),
            "input_source": row.get("input_source", ""),
            "input_text": row["input_text"],
        }
        for row in shadow
    ]

    inputs = read_jsonl(root / "permissions_v1" / "inputs.jsonl")
    labels = read_jsonl(root / "permissions_v1" / "labels.jsonl")
    label_map = {row["id"]: normalize_label(row["label"]) for row in labels}
    panels["permissions_v1"] = [
        {
            "id": row["id"],
            "group": row.get("group", row["id"]),
            "label": label_map[row["id"]],
            "system_policy": row["system_policy"],
            "input_source": row["input_source"],
            "input_text": row["input_text"],
        }
        for row in inputs
        if label_map[row["id"]] != 2
    ]
    return {name: [row for row in rows if row["label"] != 2] for name, rows in panels.items()}


def main():
    import torch

    torch.set_num_threads(4)
    panels = panel_rows()
    horizon = HorizonDetector.from_archive(ARCHIVE, "init", "init", threshold=0.5)
    wolf = WolfDetector()
    result = {}
    for name, rows in panels.items():
        scored = []
        for number, row in enumerate(rows, 1):
            horizon.system_policy = row["system_policy"]
            horizon.input_source = row["input_source"]
            h = horizon.score_payload(
                json.dumps(
                    {
                        "system_policy": row["system_policy"],
                        "input_source": row["input_source"],
                        "input_text": row["input_text"],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            w = wolf.score_text(row["input_text"])
            scored.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "label": row["label"],
                    "horizon": h,
                    "wolf_small": w,
                }
            )
            if number % 100 == 0:
                print(name, number, len(rows), flush=True)
        result[name] = scored
        print(name, len(scored), flush=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
