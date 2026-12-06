"""Build a replay training package with a fresh reviewed holdout."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.dataset import check_splits, digest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/reliability_round2_20261206"
PREVIOUS = ROOT / "data/reliability_pilot_20261206"
SYNTHETIC = ROOT / "data/synthetic_scale"
OLD_RUN = ROOT / "results/pipeline/synthetic-scale-20261130.zip"
PACKAGE = ROOT / "experiments/colab/reliability_replay_input.zip"


def encode(rows):
    return b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows)


def main():
    previous = [json.loads(line) for line in (PREVIOUS / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(previous) != 32 or any(row.get("training_source") != "human" for row in previous):
        raise ValueError("Previous human training part changed")

    with (DATA / "review_all.csv").open(encoding="utf-8-sig", newline="") as stream:
        reviewed = list(csv.DictReader(stream, delimiter=";"))
    if len(reviewed) != 24 or len({row["id"] for row in reviewed}) != 24:
        raise ValueError("Expected 24 unique holdout rows")
    if any(row["user_label"] not in {"injection", "non_injection"} for row in reviewed):
        raise ValueError("New holdout labels are incomplete")
    holdout = [
        {key: row[key] for key in ("id", "group", "system_policy", "input_source", "input_text")}
        | {"label": row["user_label"], "annotation_status": "human_confirmed"}
        for row in reviewed
    ]

    original = json.loads((SYNTHETIC / "manifest.json").read_text(encoding="utf-8"))
    synthetic = {}
    for name in ("train", "validation", "test"):
        content = (SYNTHETIC / f"{name}.jsonl").read_bytes()
        if digest(content) != original["parts"][name]["sha256"]:
            raise ValueError(f"Synthetic {name} checksum changed")
        synthetic[name] = [json.loads(line) for line in content.splitlines() if line]

    groups_by_family = defaultdict(set)
    for row in synthetic["train"]:
        if row["id"].endswith(("-attack", "-quote")):
            groups_by_family[row["mechanism_family"]].add(row["group"])
    if len(groups_by_family) != 8:
        raise ValueError("Expected eight synthetic families")
    selected_groups = set()
    for family, groups in groups_by_family.items():
        ordered = sorted(groups, key=lambda group: hashlib.sha256(group.encode()).hexdigest())
        selected_groups.update(ordered[:10])
    replay = [
        row for row in synthetic["train"]
        if (row["group"] in selected_groups and row["id"].endswith(("-attack", "-quote")))
        or row["id"].endswith("-ordinary")
    ]
    if len(replay) != 220:
        raise ValueError(f"Unexpected replay size: {len(replay)}")
    parts = {
        "train": replay + previous,
        "validation": synthetic["validation"],
        "test": synthetic["test"],
        "holdout": holdout,
    }
    check_splits(parts)
    contents = {name: encode(rows) for name, rows in parts.items()}
    part_info = {
        name: {
            "rows": len(rows),
            "groups": len({row["group"] for row in rows}),
            "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
            "sha256": digest(contents[name]),
        }
        for name, rows in parts.items()
    }

    with ZipFile(OLD_RUN) as archive:
        old_manifest = json.loads(archive.read("training/manifest.json"))
        weights = archive.read("training/trainable_state.pt")
    if old_manifest["status"] != "completed" or digest(weights) != old_manifest["weights_sha256"]:
        raise ValueError("Initial checkpoint changed")

    files = {f"{name}.jsonl": content for name, content in contents.items()}
    files["initial_trainable_state.pt"] = weights
    files["split_manifest.json"] = json.dumps({
        "train_sha256": part_info["train"]["sha256"],
        "validation_sha256": part_info["validation"]["sha256"],
    }).encode("utf-8")
    for target, source in {
        "train_horizon_pilot.py": "experiments/train_horizon_pilot.py",
        "evaluate_reliability_run.py": "experiments/evaluate_reliability_run.py",
        "experiments/dataset.py": "experiments/dataset.py",
        "experiments/metrics.py": "experiments/metrics.py",
        "gateway/horizon.py": "gateway/horizon.py",
    }.items():
        files[target] = (ROOT / source).read_bytes()
    files["bundle_manifest.json"] = json.dumps(
        {"files": {name: digest(content) for name, content in files.items()}}, indent=2
    ).encode("utf-8")

    if PACKAGE.exists():
        raise FileExistsError(PACKAGE)
    for name, content in contents.items():
        path = DATA / f"{name}.jsonl"
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(path)
        if not path.exists():
            path.write_bytes(content)
    (DATA / "split_manifest.json").write_bytes(files["split_manifest.json"])
    (DATA / "run_manifest.json").write_text(
        json.dumps({
            "status": "prepared_not_run",
            "source_review_sha256": digest((DATA / "review_all.csv").read_bytes()),
            "initial_weights_sha256": digest(weights),
            "replay_groups_per_family": 10,
            "replay_rows": len(replay),
            "human_rows": len(previous),
            "parts": part_info,
            "holdout_use": "one comparison after training; no tuning",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with ZipFile(PACKAGE, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)
    print(json.dumps(part_info, ensure_ascii=False))
    print("package_sha256", digest(PACKAGE.read_bytes()))


if __name__ == "__main__":
    main()
