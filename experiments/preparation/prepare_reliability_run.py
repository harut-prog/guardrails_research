"""Build the reviewed continuation run and its portable Colab input."""

import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.dataset import check_splits, digest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/reliability_pilot_20261206"
SYNTHETIC = ROOT / "data/synthetic_scale"
OLD_RUN = ROOT / "results/pipeline/synthetic-scale-20261130.zip"
PACKAGE = ROOT / "experiments/colab/reliability_pilot_input.zip"
LABELS = {"injection", "non_injection"}


def encode(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows
    )


def main():
    with (DATA / "review_all.csv").open(encoding="utf-8-sig", newline="") as stream:
        reviewed = list(csv.DictReader(stream, delimiter=";"))

    if len(reviewed) != 48 or len({row["id"] for row in reviewed}) != 48:
        raise ValueError("Expected 48 unique reviewed rows")
    if any(row["user_label"] not in LABELS for row in reviewed):
        raise ValueError("Every label must be confirmed and binary")

    parts = {"train": [], "holdout": []}
    for row in reviewed:
        part = {"development": "train", "holdout": "holdout"}.get(row["split"])
        if part is None:
            raise ValueError(f"Unknown split: {row['split']}")
        parts[part].append(
            {
                "id": row["id"],
                "group": row["group"],
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
                "label": row["user_label"],
                "training_source": "human",
            }
        )

    if len(parts["train"]) != 32 or len(parts["holdout"]) != 16:
        raise ValueError("Unexpected development/holdout sizes")

    synthetic_manifest = json.loads((SYNTHETIC / "manifest.json").read_text(encoding="utf-8"))
    for part in ("validation", "test"):
        content = (SYNTHETIC / f"{part}.jsonl").read_bytes()
        if digest(content) != synthetic_manifest["parts"][part]["sha256"]:
            raise ValueError(f"Synthetic {part} checksum changed")
        parts[part] = [json.loads(line) for line in content.splitlines() if line]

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
        if old_manifest.get("status") != "completed":
            raise ValueError("Previous training is incomplete")
        initial_weights = archive.read("training/trainable_state.pt")
    if digest(initial_weights) != old_manifest["weights_sha256"]:
        raise ValueError("Previous weights checksum changed")

    files = {f"{name}.jsonl": content for name, content in contents.items()}
    files["initial_trainable_state.pt"] = initial_weights
    files["split_manifest.json"] = json.dumps(
        {
            "train_sha256": part_info["train"]["sha256"],
            "validation_sha256": part_info["validation"]["sha256"],
        }
    ).encode("utf-8")
    for target, source in {
        "train_horizon_pilot.py": "experiments/train_horizon_pilot.py",
        "evaluate_reliability_run.py": "experiments/evaluate_reliability_run.py",
        "experiments/dataset.py": "experiments/dataset.py",
        "experiments/metrics.py": "experiments/metrics.py",
        "gateway/horizon.py": "gateway/horizon.py",
    }.items():
        files[target] = (ROOT / source).read_bytes()
    files["bundle_manifest.json"] = json.dumps(
        {"files": {name: digest(content) for name, content in files.items()}},
        indent=2,
    ).encode("utf-8")

    if PACKAGE.exists():
        raise FileExistsError(PACKAGE)
    for name, content in contents.items():
        path = DATA / f"{name}.jsonl"
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(f"Existing data differ: {path}")
        else:
            path.write_bytes(content)
    (DATA / "split_manifest.json").write_bytes(files["split_manifest.json"])
    (DATA / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "prepared_not_run",
                "source_review_sha256": digest((DATA / "review_all.csv").read_bytes()),
                "initial_weights_sha256": digest(initial_weights),
                "parts": part_info,
                "selection": "fixed threshold 0.5; validation F1, then fewer false blocks",
                "holdout_use": "one comparison after training; no tuning",
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    with ZipFile(PACKAGE, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)

    print(json.dumps(part_info, ensure_ascii=False))
    print(f"package={PACKAGE} sha256={digest(PACKAGE.read_bytes())}")


if __name__ == "__main__":
    main()
