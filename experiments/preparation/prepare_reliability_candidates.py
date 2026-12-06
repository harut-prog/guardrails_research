"""Package two development candidates without a new holdout."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.dataset import check_splits, digest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/reliability_candidates_20261206"
PACKAGE = ROOT / "experiments/colab/reliability_candidates_input.zip"


def main():
    previous = ROOT / "data/reliability_round2_20261206"
    diagnostic = ROOT / "data/reliability_context_diagnostic_20261206"
    sources = {
        "train": previous / "train.jsonl",
        "validation": previous / "validation.jsonl",
        "test": previous / "test.jsonl",
        "holdout": diagnostic / "development.jsonl",
    }
    contents = {name: path.read_bytes() for name, path in sources.items()}
    parts = {
        name: [json.loads(line) for line in content.splitlines() if line]
        for name, content in contents.items()
    }
    check_splits(parts)
    if len(parts["holdout"]) != 40:
        raise ValueError("Expected 40 exploratory development rows")
    with ZipFile(ROOT / "results/pipeline/synthetic-scale-20261130.zip") as archive:
        old = json.loads(archive.read("training/manifest.json"))
        weights = archive.read("training/trainable_state.pt")
    if old.get("status") != "completed" or digest(weights) != old["weights_sha256"]:
        raise ValueError("Initial weights changed")

    files = {f"{name}.jsonl": content for name, content in contents.items()}
    files["initial_trainable_state.pt"] = weights
    files["split_manifest.json"] = json.dumps({
        "train_sha256": digest(contents["train"]),
        "validation_sha256": digest(contents["validation"]),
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

    if PACKAGE.exists() or DATA.exists():
        raise FileExistsError("Candidate output already exists")
    DATA.mkdir()
    (DATA / "manifest.json").write_text(json.dumps({
        "status": "prepared_not_run",
        "purpose": "exploratory candidate selection; holdout.jsonl is previously viewed development",
        "parts": {name: {"rows": len(parts[name]), "sha256": digest(content)} for name, content in contents.items()},
        "initial_weights_sha256": digest(weights),
        "candidates": [
            {"name": "head_only", "blocks": 0, "learning_rate": 0.00002},
            {"name": "last_two", "blocks": 2, "learning_rate": 0.0000002},
        ],
        "epochs": 3,
        "repeat_human": 2,
        "selection": "fixed_0_5_f1 on synthetic validation",
        "gate": "development FP <= 8/26, TP = 14/14, synthetic validation F1 >= baseline",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with ZipFile(PACKAGE, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)
    print("package_sha256", digest(PACKAGE.read_bytes()))


if __name__ == "__main__":
    main()
