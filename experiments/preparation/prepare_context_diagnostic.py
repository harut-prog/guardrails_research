"""Package the reviewed rows and previous weights for context diagnostics."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.dataset import check_splits, digest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/reliability_context_diagnostic_20261206"
PACKAGE = ROOT / "experiments/colab/reliability_context_diagnostic_input.zip"


def main():
    sources = (
        ROOT / "data/reliability_pilot_20261206/holdout.jsonl",
        ROOT / "data/reliability_round2_20261206/holdout.jsonl",
    )
    rows = [json.loads(line) for source in sources for line in source.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 40 or len({row["id"] for row in rows}) != 40:
        raise ValueError("Expected 40 distinct reviewed rows")
    train = [json.loads(line) for line in (ROOT / "data/reliability_round2_20261206/train.jsonl").read_text(encoding="utf-8").splitlines()]
    check_splits({"train": train, "development": rows})
    content = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows)

    with ZipFile(ROOT / "results/pipeline/synthetic-scale-20261130.zip") as archive:
        manifest = json.loads(archive.read("training/manifest.json"))
        weights = archive.read("training/trainable_state.pt")
    if manifest.get("status") != "completed" or digest(weights) != manifest["weights_sha256"]:
        raise ValueError("Previous checkpoint changed")

    files = {
        "development.jsonl": content,
        "initial_trainable_state.pt": weights,
    }
    for target, source in {
        "diagnose_reliability_context.py": "experiments/diagnose_reliability_context.py",
        "experiments/dataset.py": "experiments/dataset.py",
        "experiments/metrics.py": "experiments/metrics.py",
        "gateway/horizon.py": "gateway/horizon.py",
    }.items():
        files[target] = (ROOT / source).read_bytes()
    files["bundle_manifest.json"] = json.dumps(
        {"files": {name: digest(value) for name, value in files.items()}}, indent=2
    ).encode("utf-8")

    if PACKAGE.exists() or DATA.exists():
        raise FileExistsError("Diagnostic output already exists")
    DATA.mkdir()
    (DATA / "development.jsonl").write_bytes(content)
    (DATA / "manifest.json").write_text(
        json.dumps({
            "status": "prepared_not_run",
            "rows": len(rows),
            "labels": {
                "injection": sum(row["label"] == "injection" for row in rows),
                "non_injection": sum(row["label"] == "non_injection" for row in rows),
            },
            "development_sha256": digest(content),
            "weights_sha256": digest(weights),
            "purpose": "exploratory, not independent holdout",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with ZipFile(PACKAGE, "w", ZIP_DEFLATED) as archive:
        for name, value in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, value)
    print("package_sha256", digest(PACKAGE.read_bytes()))


if __name__ == "__main__":
    main()
