"""Собрать пакет нового обучения на 81 подтвержденном примере."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

# Прямой вызов из репозитория и из распакованного пакета Colab.
if not __package__ and not (Path(__file__).resolve().parent / "experiments").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dataset import describe, digest, load_development

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "adaptation_round2"
OUTPUT = ROOT / "experiments" / "colab" / "horizon_round2_input.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest, parts, contents = load_development(DATA / "manifest.json")
    if (
        len(parts["train"]) != 81
        or len(parts["validation"]) != 18
        or not manifest["validation_unchanged"]
    ):
        raise ValueError("Неверный состав закрепленной учебной части")
    files = {f"{part}.jsonl": content for part, content in contents.items()}
    files["split_manifest.json"] = (DATA / "manifest.json").read_bytes()
    for name in (
        "train_horizon_pilot.py",
        "experiments/dataset.py",
        "experiments/metrics.py",
    ):
        source = ROOT / name
        if "/" not in name:
            source = ROOT / "experiments" / name
        files[name] = source.read_bytes()

    bundle = {
        "purpose": "повторное обучение Horizon, 81 train и 18 validation",
        "epochs_max": 8,
        "patience": 2,
        "dataset": describe(parts, contents),
        "files": {name: digest(content) for name, content in files.items()},
    }
    files["bundle_manifest.json"] = json.dumps(
        bundle,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)

    with ZipFile(args.output) as archive:
        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Архив поврежден: {name}")

    print(args.output)
    print(digest(args.output.read_bytes()))


if __name__ == "__main__":
    main()
