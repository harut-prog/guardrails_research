"""Собрать пакет нового обучения на 81 подтвержденном примере."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "adaptation_round2"
OUTPUT = ROOT / "experiments" / "colab" / "horizon_round2_input.zip"


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))

    if (
        manifest["train_rows"] != 81
        or manifest["validation_rows"] != 18
        or not manifest["validation_unchanged"]
    ):
        raise ValueError("Неверный состав закрепленной учебной части")

    files = {
        "train.jsonl": (DATA / "train.jsonl").read_bytes(),
        "validation.jsonl": (DATA / "validation.jsonl").read_bytes(),
        "train_horizon_pilot.py": (
            ROOT / "experiments" / "train_horizon_pilot.py"
        ).read_bytes(),
        "split_manifest.json": (DATA / "manifest.json").read_bytes(),
    }

    if (
        hashlib.sha256(files["train.jsonl"]).hexdigest()
        != manifest["train_sha256"]
        or hashlib.sha256(files["validation.jsonl"]).hexdigest()
        != manifest["validation_sha256"]
    ):
        raise ValueError("Контрольные суммы учебных файлов не совпадают")

    bundle = {
        "purpose": "повторное обучение Horizon, 81 train и 18 validation",
        "epochs_max": 8,
        "patience": 2,
        "files": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in files.items()
        },
    }
    files["bundle_manifest.json"] = json.dumps(
        bundle,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)

    with ZipFile(OUTPUT) as archive:
        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Архив поврежден: {name}")

    print(OUTPUT)
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
