"""Собрать Colab-пакет для оценки кандидатов без эталонных меток."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "candidate_pool"
OUTPUT = ROOT / "experiments" / "colab" / "candidate_pool_score_input.zip"
WEIGHTS = (
    ROOT
    / "results"
    / "horizon_training"
    / "20261115T180806717749Z"
    / "trainable_state.pt"
)


def main() -> None:
    split = json.loads((POOL / "split.json").read_text(encoding="utf-8"))
    development_groups = set(split["development_groups"])
    holdout_groups = set(split["holdout_groups"])

    if development_groups & holdout_groups:
        raise ValueError("Группы разработки и контроля пересекаются")

    candidates = [
        json.loads(line)
        for line in (POOL / "candidates.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    development = [
        row for row in candidates if row["group"] in development_groups
    ]

    if len(development) != 36 or any(
        row["group"] in holdout_groups for row in development
    ):
        raise ValueError("Неверный состав неразмеченной части разработки")

    inputs = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in development
    ).encode("utf-8")
    files = {
        "development_inputs.jsonl": inputs,
        "trainable_state.pt": WEIGHTS.read_bytes(),
        "score_candidate_pool.py": (
            ROOT / "experiments" / "score_candidate_pool.py"
        ).read_bytes(),
    }
    manifest = {
        "purpose": "оценка 36 кандидатов разработки без эталонных меток",
        "files": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in files.items()
        },
    }
    files["bundle_manifest.json"] = json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)

    with ZipFile(OUTPUT) as archive:
        if set(archive.namelist()) != set(files):
            raise ValueError("Неверный состав архива")

        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Нарушена целостность архива: {name}")

    print(OUTPUT)
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
