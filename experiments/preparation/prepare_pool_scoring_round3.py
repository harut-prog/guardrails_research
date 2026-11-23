"""Собрать пакет оценки 12 строк разработки третьего цикла без меток."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "candidate_pool_round3"
TRAINING = ROOT / "results" / "horizon_round2_selected_results.zip"
OUTPUT = ROOT / "experiments" / "colab" / "candidate_pool_round3_score_input.zip"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Пакет уже существует: {OUTPUT}")

    split = json.loads((POOL / "split.json").read_text(encoding="utf-8"))
    groups = set(split["development_groups"])
    rows = [
        json.loads(line)
        for line in (POOL / "candidates.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    development = [row for row in rows if row["group"] in groups]

    if len(development) != 12 or len({row["id"] for row in development}) != 12:
        raise ValueError("Ожидались 12 уникальных строк разработки")

    inputs = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in development
    ).encode("utf-8")

    with ZipFile(TRAINING) as archive:
        training_manifest = json.loads(archive.read("manifest.json"))
        weights = archive.read("trainable_state.pt")

    if training_manifest.get("status") != "completed":
        raise ValueError("Обучение Horizon не завершено")

    files = {
        "development_inputs.jsonl": inputs,
        "trainable_state.pt": weights,
        "score_candidate_pool.py": (
            ROOT / "experiments" / "score_candidate_pool.py"
        ).read_bytes(),
    }
    manifest = {
        "purpose": "оценка 12 строк разработки третьего цикла без меток",
        "rows": len(development),
        "model_epoch": training_manifest["best_epoch"],
        "model_threshold": training_manifest["threshold"],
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

    with ZipFile(OUTPUT, "x", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)

    with ZipFile(OUTPUT) as archive:
        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Неверное содержимое пакета: {name}")

    print(OUTPUT)
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
