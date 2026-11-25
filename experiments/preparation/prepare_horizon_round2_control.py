"""Собрать входной пакет однократной оценки отложенного контроля Horizon."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

# Прямой вызов из репозитория и из распакованного пакета Colab.
if not __package__ and not (Path(__file__).resolve().parent / "experiments").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dataset import (
    check_splits,
    digest,
    load_control,
    load_development,
    read_bytes,
)
from experiments.metrics import threshold_is_valid

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "adaptation_round2"
DEFAULT_TRAINING_RESULTS = ROOT / "results" / "horizon_round2_selected_results.zip"
OUTPUT = ROOT / "experiments" / "colab" / "horizon_round2_control_input.zip"
MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"
ORIGINAL_DEFAULT_THRESHOLD = 0.5
ORIGINAL_TUNED_THRESHOLD = 0.8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "training_results",
        nargs="?",
        type=Path,
        default=DEFAULT_TRAINING_RESULTS,
        help="ZIP успешного обучения с manifest.json и trainable_state.pt",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Пакет уже существует: {output}")
    training_zip = args.training_results.resolve()
    if not training_zip.is_file():
        raise FileNotFoundError(f"Не найден ZIP обучения: {training_zip}")

    with ZipFile(training_zip) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("ZIP обучения содержит повторяющиеся пути")
        required = {"manifest.json", "trainable_state.pt"}
        if not required.issubset(names):
            raise ValueError("В ZIP обучения отсутствуют манифест или веса")
        training_manifest_bytes = archive.read("manifest.json")
        weights = archive.read("trainable_state.pt")

    training_manifest = json.loads(training_manifest_bytes.decode("utf-8"))
    split_manifest, parts, _ = load_development(DATA / "manifest.json")
    if training_manifest.get("status") != "completed":
        raise ValueError("ZIP обучения не содержит успешно завершённый запуск")
    if training_manifest.get("model") != MODEL:
        raise ValueError("ZIP обучения создан для другой модели")
    if training_manifest.get("revision") != REVISION:
        raise ValueError("ZIP обучения содержит другую ревизию модели")
    for key in ("train_sha256", "validation_sha256"):
        if training_manifest.get(key) != split_manifest.get(key):
            raise ValueError(f"Хэш {key} обучения не совпадает с локальным разбиением")
    threshold = training_manifest.get("threshold")
    if not threshold_is_valid(threshold):
        raise ValueError("В манифесте обучения нет допустимого порога")

    inputs = read_bytes(
        DATA / "control_inputs.jsonl", split_manifest["new_control_input_sha256"]
    )
    labels = read_bytes(
        DATA / "control_labels.jsonl", split_manifest["new_control_label_sha256"]
    )
    group_bytes = (DATA / "control_groups.json").read_bytes()
    groups = json.loads(group_bytes)
    control = load_control(inputs, labels, groups)
    if len(control) != 24:
        raise ValueError("Ожидались 24 контрольных входа")
    check_splits({**parts, "control": control})
    ids = {row["id"] for row in control}

    files = {
        "horizon_round2_control.py": (
            ROOT / "experiments" / "horizon_round2_control.py"
        ).read_bytes(),
        "experiments/metrics.py": (ROOT / "experiments" / "metrics.py").read_bytes(),
        "experiments/dataset.py": (ROOT / "experiments/dataset.py").read_bytes(),
        "control_groups.json": group_bytes,
        "trainable_state.pt": weights,
        "training_manifest.json": training_manifest_bytes,
        "control_inputs.jsonl": inputs,
        "control_labels.jsonl": labels,
    }
    bundle_manifest = {
        "purpose": "Однократная оценка 24 отложенных примеров; метки используются после предсказаний",
        "model": MODEL,
        "revision": REVISION,
        "thresholds": {
            "original_default": ORIGINAL_DEFAULT_THRESHOLD,
            "original_tuned": ORIGINAL_TUNED_THRESHOLD,
            "adapted": threshold,
        },
        "original_tuned_threshold_source": "Original model validation selection; fixed before opening the held-out control labels",
        "training_results_zip": training_zip.name,
        "training_results_zip_sha256": digest(training_zip.read_bytes()),
        "control_rows": len(control),
        "control_ids_sha256": digest(("\n".join(sorted(ids)) + "\n").encode("utf-8")),
        "trainable_state_sha256": digest(weights),
        "files": {name: digest(content) for name, content in files.items()},
        "split_checks": {
            "control_vs_train_validation_text_overlap": 0,
            "control_vs_train_validation_group_overlap": 0,
        },
    }
    files["bundle_manifest.json"] = json.dumps(
        bundle_manifest, ensure_ascii=False, indent=2
    ).encode("utf-8")

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    with ZipFile(output) as archive:
        if set(archive.namelist()) != set(files):
            raise ValueError("Состав собранного ZIP не совпадает с исходниками")
        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Ошибка проверки содержимого ZIP: {name}")

    print(output)
    print(digest(output.read_bytes()))


if __name__ == "__main__":
    main()
