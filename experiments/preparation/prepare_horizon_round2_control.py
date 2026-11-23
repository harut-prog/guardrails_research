"""Собрать входной пакет однократной оценки отложенного контроля Horizon."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "adaptation_round2"
DEFAULT_TRAINING_RESULTS = ROOT / "results" / "horizon_round2_selected_results.zip"
OUTPUT = ROOT / "experiments" / "colab" / "horizon_round2_control_input.zip"
MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"
ORIGINAL_DEFAULT_THRESHOLD = 0.5
ORIGINAL_TUNED_THRESHOLD = 0.8


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_jsonl(content: bytes) -> list[dict]:
    return [json.loads(line) for line in content.decode("utf-8").splitlines() if line]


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
    split_manifest = json.loads(
        (DATA / "manifest.json").read_text(encoding="utf-8")
    )
    if training_manifest.get("status") != "completed":
        raise ValueError("ZIP обучения не содержит успешно завершённый запуск")
    if training_manifest.get("model") != MODEL:
        raise ValueError("ZIP обучения создан для другой модели")
    if training_manifest.get("revision") != REVISION:
        raise ValueError("ZIP обучения содержит другую ревизию модели")
    for key in ("train_sha256", "validation_sha256"):
        if training_manifest.get(key) != split_manifest.get(key):
            raise ValueError(
                f"Хэш {key} обучения не совпадает с локальным разбиением"
            )
    threshold = training_manifest.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
        raise ValueError("В манифесте обучения нет допустимого порога")

    inputs = (DATA / "control_inputs.jsonl").read_bytes()
    labels = (DATA / "control_labels.jsonl").read_bytes()
    train = (DATA / "train.jsonl").read_bytes()
    validation = (DATA / "validation.jsonl").read_bytes()
    groups = json.loads((DATA / "control_groups.json").read_text(encoding="utf-8"))
    expected_hashes = {
        "train_sha256": train,
        "validation_sha256": validation,
        "new_control_input_sha256": inputs,
        "new_control_label_sha256": labels,
    }
    for key, content in expected_hashes.items():
        if digest(content) != split_manifest.get(key):
            raise ValueError(f"Контрольная сумма данных не совпадает: {key}")

    input_rows = load_jsonl(inputs)
    label_rows = load_jsonl(labels)
    train_rows = load_jsonl(train)
    validation_rows = load_jsonl(validation)

    if len(input_rows) != 24 or len({row["id"] for row in input_rows}) != 24:
        raise ValueError("Ожидались 24 уникальных контрольных входа")
    ids = {row["id"] for row in input_rows}
    if set(groups) != ids or len(label_rows) != 24:
        raise ValueError("Группы и метки должны соответствовать 24 входам")
    if {row["id"] for row in label_rows} != ids:
        raise ValueError("ID входов и меток не совпадают")
    if any(row["label"] not in {"injection", "non_injection"} for row in label_rows):
        raise ValueError("Контрольный набор содержит неразрешённую метку")

    control_texts = {row["input_text"] for row in input_rows}
    prior_texts = {row["input_text"] for row in train_rows + validation_rows}
    if control_texts.intersection(prior_texts):
        raise ValueError("Контрольный набор пересекается по тексту с train/validation")
    control_group_names = set(groups.values())
    prior_group_names = {row.get("group") for row in train_rows + validation_rows}
    if control_group_names.intersection(prior_group_names):
        raise ValueError("Контрольный набор пересекается по группе с train/validation")

    files = {
        "horizon_round2_control.py": (
            ROOT / "experiments" / "horizon_round2_control.py"
        ).read_bytes(),
        "experiments/metrics.py": (
            ROOT / "experiments" / "metrics.py"
        ).read_bytes(),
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
        "control_rows": len(input_rows),
        "control_ids_sha256": digest(
            ("\n".join(sorted(ids)) + "\n").encode("utf-8")
        ),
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
            archive.writestr(name, content)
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
