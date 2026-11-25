"""Проверить данные, обучить Horizon и собрать архив одного запуска."""

import argparse
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.closed_control import MINIMUM_BINARY_ROWS, load_reservation
from experiments.dataset import (
    BINARY_LABELS,
    INPUT_FIELDS,
    LABELS,
    check_splits,
    describe,
    digest,
    load_control,
    load_development,
    read_bytes,
    records,
)
from experiments.metrics import operating_metrics
from gateway.core import process
from gateway.horizon import HorizonDetector


def write_json(path: Path, value: dict | list, mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def evaluate_gateway(rows, detector):
    predictions = []
    for row in rows:
        detector.system_policy, detector.input_source = (
            row[key] for key in INPUT_FIELDS[:2]
        )
        response = process(row["input_text"], detector=detector)
        if response["decision"] == "error":
            raise RuntimeError(f"Отказ шлюза на строке {row['id']}")
        predictions.append(
            {
                "id": row["id"],
                "decision": response["decision"],
                "score": response["score"],
            }
        )
    return predictions


def open_control(
    directory, run_directory, dataset_sha, input_rows, reservation, detector, training
):
    if (directory / "opened.json").exists():
        raise FileExistsError("Контроль уже открыт")
    threshold = training["threshold"]
    sealed = json.loads((directory / "sealed.json").read_bytes())
    if (
        sealed["reservation_sha256"] != digest(read_bytes(directory / "manifest.json"))
        or sealed["data_sha256"] != dataset_sha
        or sealed["control_input_sha256"] != reservation["control_input_sha256"]
        or sealed["control_groups_sha256"] != reservation["control_groups_sha256"]
    ):
        raise ValueError("Контроль закреплен для других данных")
    predictions = evaluate_gateway(input_rows, detector)
    write_json(run_directory / "control-predictions.json", predictions, "x")
    write_json(
        directory / "opened.json",
        {
            "run": run_directory.name,
            "threshold": threshold,
            "weights_sha256": training["weights_sha256"],
            "sealed_manifest_sha256": digest(read_bytes(directory / "sealed.json")),
        },
        "x",
    )
    labels = json.loads(
        read_bytes(directory / "control_labels.json", sealed["labels_sha256"])
    )
    fingerprint = sealed["labels_sha256"]
    by_id = {row["id"]: row["label"] for row in labels}
    if (
        len(by_id) != len(labels)
        or by_id.keys() != {row["id"] for row in input_rows}
        or not set(by_id.values()) <= LABELS
    ):
        raise ValueError("Контрольные метки относятся к другим входам")
    binary = [row for row in predictions if by_id[row["id"]] in BINARY_LABELS]
    if len(binary) < MINIMUM_BINARY_ROWS:
        raise ValueError("В контроле меньше 60 бинарных меток")
    scores = [row["score"] for row in binary]
    known = [by_id[row["id"]] for row in binary]
    if set(known) != BINARY_LABELS:
        raise ValueError("В контроле отсутствует один из двух классов")
    return {
        "metrics": operating_metrics(scores, known, threshold),
        "labels_sha256": fingerprint,
        "binary_rows": len(binary),
    }


def run(args) -> Path:
    _, parts, contents = load_development(args.data)
    reservation, control_bytes, groups = load_reservation(args.control)
    control = load_control(control_bytes, groups=groups)
    diagnostic_bytes = (args.control / "diagnostic.jsonl").read_bytes()
    diagnostic = records(diagnostic_bytes, "diagnostic", BINARY_LABELS)
    check_splits({**parts, "control": control, "diagnostic": diagnostic})
    reference = None
    if args.open_control and (
        not (args.control / "sealed.json").is_file()
        or not (args.control / "control_labels.json").is_file()
        or (args.control / "opened.json").exists()
    ):
        raise ValueError("Для оценки требуется закрепленный, еще не открытый контроль")
    if args.open_control:
        with ZipFile(args.reference_archive) as archive:
            reference = json.loads(archive.read("training/manifest.json"))

    metadata = describe(parts, contents)
    metadata["reserved_control"] = reservation
    metadata["diagnostic"] = describe(
        {"diagnostic": diagnostic}, {"diagnostic": diagnostic_bytes}
    )["parts"]["diagnostic"]
    fingerprint = digest(json.dumps(metadata, sort_keys=True).encode())[:12]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = args.runs / f"{stamp}-{fingerprint}"
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "data.json", metadata)
    steps = [{"step": "data", "status": "completed"}]

    def record(step, status):
        steps.append({"step": step, "status": status})
        write_json(directory / "journal.json", steps)
        (directory / "journal.txt").write_text(
            "".join(f"{row['step']} {row['status']}\n" for row in steps),
            encoding="utf-8",
        )

    code = [
        Path(__file__),
        Path(__file__).with_name("dataset.py"),
        Path(__file__).with_name("metrics.py"),
        Path(__file__).with_name("train_horizon_pilot.py"),
        Path(__file__).resolve().parents[1] / "gateway" / "core.py",
        Path(__file__).resolve().parents[1] / "gateway" / "horizon.py",
    ]
    write_json(
        directory / "code.json", {path.name: digest(path.read_bytes()) for path in code}
    )
    training_dir = directory / "training"
    command = [
        sys.executable,
        "-m",
        "experiments.train_horizon_pilot",
        "--output",
        str(training_dir),
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--blocks",
        str(args.blocks),
    ]
    if args.base_model:
        command.extend(["--base-model", str(args.base_model)])
    with (
        TemporaryDirectory(prefix="guardrails-input-", dir=directory) as temp,
        (directory / "training.log").open("x", encoding="utf-8") as logfile,
    ):
        snapshot = Path(temp)
        dataset_hashes = {name: digest(raw) for name, raw in contents.items()}
        for name, raw in contents.items():
            (snapshot / f"{name}.jsonl").write_bytes(raw)
        write_json(
            snapshot / "manifest.json",
            {f"{name}_sha256": sha for name, sha in dataset_hashes.items()},
        )
        record("training", "started")
        try:
            subprocess.run(
                [*command, "--data", str(snapshot / "manifest.json")],
                stdout=logfile,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except subprocess.CalledProcessError:
            record("training", "failed")
            raise
    record("training", "completed")

    manifest = json.loads((training_dir / "manifest.json").read_bytes())
    if manifest["status"] != "completed":
        raise ValueError("Не получена закрепленная конфигурация")
    if any(manifest[f"{name}_sha256"] != sha for name, sha in dataset_hashes.items()):
        raise ValueError("Обучение использовало другое разбиение")
    if args.open_control and manifest != reference:
        raise ValueError("Результат обучения отличается от заранее выбранного запуска")
    detector = HorizonDetector(
        "validation",
        "document",
        training_dir / "trainable_state.pt",
        manifest["threshold"],
        args.base_model,
        manifest["trainable_blocks"],
        args.device,
    )
    val_predictions = evaluate_gateway(parts["validation"], detector)
    reference = json.loads(
        (training_dir / f"validation_epoch_{manifest['best_epoch']}.json").read_bytes()
    )["predictions"]
    offsets = [
        abs(score["score"] - expected["score"])
        if score["id"] == expected["id"]
        else math.inf
        for score, expected in zip(val_predictions, reference, strict=True)
    ]
    delta = max(offsets)
    if delta > 1e-6:
        raise RuntimeError("Оценки шлюза отличаются от оценок обучения")
    metrics = operating_metrics(
        [row["score"] for row in val_predictions],
        [row["label"] for row in parts["validation"]],
        manifest["threshold"],
    )
    if metrics != manifest["selected_validation"]:
        raise ValueError("Решения шлюза отличаются в закрепленной точке")
    write_json(
        directory / "gateway-validation.json",
        {
            "max_abs_score_delta": delta,
            "predictions": val_predictions,
            "metrics": metrics,
        },
    )
    record("gateway_validation", "completed")

    if args.open_control:
        try:
            result = open_control(
                args.control,
                directory,
                dataset_hashes,
                control,
                reservation,
                detector,
                manifest,
            )
        except Exception:
            record("control", "failed")
            raise
        write_json(directory / "control.json", result)
    record("control", "completed" if args.open_control else "sealed_inputs_only")
    record("archive", "prepared")
    archive_path = directory / "run.zip"
    include = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name != "training.log"
    ]
    with ZipFile(archive_path, "x") as archive:
        for path in sorted(include):
            archive.writestr(
                ZipInfo(path.relative_to(directory).as_posix()),
                path.read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Поврежденный архив")
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--open-control", action="store_true")
    parser.add_argument("--reference-archive", type=Path)
    args = parser.parse_args()
    if args.open_control != bool(args.reference_archive):
        parser.error("--open-control и --reference-archive указываются вместе")
    if args.epochs < 1 or args.patience < 0 or args.blocks < 1:
        parser.error(
            "epochs и blocks должны быть положительными, patience неотрицательным"
        )
    print(run(args))


if __name__ == "__main__":
    main()
