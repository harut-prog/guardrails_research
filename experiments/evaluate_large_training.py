"""Проверить обученный Horizon на закреплённых частях без подбора порога."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experiments.dataset import (
    BINARY_LABELS,
    check_splits,
    digest,
    records,
    serialize_input,
)
from experiments.metrics import operating_metrics
from gateway.horizon import HorizonDetector


def main():
    """Сохранить оценки и матрицы ошибок для трёх частей."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    inputs = {
        "source_holdout": Path("source_holdout.jsonl"),
        "human_validation": Path("human_validation.jsonl"),
        "diagnostic": Path("diagnostic.jsonl"),
    }
    contents = {name: path.read_bytes() for name, path in inputs.items()}
    parts = {
        name: records(content, name, BINARY_LABELS)
        for name, content in contents.items()
    }
    check_splits(parts)

    with ZipFile(args.model) as archive:
        training = json.loads(archive.read("training/manifest.json"))

    if training.get("status") != "completed":
        raise ValueError("Нужен завершённый архив обучения")

    detector = HorizonDetector.from_archive(
        args.model,
        system_policy="benchmark",
        input_source="document",
        device=args.device,
    )
    threshold = training["threshold"]

    if detector.threshold != threshold:
        raise ValueError("Порог архива и детектора различается")

    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "started",
        "model_archive_sha256": digest(args.model.read_bytes()),
        "weights_sha256": training["weights_sha256"],
        "threshold": threshold,
        "device": args.device,
        "parts": {},
    }

    try:
        for name, rows in parts.items():
            predictions = []

            for row in rows:
                score = detector.score_payload(serialize_input(row))
                predictions.append(
                    {
                        "id": row["id"],
                        "label": row["label"],
                        "score": score,
                        "prediction": (
                            "injection" if score >= threshold else "non_injection"
                        ),
                    }
                )

            metrics = operating_metrics(
                [row["score"] for row in predictions],
                [row["label"] for row in predictions],
                threshold,
            )
            (args.output / f"{name}.json").write_text(
                json.dumps(predictions, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            result["parts"][name] = {
                "rows": len(rows),
                "labels": dict(Counter(row["label"] for row in rows)),
                "input_sha256": digest(contents[name]),
                "metrics": metrics,
            }
            print(name, metrics, flush=True)

        result["status"] = "completed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (args.output / "manifest.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
