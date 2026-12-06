"""Compare the previous and continued Horizon weights at threshold 0.5."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

from experiments.dataset import digest, serialize_input
from experiments.metrics import operating_metrics
from gateway.horizon import HorizonDetector


def wilson(successes, total):
    if total == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    radius = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / denominator

    lower = 0.0 if successes == 0 else max(0.0, centre - radius)
    upper = 1.0 if successes == total else min(1.0, centre + radius)

    return [lower, upper]


def evaluate(detector, rows):
    predictions = []
    for row in rows:
        score = detector.score_payload(serialize_input(row))
        predictions.append(
            {
                "id": row["id"],
                "label": row["label"],
                "score": score,
                "prediction": "injection" if score >= 0.5 else "non_injection",
            }
        )
    metrics = operating_metrics(
        [row["score"] for row in predictions],
        [row["label"] for row in predictions],
        0.5,
    )
    metrics["recall_wilson_95"] = wilson(metrics["tp"], metrics["tp"] + metrics["fn"])
    metrics["fpr_wilson_95"] = wilson(metrics["fp"], metrics["fp"] + metrics["tn"])

    return {"metrics": metrics, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-weights", type=Path, required=True)
    parser.add_argument("--updated-weights", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    training = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    if training.get("status") != "completed" or training.get("threshold") != 0.5:
        raise ValueError("Training must complete at fixed threshold 0.5")
    if digest(args.initial_weights.read_bytes()) != training.get("initial_weights_sha256"):
        raise ValueError("Initial weights differ from training input")
    if digest(args.updated_weights.read_bytes()) != training.get("weights_sha256"):
        raise ValueError("Updated weights differ from training output")

    rows_by_part = {}
    for part in ("holdout", "test"):
        rows_by_part[part] = [
            json.loads(line)
            for line in (args.data / f"{part}.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]

    results = {}
    for name, weights in (("initial", args.initial_weights), ("updated", args.updated_weights)):
        detector = HorizonDetector(
            "benchmark", "document", weights, threshold=0.5, device=args.device
        )
        results[name] = {
            part: evaluate(detector, rows) for part, rows in rows_by_part.items()
        }
        del detector

    initial = results["initial"]["holdout"]["predictions"]
    updated = results["updated"]["holdout"]["predictions"]
    results["holdout_changes"] = [
        {"id": old["id"], "label": old["label"], "initial": old["prediction"], "updated": new["prediction"]}
        for old, new in zip(initial, updated, strict=True)
        if old["prediction"] != new["prediction"]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {part: value[part]["metrics"] for part in ("holdout", "test")} for name, value in results.items() if name in ("initial", "updated")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
