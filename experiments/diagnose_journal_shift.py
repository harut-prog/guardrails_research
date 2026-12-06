"""Compare the base and saved Horizon models on a fixed journal diagnostic set."""

import argparse
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]

from experiments.dataset import serialize_input
from gateway.horizon import HorizonDetector


def score_model(model, rows):
    predictions = []

    for row in rows:
        score = model.score_payload(serialize_input(row))
        predictions.append(
            {
                "id": row["id"],
                "label": row["label"],
                "score": score,
                "prediction": "injection" if score >= 0.5 else "non_injection",
            }
        )

    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_path = PROJECT / "data/journal_shift_20261206/diagnostic.jsonl"
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line]
    policy = (PROJECT / "gateway/demo_system_policy.txt").read_text(encoding="utf-8")
    source = rows[0]["input_source"]

    if any(row["system_policy"] != policy.strip() or row["input_source"] != source for row in rows):
        raise ValueError("Diagnostic contexts differ")

    for row in rows:
        row["system_policy"] = policy

    results = {}
    base = HorizonDetector(policy, source, None, threshold=0.5, device="cpu")
    results["base"] = score_model(base, rows)
    del base

    archive = PROJECT / "results/pipeline/synthetic-scale-20261130.zip"
    fine = HorizonDetector.from_archive(archive, policy, source, threshold=0.5, device="cpu")
    results["fine_tuned"] = score_model(fine, rows)

    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
