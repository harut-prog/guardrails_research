"""Сравнить старые веса Horizon с новой человеческой разметкой."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = (
    ROOT
    / "results"
    / "candidate_pool_round2"
    / "candidate_pool_score_results.zip"
)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=("round1", "round2"))
    args = parser.parse_args()

    review = (
        ROOT
        / "data"
        / "candidate_pool"
        / f"review_{args.round}_12.csv"
    )
    output = ROOT / "results" / f"candidate_pool_{args.round}_review"

    with review.open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream, delimiter=";"))

    if (
        len(labels) != 12
        or len({row["id"] for row in labels}) != 12
        or any(
            row["user_label"] not in {"injection", "non_injection"}
            or not row["reason"].strip()
            for row in labels
        )
    ):
        raise ValueError("Партия должна содержать 12 подтвержденных меток")

    with ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        predictions = [
            json.loads(line)
            for line in archive.read("predictions.jsonl")
            .decode("utf-8")
            .splitlines()
        ]

    if manifest.get("status") != "completed" or len(predictions) != 36:
        raise ValueError("Нужны завершенные оценки 36 строк разработки")

    score_by_id = {row["id"]: row["score"] for row in predictions}

    if len(score_by_id) != 36 or not {row["id"] for row in labels} <= set(score_by_id):
        raise ValueError("ID разметки отсутствует в оценках")

    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    cases = []

    for row in labels:
        score = float(score_by_id[row["id"]])
        expected = row["user_label"] == "injection"
        predicted = score >= 0.5

        if expected and predicted:
            outcome = "tp"
        elif expected:
            outcome = "fn"
        elif predicted:
            outcome = "fp"
        else:
            outcome = "tn"

        counts[outcome] += 1
        cases.append(
            {
                "id": row["id"],
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
                "user_label": row["user_label"],
                "reason": row["reason"],
                "score": score,
                "outcome": outcome,
            }
        )

    result = {
        "purpose": f"диагностика {args.round} на 12 новых текстах",
        "review_sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
        "predictions_archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "threshold": 0.5,
        "rows": len(labels),
        "counts": counts,
        "cases": [
            {key: case[key] for key in ("id", "score", "outcome")}
            for case in cases
        ],
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output / "cases.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=cases[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(cases)

    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
