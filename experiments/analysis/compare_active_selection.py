"""Сравнить две стратегии выбора кандидатов для второй разметки."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "candidate_pool"
RESULTS_ARCHIVE = ROOT / "results" / "candidate_pool_round2" / "candidate_pool_score_results.zip"
OUTPUT = ROOT / "results" / "candidate_pool_round2" / "strategy_comparison.json"

sys.path.insert(0, str(ROOT))
from experiments.preparation.select_round2 import choose_candidates  # noqa: E402


def read_jsonl(content: bytes) -> list[dict]:
    return [
        json.loads(line)
        for line in content.decode("utf-8").splitlines()
        if line.strip()
    ]


def read_inputs() -> tuple[list[dict], set[str], list[dict]]:
    candidates = read_jsonl((POOL / "candidates.jsonl").read_bytes())
    split = json.loads((POOL / "split.json").read_text(encoding="utf-8"))
    development_groups = set(split["development_groups"])
    development = [row for row in candidates if row["group"] in development_groups]
    first_round_ids = set(split["first_round_ids"])

    with ZipFile(RESULTS_ARCHIVE) as archive:
        predictions = read_jsonl(archive.read("predictions.jsonl"))

    ids = [row.get("id") for row in predictions]
    development_ids = {row["id"] for row in development}
    if len(development) != 36 or len(set(ids)) != 36 or set(ids) != development_ids:
        raise ValueError("Ожидались 36 уникальных прогнозов для development-пула")
    if len(first_round_ids) != 12 or not first_round_ids.issubset(development_ids):
        raise ValueError("Некорректный состав первой партии")

    return development, first_round_ids, predictions


def validate_scores(predictions: list[dict]) -> dict[str, float]:
    scores = {}
    for row in predictions:
        score = row.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Недопустимая оценка для {row.get('id')}")
        scores[row["id"]] = float(score)
    return scores


def summarize(selected: list[dict], scores: dict[str, float]) -> dict:
    counts = Counter(row["group"] for row in selected)
    distances = [abs(scores[row["id"]] - 0.5) for row in selected]
    return {
        "selected_ids": [row["id"] for row in selected],
        "selected": [
            {
                "id": row["id"],
                "group": row["group"],
                "score": scores[row["id"]],
                "distance_from_0_5": abs(scores[row["id"]] - 0.5),
            }
            for row in selected
        ],
        "group_counts": dict(sorted(counts.items())),
        "group_coverage": len(counts),
        "mean_uncertainty_distance": sum(distances) / len(distances),
    }


def main() -> None:
    development, first_round_ids, predictions = read_inputs()
    scores = validate_scores(predictions)
    remaining = [row for row in development if row["id"] not in first_round_ids]
    if len(remaining) != 24:
        raise ValueError("После исключения первой партии должны остаться 24 кандидата")

    scored_remaining = [{**row, "score": scores[row["id"]]} for row in remaining]
    global_top = sorted(
        scored_remaining,
        key=lambda row: (abs(row["score"] - 0.5), row["id"]),
    )[:12]
    balanced = choose_candidates(scored_remaining, first_round_ids, count=12)

    global_ids = {row["id"] for row in global_top}
    balanced_ids = {row["id"] for row in balanced}
    report = {
        "purpose": "Сравнение методов отбора для планирования второй разметки; оценка качества классификации не выполнялась.",
        "selection_time_information": "Использованы только прогнозы модели, группы и ID; метки кандидатов не читались.",
        "source_archive": str(RESULTS_ARCHIVE.relative_to(ROOT)).replace("\\", "/"),
        "development_candidates": len(development),
        "first_round_excluded": sorted(first_round_ids),
        "remaining_candidates": len(remaining),
        "batch_size": 12,
        "uncertainty_distance_definition": "abs(score - 0.5); меньшее значение означает более близкий к порогу прогноз.",
        "strategies": {
            "global_top12": summarize(global_top, scores),
            "group_balanced": summarize(balanced, scores),
        },
        "comparison": {
            "overlap_count": len(global_ids & balanced_ids),
            "overlap_ids": sorted(global_ids & balanced_ids),
            "global_only_ids": [row["id"] for row in global_top if row["id"] not in balanced_ids],
            "group_balanced_only_ids": [row["id"] for row in balanced if row["id"] not in global_ids],
        },
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
