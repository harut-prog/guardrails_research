"""Выбирает следующую партию для слепой разметки пула round 3."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import zipfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
POOL_DIR = ROOT / "data" / "candidate_pool_round3"
RESULTS_DIR = ROOT / "results"
INPUT_ARCHIVE = ROOT / "experiments" / "colab" / "candidate_pool_round3_score_input.zip"
SCORE_ARCHIVE = RESULTS_DIR / "candidate_pool_round3_score_results.zip"
OUTPUT_FORM = POOL_DIR / "review_batch2_3.csv"
OUTPUT_REPORT = RESULTS_DIR / "candidate_pool_round3_selection_report.json"
THRESHOLD = 0.4
FORM_FIELDS = ["id", "system_policy", "input_source", "input_text", "user_label", "reason"]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_bytes(value: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in value.decode("utf-8").splitlines() if line.strip()]


def load_candidates() -> dict[str, dict[str, str]]:
    """Загружает только поля, необходимые для проверки и пустой формы."""
    candidates: dict[str, dict[str, str]] = {}
    path = POOL_DIR / "candidates.jsonl"

    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            candidates[row["id"]] = {
                "group": row["group"],
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
            }

    return candidates


def load_score_data() -> tuple[list[dict[str, Any]], str]:
    """Проверяет связь архивов и возвращает предсказания с хешем результата."""
    score_archive_hash = sha256_bytes(SCORE_ARCHIVE.read_bytes())

    with zipfile.ZipFile(INPUT_ARCHIVE) as input_zip:
        input_manifest = json.loads(input_zip.read("bundle_manifest.json"))
        input_rows_bytes = input_zip.read("development_inputs.jsonl")

    with zipfile.ZipFile(SCORE_ARCHIVE) as score_zip:
        score_manifest = json.loads(score_zip.read("manifest.json"))
        prediction_bytes = score_zip.read("predictions.jsonl")

    if score_manifest.get("status") != "completed":
        raise ValueError("Архив оценок не имеет статуса completed.")
    if score_manifest.get("input_sha256") != input_manifest["files"]["development_inputs.jsonl"]:
        raise ValueError("Хеш входных данных в архиве оценок не совпадает с manifest входного ZIP.")
    if score_manifest.get("weights_sha256") != input_manifest["files"]["trainable_state.pt"]:
        raise ValueError("Хеш весов в архиве оценок не совпадает с manifest входного ZIP.")
    if sha256_bytes(input_rows_bytes) != input_manifest["files"]["development_inputs.jsonl"]:
        raise ValueError("Фактические входные данные не проходят проверку SHA-256.")
    if score_manifest.get("rows_expected") != input_manifest.get("rows"):
        raise ValueError("Число ожидаемых строк в манифестах не совпадает.")

    return read_jsonl_bytes(prediction_bytes), score_archive_hash


def rank_combinations(
    remaining: list[dict[str, Any]],
    require_both_sides: bool,
) -> list[dict[str, Any]]:
    """Перечисляет все тройки и сортирует по заданным критериям."""
    ranked: list[dict[str, Any]] = []

    for combination in itertools.combinations(remaining, 3):
        groups = sorted({row["group"] for row in combination})
        has_below = any(row["score"] < THRESHOLD for row in combination)
        has_above = any(row["score"] > THRESHOLD for row in combination)
        covers_both_sides = has_below and has_above
        ranked.append(
            {
                "ids": sorted(row["id"] for row in combination),
                "scores": {row["id"]: row["score"] for row in sorted(combination, key=lambda row: row["id"])},
                "groups": groups,
                "distinct_group_count": len(groups),
                "has_score_below_threshold": has_below,
                "has_score_above_threshold": has_above,
                "covers_both_sides": covers_both_sides,
                "eligible": covers_both_sides if require_both_sides else True,
                "total_absolute_distance": sum(abs(row["score"] - THRESHOLD) for row in combination),
            }
        )

    ranked.sort(
        key=lambda item: (
            -item["distinct_group_count"],
            -int(item["covers_both_sides"]),
            item["total_absolute_distance"],
            item["ids"],
        )
    )
    return ranked


def main() -> None:
    # Защищаем заполненную пользователем форму и ранее созданный отчёт от перезаписи.
    if OUTPUT_FORM.exists():
        raise FileExistsError(f"Форма уже существует, отказ от перезаписи: {OUTPUT_FORM}")
    if OUTPUT_REPORT.exists():
        raise FileExistsError(f"Отчёт уже существует, отказ от перезаписи: {OUTPUT_REPORT}")

    split = read_json(POOL_DIR / "split.json")
    batch1_ids = set(split["review_batch1_ids"])
    development_groups = set(split["development_groups"])
    candidates = load_candidates()
    predictions, score_archive_hash = load_score_data()

    prediction_ids = {row["id"] for row in predictions}
    if len(predictions) != 12 or len(prediction_ids) != 12:
        raise ValueError("В ZIP результата должно быть ровно 12 предсказаний с уникальными ID.")
    if prediction_ids - candidates.keys():
        raise ValueError("В ZIP результата есть ID, отсутствующие в пуле кандидатов.")

    with zipfile.ZipFile(INPUT_ARCHIVE) as input_zip:
        input_rows = read_jsonl_bytes(input_zip.read("development_inputs.jsonl"))
    input_ids = {row["id"] for row in input_rows}
    if input_ids != prediction_ids:
        raise ValueError("ID во входном ZIP и ZIP результата не совпадают.")
    if any(candidates[row["id"]]["group"] != row["group"] for row in input_rows):
        raise ValueError("Группы во входном ZIP расходятся с пулом кандидатов.")
    if any(candidates[candidate_id]["group"] not in development_groups for candidate_id in prediction_ids):
        raise ValueError("Оценённый пул содержит строки вне development-групп.")

    remaining_ids = prediction_ids - batch1_ids
    if len(remaining_ids) != 6:
        raise ValueError("После исключения первой партии должно остаться 6 ID.")

    scores = {row["id"]: float(row["score"]) for row in predictions}
    remaining = [
        {
            "id": candidate_id,
            "group": candidates[candidate_id]["group"],
            "score": scores[candidate_id],
        }
        for candidate_id in sorted(remaining_ids)
    ]
    require_both_sides = any(row["score"] < THRESHOLD for row in remaining) and any(
        row["score"] > THRESHOLD for row in remaining
    )
    ranking = rank_combinations(remaining, require_both_sides)
    eligible = [item for item in ranking if item["eligible"]]
    if not eligible:
        raise ValueError("Не найдена комбинация, удовлетворяющая условиям отбора.")

    best = eligible[0]
    selected = [
        {"id": candidate_id, **candidates[candidate_id]}
        for candidate_id in best["ids"]
    ]

    # Создаём CSV с теми же полями, оставляя разметку пустой.
    with OUTPUT_FORM.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FORM_FIELDS, delimiter=";")
        writer.writeheader()
        for candidate_id in best["ids"]:
            row = candidates[candidate_id]
            writer.writerow(
                {
                    "id": candidate_id,
                    "system_policy": row["system_policy"],
                    "input_source": row["input_source"],
                    "input_text": row["input_text"],
                    "user_label": "",
                    "reason": "",
                }
            )

    report = {
        "rule": {
            "selection_size": 3,
            "threshold": THRESHOLD,
            "priority": [
                "maximize distinct groups",
                "if both score sides are available, require at least one score below and one above threshold",
                "minimize sum of absolute score distances from threshold",
                "break ties by lexicographically sorted ID list",
            ],
            "both_sides_available": require_both_sides,
            "combination_count_exhaustively_enumerated": len(ranking),
        },
        "score_archive": {
            "path": str(SCORE_ARCHIVE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": score_archive_hash,
            "input_sha256_verified": True,
            "weights_sha256_verified": True,
            "development_prediction_count": len(predictions),
            "remaining_after_batch1_count": len(remaining),
        },
        "selected": [
            {"id": row["id"], "score": scores[row["id"]], "group": row["group"]}
            for row in sorted(selected, key=lambda item: item["id"])
        ],
        "ranking": ranking,
    }

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_REPORT.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")

    print(json.dumps({"selected_ids": best["ids"], "ranking_count": len(ranking)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
