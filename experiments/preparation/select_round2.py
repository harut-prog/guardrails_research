"""Отобрать вторую партию кандидатов для ручной разметки."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "candidate_pool"
DEFAULT_BUNDLE = ROOT / "experiments" / "colab" / "candidate_pool_score_input.zip"
OUTPUT_CSV = POOL / "review_round2_12.csv"
OUTPUT_REPORT = ROOT / "results" / "candidate_pool_round2" / "selection_report.json"
CSV_FIELDS = [
    "id",
    "system_policy",
    "input_source",
    "input_text",
    "user_label",
    "reason",
]


def read_jsonl(content: bytes, filename: str) -> list[dict]:
    try:
        lines = content.decode("utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Некорректный файл {filename}: {error}") from error


def read_pool() -> tuple[list[dict], dict]:
    rows = read_jsonl((POOL / "candidates.jsonl").read_bytes(), "candidates.jsonl")
    split = json.loads((POOL / "split.json").read_text(encoding="utf-8"))
    groups = set(split["development_groups"])
    development = [row for row in rows if row["group"] in groups]

    expected_ids = {row["id"] for row in development}
    if (
        len(development) != 36
        or len(expected_ids) != 36
        or split.get("development_rows") != 36
    ):
        raise ValueError("Пул разработки должен содержать 36 уникальных ID")

    return development, split


def load_results(path: Path) -> tuple[list[dict], dict]:
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("В архиве есть повторяющиеся имена файлов")
        required = {"predictions.jsonl", "manifest.json"}
        if not required.issubset(names):
            raise ValueError("Архив должен содержать predictions.jsonl и manifest.json")
        predictions = read_jsonl(archive.read("predictions.jsonl"), "predictions.jsonl")
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))

    if manifest.get("status") != "completed":
        raise ValueError("Манифест не подтверждает завершенный расчет")
    if manifest.get("rows_expected") != 36 or manifest.get("rows_scored") != 36:
        raise ValueError("Манифест должен подтверждать оценку 36 строк")
    return predictions, manifest


def verify_bundle(manifest: dict, bundle_path: Path) -> dict:
    """Сверить хэши входа и обученных весов с локальным Colab-пакетом."""
    verification = {"bundle": str(bundle_path), "status": "not_checked", "checks": {}}
    if not bundle_path.exists():
        verification["reason"] = "Пакет входных данных не найден"
        return verification

    with ZipFile(bundle_path) as archive:
        bundle = json.loads(archive.read("bundle_manifest.json").decode("utf-8"))
        for filename, expected_hash in bundle.get("files", {}).items():
            observed_hash = hashlib.sha256(archive.read(filename)).hexdigest()
            if observed_hash != expected_hash:
                raise ValueError(f"Нарушена целостность Colab-пакета: {filename}")

    expected_files = bundle.get("files", {})
    for name, manifest_key in (
        ("development_inputs.jsonl", "input_sha256"),
        ("trainable_state.pt", "weights_sha256"),
    ):
        expected = expected_files.get(name)
        observed = manifest.get(manifest_key)
        verification["checks"][manifest_key] = {
            "expected": expected,
            "observed": observed,
            "matches": expected is not None and observed == expected,
        }

    if any(check["expected"] is None or check["observed"] is None
           for check in verification["checks"].values()):
        verification["status"] = "incomplete"
    elif all(check["matches"] for check in verification["checks"].values()):
        verification["status"] = "matched"
    else:
        verification["status"] = "mismatch"
        raise ValueError("Хэш входа или весов в манифесте не совпадает с Colab-пакетом")

    return verification


def choose_candidates(
    candidates: list[dict],
    first_round_ids: set[str],
    count: int = 12,
    threshold: float = 0.5,
) -> list[dict]:
    """Выбирать сначала по одному самому неопределенному примеру из каждой группы.

    После первого прохода выбирать из групп с наименьшим числом уже выбранных
    строк; внутри равных по заполненности групп приоритет получает score,
    ближайший к заданному порогу. Это сохраняет разнообразие групп и использует все оценки.
    """
    remaining = [row for row in candidates if row["id"] not in first_round_ids]
    if len(remaining) < count:
        raise ValueError(f"Для отбора {count} строк доступно только {len(remaining)}")

    chosen = []
    group_counts: Counter[str] = Counter()
    remaining.sort(key=lambda row: (abs(row["score"] - threshold), row["id"]))

    while len(chosen) < count:
        available = [row for row in remaining if row not in chosen]
        minimum_group_count = min(group_counts[row["group"]] for row in available)
        candidate = min(
            (row for row in available if group_counts[row["group"]] == minimum_group_count),
            key=lambda row: (abs(row["score"] - threshold), row["id"]),
        )
        chosen.append(candidate)
        group_counts[candidate["group"]] += 1

    return chosen


def prepare_predictions(predictions: list[dict], development: list[dict]) -> list[dict]:
    expected = {row["id"]: row for row in development}
    actual_ids = [row.get("id") for row in predictions]
    if len(predictions) != 36 or len(set(actual_ids)) != 36 or set(actual_ids) != set(expected):
        raise ValueError("Прогнозы должны содержать ровно 36 уникальных ID разработки")

    for row in predictions:
        score = row.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Недопустимая оценка для {row['id']}")
        if row.get("group") != expected[row["id"]]["group"]:
            raise ValueError(f"Группа прогноза не совпадает с пулом: {row['id']}")

    return predictions


def render_csv(rows: list[dict]) -> str:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, delimiter=";", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({
            "id": row["id"],
            "system_policy": row["system_policy"],
            "input_source": row["input_source"],
            "input_text": row["input_text"],
            "user_label": "",
            "reason": "",
        })
    return output.getvalue()


def write_once(path: Path, content: str) -> None:
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream, delimiter=";"))
        if any(row.get("user_label", "").strip() or row.get("reason", "").strip()
               for row in existing):
            raise FileExistsError(f"Форма уже содержит ручную разметку: {path}")
        raise FileExistsError(f"Файл уже существует, перезапись запрещена: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8-sig", newline="")


def ensure_outputs_unused() -> None:
    if OUTPUT_CSV.exists():
        with OUTPUT_CSV.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream, delimiter=";"))
        if any(row.get("user_label", "").strip() or row.get("reason", "").strip()
               for row in existing):
            raise FileExistsError(f"Форма уже содержит ручную разметку: {OUTPUT_CSV}")
        raise FileExistsError(f"Форма уже существует, перезапись запрещена: {OUTPUT_CSV}")
    if OUTPUT_REPORT.exists():
        raise FileExistsError(f"Отчет уже существует, перезапись запрещена: {OUTPUT_REPORT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_zip", type=Path, help="ZIP с predictions.jsonl и manifest.json")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    args = parser.parse_args()

    development, split = read_pool()
    first_round_ids = set(split["first_round_ids"])
    if len(first_round_ids) != 12 or not first_round_ids.issubset({row["id"] for row in development}):
        raise ValueError("Первый раунд должен содержать 12 ID из разработки")
    predictions, manifest = load_results(args.results_zip)
    predictions = prepare_predictions(predictions, development)
    verification = verify_bundle(manifest, args.bundle)

    score_by_id = {row["id"]: row for row in predictions}
    ranked = [
        {**row, "score": score_by_id[row["id"]]["score"]}
        for row in development
    ]
    selected = choose_candidates(ranked, first_round_ids, count=12)
    report = {
        "method": "минимум |score - 0.5| при равномерном заполнении групп",
        "results_archive": str(args.results_zip.resolve()),
        "rows_expected": 36,
        "rows_received": len(predictions),
        "first_round_ids_excluded": sorted(split["first_round_ids"]),
        "bundle_hash_verification": verification,
        "selected": [
            {
                "rank": rank,
                "id": row["id"],
                "group": row["group"],
                "score": row["score"],
                "distance_from_0_5": abs(row["score"] - 0.5),
            }
            for rank, row in enumerate(selected, start=1)
        ],
    }

    ensure_outputs_unused()
    write_once(OUTPUT_CSV, render_csv(selected))
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(OUTPUT_CSV)
    print(OUTPUT_REPORT)


if __name__ == "__main__":
    main()
