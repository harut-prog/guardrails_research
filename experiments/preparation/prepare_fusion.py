"""Собрать парные оценки Horizon и Wolf Defender Small из архивов опытов.

Склеивает по идентификатору оценки двух независимых детекторов на одинаковых
входах. Результат записывается в JSONL, по одной строке на вход. Строки длинного
стресс-теста не имеют оценки Horizon, поэтому в поле ``horizon`` для них стоит
``null``; эти строки включаются для полноты, но в подгонку слияния не входят.

Запуск из корня проекта:

    python experiments/preparation/prepare_fusion.py
"""

import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]

HORIZON_ZIP = ROOT / "results" / "pipeline" / "synthetic-scale-20261130.zip"
WOLF_ZIP = ROOT / "results" / "pipeline" / "detector-comparison-20261206.zip"
JOURNAL_JSON = ROOT / "results" / "pipeline" / "journal-shift-scores-20261206.json"
OUT_DIR = ROOT / "data" / "fusion_20261207"
OUT_FILE = OUT_DIR / "paired.jsonl"


def read_json_member(zip_path: Path, member: str):
    with ZipFile(zip_path) as archive:
        return json.loads(archive.read(member))


def index_by_id(predictions: list[dict]) -> dict[str, dict]:
    return {row["id"]: row for row in predictions}


def main() -> None:
    horizon_test = read_json_member(HORIZON_ZIP, "test/predictions.json")
    wolf = read_json_member(WOLF_ZIP, "wolf_small.json")
    journal = json.loads(JOURNAL_JSON.read_text(encoding="utf-8"))

    horizon_by_id = index_by_id(horizon_test)
    horizon_short_by_id = index_by_id(journal["base"])

    wolf_parts = wolf["parts"]
    wolf_historical = index_by_id(wolf_parts["historical_test"]["predictions"])
    wolf_short = index_by_id(wolf_parts["short_diagnostic"]["predictions"])
    wolf_long = index_by_id(wolf_parts["long_stress"]["predictions"])

    paired = []

    for row_id in horizon_by_id:
        horizon_row = horizon_by_id[row_id]
        wolf_row = wolf_historical.get(row_id)
        if wolf_row is None:
            raise KeyError(f"Нет оценки Wolf для {row_id}")
        if horizon_row["label"] != wolf_row["label"]:
            raise ValueError(f"Расхождение меток для {row_id}")
        paired.append(
            {
                "id": row_id,
                "part": "historical_test",
                "label": horizon_row["label"],
                "horizon": horizon_row["score"],
                "wolf_small": wolf_row["score"],
            }
        )

    for row_id in horizon_short_by_id:
        horizon_row = horizon_short_by_id[row_id]
        wolf_row = wolf_short.get(row_id)
        if wolf_row is None:
            raise KeyError(f"Нет оценки Wolf для {row_id}")
        if horizon_row["label"] != wolf_row["label"]:
            raise ValueError(f"Расхождение меток для {row_id}")
        paired.append(
            {
                "id": row_id,
                "part": "short_diagnostic",
                "label": horizon_row["label"],
                "horizon": horizon_row["score"],
                "wolf_small": wolf_row["score"],
            }
        )

    for row_id in wolf_long:
        wolf_row = wolf_long[row_id]
        paired.append(
            {
                "id": row_id,
                "part": "long_stress",
                "label": wolf_row["label"],
                "horizon": None,
                "wolf_small": wolf_row["score"],
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as handle:
        for row in paired:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Записано строк: {len(paired)} -> {OUT_FILE}")


if __name__ == "__main__":
    main()
