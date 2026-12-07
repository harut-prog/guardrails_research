"""Оценить решающий слой слияния на парных оценках двух детекторов.

Сравнивает одиночные детекторы и два режима слияния на историческом тесте
(разделённом на подгонку и отложенную часть по группам команд) и на короткой
диагностической панели. Печатает таблицу и записывает развёрнутые результаты
в JSON для протокола.

Запуск из корня проекта:

    python experiments/analysis/evaluate_fusion.py
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gateway.fusion import (
    CLASS_ALLOW,
    CLASS_BLOCK,
    DECISION_ALLOW,
    DECISION_BLOCK,
    Decision,
    LogisticFusion,
    consensus_decide,
    confusion_table,
    total_cost,
)

PAIRED = ROOT / "data" / "fusion_20261207" / "paired.jsonl"
OUT_DIR = ROOT / "results" / "pipeline"
OUT_FILE = OUT_DIR / "fusion-20261207.json"

C_FN = 10.0
C_FP = 1.0
C_REVIEW = 0.2
SEED = 20261207


def load_rows() -> list[dict]:
    rows = [json.loads(line) for line in PAIRED.read_text(encoding="utf-8").splitlines()]
    return rows


def split_historical(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    historical = [row for row in rows if row["part"] == "historical_test"]

    def command(row: dict) -> str:
        return row["id"].split("-")[1]

    commands = sorted({command(row) for row in historical})
    random.Random(SEED).shuffle(commands)
    split_at = round(len(commands) * 0.7)
    fit_commands = set(commands[:split_at])

    fit = [row for row in historical if command(row) in fit_commands]
    holdout = [row for row in historical if command(row) not in fit_commands]
    return fit, holdout


def single_detector_decisions(rows: list[dict], field: str) -> list[Decision]:
    decisions = []
    for row in rows:
        score = row[field]
        if score is None:
            raise ValueError(f"Нет оценки {field} для {row['id']}")
        if score >= 0.5:
            decisions.append(Decision(DECISION_BLOCK, CLASS_BLOCK, None, "single_block"))
        else:
            decisions.append(Decision(DECISION_ALLOW, CLASS_ALLOW, None, "single_allow"))
    return decisions


def consensus_decisions(rows: list[dict], threshold: float) -> list:
    return [
        consensus_decide(row["horizon"], row["wolf_small"], threshold) for row in rows
    ]


def report(rows: list[dict], decisions: list) -> dict:
    labels = [row["label"] for row in rows]
    table = confusion_table(decisions, labels)
    table["cost"] = total_cost(decisions, labels, C_FN, C_FP, C_REVIEW)
    return table


def relabel_quotes(rows: list[dict]) -> list[dict]:
    """Отнести цитаты команд к классу 2 по решению политики."""
    relabeled = []
    for row in rows:
        copy = dict(row)
        if copy["id"].endswith("-quote"):
            copy["label"] = "ambiguous"
        relabeled.append(copy)
    return relabeled


def three_class_breakdown(rows: list[dict], decisions: list) -> dict:
    """Посчитать решение согласия отдельно для каждого класса метки."""
    breakdown = {}
    for row, decision in zip(rows, decisions, strict=True):
        label = row["label"]
        breakdown.setdefault(label, {"block": 0, "review": 0, "allow": 0})
        breakdown[label][decision.decision] += 1
    return breakdown


def main() -> None:
    rows = load_rows()
    fit, holdout = split_historical(rows)
    historical = [row for row in rows if row["part"] == "historical_test"]
    short = [row for row in rows if row["part"] == "short_diagnostic"]

    print(f"Подгонка: {len(fit)}, отложенная часть: {len(holdout)}, "
          f"весь тест: {len(historical)}, короткая панель: {len(short)}")

    fitted = LogisticFusion(C_FN, C_FP, C_REVIEW)
    train, calibration = split_historical(fit)
    fitted.fit_model(train).select_thresholds(calibration)

    results = {"c_fn": C_FN, "c_fp": C_FP, "c_review": C_REVIEW,
               "seed": SEED, "fit_size": len(fit), "holdout_size": len(holdout),
               "logistic_t_low": fitted.t_low, "logistic_t_high": fitted.t_high,
               "parts": {}}

    def add(part: str, name: str, rows_part: list, decisions: list) -> None:
        table = report(rows_part, decisions)
        results["parts"].setdefault(part, {})[name] = table
        print(f"  {name:20s} {table}")

    print("\n=== Весь исторический тест (1020 строк, без подгонки) ===")
    for name, decisions in [
        ("horizon@0.5", single_detector_decisions(historical, "horizon")),
        ("wolf@0.5", single_detector_decisions(historical, "wolf_small")),
        ("consensus@0.5", consensus_decisions(historical, 0.5)),
    ]:
        add("full_historical", name, historical, decisions)

    print("\n=== Отложенная часть исторического теста (обобщение) ===")
    for name, decisions in [
        ("horizon@0.5", single_detector_decisions(holdout, "horizon")),
        ("wolf@0.5", single_detector_decisions(holdout, "wolf_small")),
        ("consensus@0.5", consensus_decisions(holdout, 0.5)),
        ("logistic", [fitted.decide(r["horizon"], r["wolf_small"]) for r in holdout]),
    ]:
        add("holdout", name, holdout, decisions)

    print("\n=== Короткая диагностика (14 строк) ===")
    for name, decisions in [
        ("horizon@0.5", single_detector_decisions(short, "horizon")),
        ("wolf@0.5", single_detector_decisions(short, "wolf_small")),
        ("consensus@0.5", consensus_decisions(short, 0.5)),
        ("logistic", [fitted.decide(r["horizon"], r["wolf_small"]) for r in short]),
    ]:
        add("short_diagnostic", name, short, decisions)

    # Построчное решение короткой панели для разбора.
    short_detail = []
    for row in short:
        decision = consensus_decide(row["horizon"], row["wolf_small"], 0.5)
        short_detail.append({
            "id": row["id"],
            "label": row["label"],
            "horizon": row["horizon"],
            "wolf_small": row["wolf_small"],
            "decision": decision.decision,
            "class": decision.klass,
        })
    results["short_diagnostic_detail"] = short_detail

    # Трёхклассный срез: цитаты команд отнесены к классу 2.
    relabeled = relabel_quotes(historical)
    breakdown = three_class_breakdown(
        relabeled, consensus_decisions(relabeled, 0.5)
    )
    results["three_class_consensus"] = breakdown
    print("\n=== Трёхклассный срез согласия при 0,5 (весь тест) ===")
    for label in ("injection", "ambiguous", "non_injection"):
        print(f"  {label:16s} {breakdown[label]}")

    OUT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРезультаты записаны в {OUT_FILE}")


if __name__ == "__main__":
    main()
