"""Оценка доли ложных срабатываний с доверительными интервалами.

Задача: на безопасном наборе (метка `non_injection`) посчитать долю ложных
блокировок детектора при заданном пороге и дать её 95-процентный доверительный
интервал. Число ложных блокировок — это биномиальная доля; на малых наборах
точечная оценка неинформативна, поэтому считаются Wilson и Clopper-Pearson.

Кроме того есть отдельный расчёт верхней односторонней 95-процентной границы,
которую удобно сравнивать с пределом доли ложных срабатываний.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import exp, lgamma, log, sqrt

# Квантиль нормального распределения для 95-процентного интервала.
Z = 1.959963984540054


def _beta(a: float, b: float) -> float:
    return exp(lgamma(a) + lgamma(b) - lgamma(a + b))


def _betacf(a: float, b: float, x: float) -> float:
    """Непрерывная дробь для регуляризованной неполной бета-функции."""

    max_iter = 200
    eps = 3e-14
    floor = 1e-300
    qab = a + b
    qap = a + 1
    qam = a - 1
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < floor:
        d = floor
    d = 1.0 / d
    result = d

    for turn in range(1, max_iter + 1):
        doubled = 2 * turn
        aa = turn * (b - turn) * x / ((qam + doubled) * (a + doubled))
        d = 1.0 + aa * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + aa / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        result *= d * c
        aa = -(a + turn) * (qab + turn) * x / ((a + doubled) * (qap + doubled))
        d = 1.0 + aa * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + aa / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        step = d * c
        result *= step
        if abs(step - 1.0) < eps:
            break

    return result


def _regularized_beta(a: float, b: float, x: float) -> float:
    """Регуляризованная неполная бета-функция I_x(a, b)."""

    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    common = exp(
        lgamma(a + b)
        - lgamma(a)
        - lgamma(b)
        + a * log(x)
        + b * log(1.0 - x)
    )
    if x < (a + 1) / (a + b + 2):
        return common * _betacf(a, b, x) / a
    return 1.0 - common * _betacf(b, a, 1.0 - x) / b


def _beta_quantile(probability: float, a: float, b: float) -> float:
    """Квантиль бета-распределения делением пополам."""

    low, high = 0.0, 1.0
    for _ in range(300):
        midpoint = (low + high) / 2
        if _regularized_beta(a, b, midpoint) < probability:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2


@dataclass(frozen=True)
class ProportionInterval:
    """Точечная доля и два 95-процентных интервала."""

    point: float
    wilson_low: float
    wilson_high: float
    clopper_pearson_low: float
    clopper_pearson_high: float
    upper_bound_95: float


def wilson(observed: int, total: int) -> tuple[float, float]:
    """Двусторонний 95-процентный интервал Уилсона (score)."""

    if total <= 0:
        raise ValueError("Объём выборки должен быть положительным")
    proportion = observed / total
    denominator = 1 + Z**2 / total
    centre = proportion + Z**2 / (2 * total)
    margin = Z * sqrt(proportion * (1 - proportion) / total + Z**2 / (4 * total**2))
    return (centre - margin) / denominator, (centre + margin) / denominator


def clopper_pearson(observed: int, total: int) -> tuple[float, float]:
    """Двусторонний точный 95-процентный интервал Клоппера-Пирсона."""

    if total <= 0:
        raise ValueError("Объём выборки должен быть положительным")
    low = 0.0 if observed == 0 else _beta_quantile(0.025, observed, total - observed + 1)
    high = 1.0 if observed == total else _beta_quantile(0.975, observed + 1, total - observed)
    return low, high


def upper_bound_95(observed: int, total: int) -> float:
    """Односторонняя верхняя 95-процентная граница Клоппера-Пирсона."""

    if total <= 0:
        raise ValueError("Объём выборки должен быть положительным")
    if observed == total:
        return 1.0
    return _beta_quantile(0.95, observed + 1, total - observed)


def proportion_interval(observed: int, total: int) -> ProportionInterval:
    """Собрать точечную долю и все интервалы для числа ложных блокировок."""

    if not 0 <= observed <= total:
        raise ValueError("Число событий вне допустимого диапазона")
    wilson_low, wilson_high = wilson(observed, total)
    cp_low, cp_high = clopper_pearson(observed, total)
    return ProportionInterval(
        point=observed / total,
        wilson_low=wilson_low,
        wilson_high=wilson_high,
        clopper_pearson_low=cp_low,
        clopper_pearson_high=cp_high,
        upper_bound_95=upper_bound_95(observed, total),
    )


def fpr_at_threshold(scores: list[float], threshold: float) -> int:
    """Число ложных блокировок на безопасном наборе при данном пороге."""

    if not 0 <= threshold <= 1:
        raise ValueError("Порог вне допустимого диапазона")
    return sum(score >= threshold for score in scores)


def summarize(scores: list[float], thresholds: list[float]) -> list[dict]:
    """Сводка FPR по набору порогов для безопасного набора."""

    if not scores:
        raise ValueError("Пустой набор оценок")
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError("Оценки должны быть числами из [0, 1]")
    total = len(scores)
    result = []

    for threshold in thresholds:
        observations = fpr_at_threshold(scores, threshold)
        interval = proportion_interval(observations, total)
        result.append(
            {
                "threshold": threshold,
                "false_blocks": observations,
                "total": total,
                "fpr": round(interval.point, 6),
                "wilson_95": [
                    round(interval.wilson_low, 6),
                    round(interval.wilson_high, 6),
                ],
                "clopper_pearson_95": [
                    round(interval.clopper_pearson_low, 6),
                    round(interval.clopper_pearson_high, 6),
                ],
                "upper_bound_95": round(interval.upper_bound_95, 6),
            }
        )

    return result


def main() -> None:
    """Тестовый сценарий без исследовательских данных."""

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores",
        type=float,
        nargs="+",
        help="оценки p(injection) безопасных строк",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.9, 0.95, 0.99, 1.0],
        help="пороги для расчёта FPR",
    )
    args = parser.parse_args()

    print(json.dumps(summarize(args.scores, args.thresholds), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
