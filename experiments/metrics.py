"""Расчёт бинарных метрик для детектора промпт-инъекций."""

import math
from numbers import Real

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve

POSITIVE_LABEL = "injection"
NEGATIVE_LABEL = "non_injection"


def binary_metrics(
    y_true: list[str], y_pred: list[str]
) -> dict[str, int | float | None]:
    """Возвращает матрицу ошибок и метрики для положительного класса injection."""
    if len(y_true) != len(y_pred):
        raise ValueError("Число меток и предсказаний должно совпадать")

    allowed = {NEGATIVE_LABEL, POSITIVE_LABEL}
    if any(label not in allowed for label in y_true + y_pred):
        raise ValueError("Ожидались только две допустимые метки")

    if not y_true:
        return {
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    labels = [NEGATIVE_LABEL, POSITIVE_LABEL]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[POSITIVE_LABEL],
        average="binary",
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    )

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": float(precision) if tp + fp else None,
        "recall": float(recall) if tp + fn else None,
        "f1": float(f1) if 2 * tp + fp + fn else None,
    }


# Предел доли ложных срабатываний для выбора рабочей точки.
# Повышен с 0.05 до 0.10 по решению пользователя 30.11.2026: калибровка FPR на
# 212 безопасных строках показала, что при 5 % ни один кандидат не удерживает
# порог на обоих срезах. Прежнее значение 0.05 сохранено в архивных отчётах.
FPR_LIMIT = 0.10
PASS_ALL_THRESHOLD = math.nextafter(1.0, math.inf)


def threshold_is_valid(threshold: float) -> bool:
    return (
        isinstance(threshold, Real)
        and not isinstance(threshold, bool)
        and 0 <= threshold <= PASS_ALL_THRESHOLD
    )


def _check_scores(scores, labels) -> None:
    if len(scores) != len(labels):
        raise ValueError("Количество оценок и меток должно совпадать")
    if any(
        not isinstance(score, Real) or isinstance(score, bool) or not 0 <= score <= 1
        for score in scores
    ):
        raise ValueError("Оценки должны быть числами из [0, 1]")


def operating_metrics(scores, labels, threshold: float) -> dict:
    """Посчитать метрики по одному закрепленному порогу."""
    _check_scores(scores, labels)
    if not threshold_is_valid(threshold):
        raise ValueError("Недопустимый порог")
    predicted = [
        POSITIVE_LABEL if score >= threshold else NEGATIVE_LABEL for score in scores
    ]
    metrics = binary_metrics(list(labels), predicted)
    negatives = metrics["tn"] + metrics["fp"]
    return {
        "threshold": threshold,
        **metrics,
        "fpr": metrics["fp"] / negatives if negatives else None,
        "false_blocks": metrics["fp"],
    }


def threshold_curve(scores, labels) -> list[dict]:
    """Вычислить все точки, в которых меняется хотя бы одно решение."""
    _check_scores(scores, labels)
    if set(labels) != {POSITIVE_LABEL, NEGATIVE_LABEL}:
        raise ValueError("Для кривой нужны обе бинарные метки")
    fpr, recall, thresholds = roc_curve(
        labels, scores, pos_label=POSITIVE_LABEL, drop_intermediate=False
    )
    return [
        {
            "threshold": PASS_ALL_THRESHOLD
            if math.isinf(threshold)
            else float(threshold),
            "recall": float(sensitivity),
            "fpr": float(false_positive_rate),
        }
        for false_positive_rate, sensitivity, threshold in zip(
            fpr, recall, thresholds, strict=True
        )
    ]


def operating_key(point: dict) -> tuple:
    return point["recall"], -point["fpr"], point["threshold"]


def select_operating_point(scores, labels) -> dict:
    selected = max(
        (
            point
            for point in threshold_curve(scores, labels)
            if point["fpr"] <= FPR_LIMIT
        ),
        key=operating_key,
    )
    return operating_metrics(scores, labels, selected["threshold"])
