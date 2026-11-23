"""Расчёт бинарных метрик для детектора промпт-инъекций."""

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


POSITIVE_LABEL = "injection"
NEGATIVE_LABEL = "non_injection"


def binary_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, int | float | None]:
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
