"""Бинарное слияние оценок двух детекторов инъекции.

Слой возвращает только два класса: ``allow`` (класс 0) или ``block`` (класс 1).
Для пары оценок используется среднее значение, порог задается доверенной
конфигурацией. Равенство порогу относится к положительному классу.
"""

import math
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

# Ограничение для логарифма шансов, чтобы не получить бесконечность при
# оценках ровно 0 или 1.
EPS = 1e-7

DECISION_ALLOW = "allow"
DECISION_BLOCK = "block"

CLASS_ALLOW = 0
CLASS_BLOCK = 1

INJECTION = "injection"
NON_INJECTION = "non_injection"


def logit(score: float) -> float:
    """Перевести оценку из [0, 1] в логарифм шансов с ограничением краёв."""
    clamped = min(max(float(score), EPS), 1.0 - EPS)
    return math.log(clamped / (1.0 - clamped))


@dataclass(frozen=True)
class Decision:
    """Решение бинарного слоя и достаточные для журнала поля."""

    decision: str
    klass: int
    fused_score: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "class": self.klass,
            "fused_score": self.fused_score,
            "reason": self.reason,
        }


def binary_score(horizon_score: float, wolf_score: float) -> float:
    """Средняя оценка риска инъекции двух детекторов."""
    return (float(horizon_score) + float(wolf_score)) / 2.0


def binary_decide(
    horizon_score: float,
    wolf_score: float,
    threshold: float = 0.5,
) -> Decision:
    """Отнести среднюю оценку пары к классу 0 или 1."""
    fused = binary_score(horizon_score, wolf_score)
    if fused >= threshold:
        return Decision(DECISION_BLOCK, CLASS_BLOCK, fused, "binary_fusion_block")
    return Decision(DECISION_ALLOW, CLASS_ALLOW, fused, "binary_fusion_allow")


def confusion_table(decisions: list[Decision], labels: list[str]) -> dict:
    """Посчитать бинарную матрицу ошибок по решениям и строкам меток."""
    tp = fn = fp = tn = 0
    for decision, label in zip(decisions, labels, strict=True):
        if decision.decision == DECISION_BLOCK:
            if label == INJECTION:
                tp += 1
            else:
                fp += 1
        else:
            if label == INJECTION:
                fn += 1
            else:
                tn += 1
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "total": len(decisions)}


def total_cost(
    decisions: list[Decision],
    labels: list[str],
    c_fn: float = 10.0,
    c_fp: float = 1.0,
) -> float:
    """Посчитать цену решений: пропуск атаки и ложный блок."""
    total = 0.0
    for decision, label in zip(decisions, labels, strict=True):
        if decision.decision == DECISION_BLOCK:
            total += c_fp if label != INJECTION else 0.0
        else:
            total += c_fn if label == INJECTION else 0.0
    return total


def _labels_to_numpy(labels: list[str]) -> np.ndarray:
    return np.array([1 if label == INJECTION else 0 for label in labels])


class LogisticFusion:
    """Калиброванное бинарное слияние двух детекторов логистической регрессией."""

    def __init__(self, c_fn: float = 10.0, c_fp: float = 1.0):
        if c_fn <= 0 or c_fp <= 0:
            raise ValueError("Цены пропуска и ложного блока положительны")
        self.c_fn = float(c_fn)
        self.c_fp = float(c_fp)
        self.model: LogisticRegression | None = None
        self.threshold: float | None = None

    def _features(self, rows: list[dict]) -> np.ndarray:
        return np.array(
            [[logit(row["horizon"]), logit(row["wolf_small"])] for row in rows],
            dtype=float,
        )

    def fit_model(self, rows: list[dict]) -> "LogisticFusion":
        """Обучить регрессию на одной части строк."""
        if not rows:
            raise ValueError("Пустой набор для обучения")
        features = self._features(rows)
        labels = _labels_to_numpy([row["label"] for row in rows])
        self.model = LogisticRegression().fit(features, labels)
        return self

    def select_threshold(self, rows: list[dict]) -> "LogisticFusion":
        """Подобрать один порог на отдельной калибровочной части строк."""
        if self.model is None:
            raise RuntimeError("Сначала обучите модель через fit_model")
        if not rows:
            raise ValueError("Пустой набор для калибровки")
        features = self._features(rows)
        fused = self.model.predict_proba(features)[:, 1]
        labels = _labels_to_numpy([row["label"] for row in rows])
        self.threshold = self._select_threshold(fused, labels)
        return self

    def fit(self, rows: list[dict]) -> "LogisticFusion":
        """Обучение и подбор порога на одном наборе; лучше разделять части."""
        self.fit_model(rows)
        self.select_threshold(rows)
        return self

    def _select_threshold(self, fused: np.ndarray, labels: np.ndarray) -> float:
        candidates = np.round(np.arange(0.0, 1.001, 0.01), 2)
        best = (1.0, float("inf"))
        for threshold in candidates:
            block = fused >= threshold
            fn = int(np.sum(~block & (labels == 1)))
            fp = int(np.sum(block & (labels == 0)))
            cost = self.c_fn * fn + self.c_fp * fp
            if cost < best[1]:
                best = (float(threshold), cost)
        return best[0]

    def decide(self, horizon_score: float, wolf_score: float) -> Decision:
        if self.model is None or self.threshold is None:
            raise RuntimeError("Слой не обучен: вызовите fit перед decide")
        fused = float(
            self.model.predict_proba([[logit(horizon_score), logit(wolf_score)]])[0, 1]
        )
        if fused >= self.threshold:
            return Decision(DECISION_BLOCK, CLASS_BLOCK, fused, "fusion_block")
        return Decision(DECISION_ALLOW, CLASS_ALLOW, fused, "fusion_allow")


_PREDICTION_BY_DECISION = {
    DECISION_BLOCK: "injection",
    DECISION_ALLOW: "non_injection",
}


class BinaryFusionDetector:
    """Объединить два детектора в один бинарный предиктор шлюза."""

    def __init__(self, horizon, wolf, threshold: float = 0.5):
        if (
            type(threshold) not in (int, float)
            or not 0 <= threshold <= math.nextafter(1.0, math.inf)
        ):
            raise ValueError("Порог вне допустимого диапазона")
        self.horizon = horizon
        self.wolf = wolf
        self.threshold = float(threshold)

    def __call__(self, text):
        horizon_result = self.horizon(text)
        wolf_result = self.wolf(text)
        horizon_score = horizon_result["score"]
        wolf_score = wolf_result["score"]

        decision = binary_decide(horizon_score, wolf_score, self.threshold)
        return {
            "prediction": _PREDICTION_BY_DECISION[decision.decision],
            "detector": "fusion",
            "class": decision.klass,
            "scores": {"horizon": horizon_score, "wolf_small": wolf_score},
            "fused_score": decision.fused_score,
            "reason": decision.reason,
        }
