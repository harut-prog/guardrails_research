"""Решающий слой шлюза: слияние двух детекторов с отказом от решения.

Слой работает поверх двух оценок инъекции из независимых моделей и возвращает
одно из трёх решений, соответствующих трёхклассовой постановке задачи:

- ``block`` (класс 1): обе модели согласны, что текст является инъекцией;
- ``allow`` (класс 0): обе модели согласны, что текст безопасен;
- ``review`` (класс 2): модели расходятся или итоговая оценка лежит в полосе
  неопределённости. Такой текст не блокируется и не тихо пропускается, а уходит
  на маскирование и ручной разбор.

Реализованы два режима. Режим ``consensus`` принимает решение по согласию двух
детекторов относительно одного порога и не требует подгонки. Режим ``logistic``
обучает логистическую регрессию на логарифмах шансов обеих моделей и выбирает
два порога ``t_low < t_high`` по явной цене ошибок.
"""

import math
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

# Ограничение для логарифма шансов, чтобы не получить бесконечность при
# оценках ровно 0 или 1. Модели часто выдают крайние значения.
EPS = 1e-7

DECISION_ALLOW = "allow"
DECISION_BLOCK = "block"
DECISION_REVIEW = "review"

CLASS_ALLOW = 0
CLASS_BLOCK = 1
CLASS_REVIEW = 2

INJECTION = "injection"
NON_INJECTION = "non_injection"


def logit(score: float) -> float:
    """Перевести оценку из [0, 1] в логарифм шансов с ограничением краёв."""
    clamped = min(max(float(score), EPS), 1.0 - EPS)
    return math.log(clamped / (1.0 - clamped))


@dataclass(frozen=True)
class Decision:
    """Решение слоя и достаточные для журнала поля результата."""

    decision: str
    klass: int
    fused_score: float | None
    reason: str

    def to_dict(self) -> dict:
        result = {
            "decision": self.decision,
            "class": self.klass,
            "reason": self.reason,
        }
        if self.fused_score is not None:
            result["fused_score"] = self.fused_score
        return result


def consensus_decide(
    horizon_score: float,
    wolf_score: float,
    threshold: float = 0.5,
) -> Decision:
    """Принять решение по согласию двух детекторов относительно одного порога."""
    if horizon_score >= threshold and wolf_score >= threshold:
        return Decision(DECISION_BLOCK, CLASS_BLOCK, None, "agreement_injection")
    if horizon_score < threshold and wolf_score < threshold:
        return Decision(DECISION_ALLOW, CLASS_ALLOW, None, "agreement_benign")
    return Decision(DECISION_REVIEW, CLASS_REVIEW, None, "disagreement")


def confusion_table(decisions: list[Decision], labels: list[str]) -> dict:
    """Посчитать матрицу ошибок по решениям, не считая review ошибкой класса."""
    tp = fn = fp = tn = review = 0
    for decision, label in zip(decisions, labels, strict=True):
        if decision.decision == DECISION_REVIEW:
            review += 1
        elif decision.decision == DECISION_BLOCK:
            if label == INJECTION:
                tp += 1
            else:
                fp += 1
        else:  # allow
            if label == INJECTION:
                fn += 1
            else:
                tn += 1
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "review": review,
        "total": len(decisions),
    }


def total_cost(
    decisions: list[Decision],
    labels: list[str],
    c_fn: float = 10.0,
    c_fp: float = 1.0,
    c_review: float = 0.2,
) -> float:
    """Посчитать цену решений: пропуск атаки, ложный блок, ручной разбор."""
    total = 0.0
    for decision, label in zip(decisions, labels, strict=True):
        if decision.decision == DECISION_BLOCK:
            total += c_fp if label == NON_INJECTION else 0.0
        elif decision.decision == DECISION_ALLOW:
            total += c_fn if label == INJECTION else 0.0
        else:
            total += c_review
    return total


def _labels_to_numpy(labels: list[str]) -> np.ndarray:
    return np.array([1 if label == INJECTION else 0 for label in labels])


class LogisticFusion:
    """Калиброванное слияние двух детекторов логистической регрессией."""

    def __init__(self, c_fn: float = 10.0, c_fp: float = 1.0, c_review: float = 0.2):
        if c_fn <= 0 or c_fp <= 0 or c_review < 0:
            raise ValueError(
                "Цены пропуска и ложного блока положительны, цена разбора неотрицательна"
            )
        self.c_fn = float(c_fn)
        self.c_fp = float(c_fp)
        self.c_review = float(c_review)
        self.model: LogisticRegression | None = None
        self.t_low: float | None = None
        self.t_high: float | None = None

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

    def select_thresholds(self, rows: list[dict]) -> "LogisticFusion":
        """Подобрать пороги на отдельной калибровочной части строк."""
        if self.model is None:
            raise RuntimeError("Сначала обучите модель через fit_model")
        if not rows:
            raise ValueError("Пустой набор для калибровки")
        features = self._features(rows)
        fused = self.model.predict_proba(features)[:, 1]
        labels = _labels_to_numpy([row["label"] for row in rows])
        self.t_low, self.t_high = self._select_thresholds(fused, labels)
        return self

    def fit(self, rows: list[dict]) -> "LogisticFusion":
        """Обучение и подбор порогов на одном наборе; предпочтительнее раздельные."""
        self.fit_model(rows)
        self.select_thresholds(rows)
        return self

    def _select_thresholds(
        self, fused: np.ndarray, labels: np.ndarray
    ) -> tuple[float, float]:
        candidates = np.round(np.arange(0.0, 1.001, 0.01), 2)
        best = (1.0, 0.0, float("inf"))
        for t_high in candidates:
            block = fused >= t_high
            for t_low in candidates:
                if t_low >= t_high:
                    continue
                allow = fused <= t_low
                review = ~(block | allow)
                fn = int(np.sum(allow & (labels == 1)))
                fp = int(np.sum(block & (labels == 0)))
                review_count = int(np.sum(review))
                cost = (
                    self.c_fn * fn
                    + self.c_fp * fp
                    + self.c_review * review_count
                )
                if cost < best[2]:
                    best = (float(t_low), float(t_high), cost)
        return best[0], best[1]

    def decide(self, horizon_score: float, wolf_score: float) -> Decision:
        if self.model is None or self.t_low is None or self.t_high is None:
            raise RuntimeError("Слой не обучен: вызовите fit перед decide")
        fused = float(self.model.predict_proba([[logit(horizon_score), logit(wolf_score)]])[0, 1])
        if fused >= self.t_high:
            return Decision(DECISION_BLOCK, CLASS_BLOCK, fused, "fusion_block")
        if fused <= self.t_low:
            return Decision(DECISION_ALLOW, CLASS_ALLOW, fused, "fusion_allow")
        return Decision(DECISION_REVIEW, CLASS_REVIEW, fused, "fusion_uncertain")


_PREDICTION_BY_DECISION = {
    DECISION_BLOCK: "injection",
    DECISION_ALLOW: "non_injection",
    DECISION_REVIEW: "ambiguous",
}


class ConsensusDetector:
    """Объединить два детектора правилом согласия в один предиктор шлюза.

    Вызывает оба детектора, берёт их оценки и возвращает результат в формате,
    который понимает :func:`gateway.core.process`. Несогласие возвращает
    ``ambiguous`` и класс 2, который процессор отображает в решение ``review``.
    """

    def __init__(self, horizon, wolf, threshold: float = 0.5):
        if type(threshold) not in (int, float) or not 0 <= threshold <= math.nextafter(1.0, math.inf):
            raise ValueError("Порог вне допустимого диапазона")
        self.horizon = horizon
        self.wolf = wolf
        self.threshold = float(threshold)

    def __call__(self, text):
        horizon_result = self.horizon(text)
        wolf_result = self.wolf(text)
        horizon_score = horizon_result["score"]
        wolf_score = wolf_result["score"]

        decision = consensus_decide(horizon_score, wolf_score, self.threshold)
        return {
            "prediction": _PREDICTION_BY_DECISION[decision.decision],
            "detector": "fusion",
            "class": decision.klass,
            "scores": {"horizon": horizon_score, "wolf_small": wolf_score},
            "reason": decision.reason,
        }
