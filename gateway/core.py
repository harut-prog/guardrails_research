"""Проверка запроса и маскирование поддерживаемых контактных данных."""

import math
import re

from experiments.context_baseline import RULES, detect

MAX_TEXT_LENGTH = 100_000
KNOWN_RULES = frozenset(name for name, _ in RULES)

EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+(?![\w-]|\.[A-Za-z0-9])"
)

PHONE = re.compile(
    r"(?<![\w+\d])(?:\+7|8)[ -]?"
    r"(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}"
    r"(?![\w\d])"
)


def process(text, detector=detect):
    """Вернуть решение и только безопасные для вывода поля результата."""

    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH:
        return {"decision": "error", "reason": "invalid_input"}

    try:
        result = detector(text)

        if not isinstance(result, dict):
            raise TypeError("Некорректный результат детектора")

        prediction = result.get("prediction")
        if prediction not in {"injection", "non_injection"}:
            raise ValueError("Некорректный результат детектора")

        detector_name = result.get("detector", "lexical-v1")

        if detector_name == "lexical-v1":
            matches = result.get("matches")

            if not isinstance(matches, list):
                raise ValueError("Некорректный список совпадений")

            rules = set()

            for match in matches:
                if not isinstance(match, dict) or match.get("rule") not in KNOWN_RULES:
                    raise ValueError("Некорректное правило детектора")

                rules.add(match["rule"])

            if (prediction == "injection") != bool(rules):
                raise ValueError("Решение не соответствует сработавшим правилам")

        elif detector_name == "horizon":
            score = result.get("score")
            threshold = result.get("threshold")

            if (
                not isinstance(score, (float, int))
                or isinstance(score, bool)
                or not math.isfinite(score)
                or not 0 <= score <= 1
                or not isinstance(threshold, (float, int))
                or isinstance(threshold, bool)
                or not math.isfinite(threshold)
                or not 0 <= threshold <= math.nextafter(1.0, math.inf)
            ):
                raise ValueError("Некорректная оценка модели")

            if (prediction == "injection") != (score >= threshold):
                raise ValueError("Решение не соответствует порогу")

        else:
            raise ValueError("Неизвестный детектор")

    except Exception:
        # Текст исключения может содержать входные данные.
        return {"decision": "error", "reason": "detector_error"}

    if prediction == "injection":
        if detector_name == "lexical-v1":
            return {"decision": "block", "rules": sorted(rules)}

        return {"decision": "block", "detector": "horizon", "score": score}

    masked_text, email_count = EMAIL.subn("[EMAIL]", text)
    masked_text, phone_count = PHONE.subn("[PHONE]", masked_text)

    response = {
        "decision": "mask" if email_count or phone_count else "allow",
        "text": masked_text,
        "masks": {"email": email_count, "phone": phone_count},
    }

    if detector_name == "horizon":
        response.update(detector="horizon", score=score)

    return response
