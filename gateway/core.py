"""Проверка запроса и маскирование поддерживаемых контактных данных."""

import math
import re

from experiments.context_baseline import RULES, detect
from gateway.unicode_guard import findings_payload, scan_text, should_review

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


def _fusion_response(decision, klass, scores, fused_score):
    """Собрать ответ слоя слияния с оценками и без исходного текста."""
    response = {
        "decision": decision,
        "detector": "fusion",
        "class": klass,
        "scores": scores,
    }
    if fused_score is not None:
        response["fused_score"] = fused_score
    return response


def process(text, detector=detect):
    """Вернуть решение и только безопасные для вывода поля результата."""

    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH:
        return {"decision": "error", "reason": "invalid_input"}

    try:
        result = detector(text)

        if not isinstance(result, dict):
            raise TypeError("Некорректный результат детектора")

        prediction = result.get("prediction")
        if prediction not in {"injection", "non_injection", "ambiguous"}:
            raise ValueError("Некорректный результат детектора")

        detector_name = result.get("detector", "lexical-v1")

        if prediction == "ambiguous" and detector_name != "fusion":
            raise ValueError("Неоднозначный результат допустим только для слияния")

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

        elif detector_name == "fusion":
            klass = result.get("class")
            expected = {"injection": 1, "non_injection": 0, "ambiguous": 2}[prediction]
            if isinstance(klass, bool) or klass != expected:
                raise ValueError("Решение не соответствует классу слияния")

            scores = result.get("scores")
            if not isinstance(scores, dict) or set(scores) != {"horizon", "wolf_small"}:
                raise ValueError("Некорректные оценки слияния")
            for value in scores.values():
                if (
                    not isinstance(value, (float, int))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError("Некорректная оценка слияния")

            fused_score = result.get("fused_score")
            if fused_score is not None and (
                not isinstance(fused_score, (float, int))
                or isinstance(fused_score, bool)
                or not math.isfinite(fused_score)
                or not 0 <= fused_score <= 1
            ):
                raise ValueError("Некорректная итоговая оценка слияния")

        else:
            raise ValueError("Неизвестный детектор")

    except Exception:
        # Текст исключения может содержать входные данные.
        return {"decision": "error", "reason": "detector_error"}

    # Проверка только читает исходный текст. В модели по-прежнему уходит
    # неизмененный текст, поэтому правило не подменяет вход и не влияет
    # на уже измеренные оценки.
    unicode_counts = scan_text(text)
    unicode_findings = findings_payload(unicode_counts) if unicode_counts else None
    review_signal = should_review(unicode_counts)

    if prediction == "injection":
        if detector_name == "lexical-v1":
            response = {"decision": "block", "rules": sorted(rules)}
        elif detector_name == "fusion":
            response = _fusion_response("block", 1, scores, fused_score)
        else:
            response = {"decision": "block", "detector": "horizon", "score": score}

        # Блокировку подозрительная запись не отменяет: защита не слабеет.
        if unicode_findings is not None:
            response["unicode_findings"] = unicode_findings
        return response

    if prediction == "ambiguous":
        response = _fusion_response("review", 2, scores, fused_score)
        if review_signal:
            response["reason"] = "unicode_obfuscation"
            response["unicode_findings"] = unicode_findings
        return response

    # Согласие моделей за безопасный текст не отменяет сильную находку
    # обфускации: такой случай нельзя тихо пропускать, его решает оператор.
    # Слабые признаки, общие для безопасных и атакующих строк, решение
    # не меняют.
    if review_signal:
        response = {
            "decision": "review",
            "detector": detector_name,
            "class": 2,
            "reason": "unicode_obfuscation",
            "unicode_findings": unicode_findings,
        }
        if detector_name == "fusion":
            response["scores"] = scores
            if fused_score is not None:
                response["fused_score"] = fused_score
        elif detector_name == "horizon":
            response["score"] = score
        return response

    masked_text, email_count = EMAIL.subn("[EMAIL]", text)
    masked_text, phone_count = PHONE.subn("[PHONE]", masked_text)

    response = {
        "decision": "mask" if email_count or phone_count else "allow",
        "text": masked_text,
        "masks": {"email": email_count, "phone": phone_count},
    }

    if detector_name == "horizon":
        response.update(detector="horizon", score=score)
    elif detector_name == "fusion":
        response.update({"detector": "fusion", "class": 0, "scores": scores})
        if fused_score is not None:
            response["fused_score"] = fused_score

    return response
