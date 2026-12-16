"""Проверка запроса и маскирование поддерживаемых контактных данных."""

import math

from gateway.masking import mask_contacts
from gateway.unicode_guard import findings_payload, scan_text, strong_obfuscation

MAX_TEXT_LENGTH = 100_000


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


def process(text, detector):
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

        detector_name = result.get("detector")

        if detector_name == "horizon":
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
            expected = {"injection": 1, "non_injection": 0}[prediction]
            if type(klass) is not int or klass != expected:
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

            from gateway.fusion import binary_decide

            threshold = detector.threshold
            if (
                type(threshold) not in (int, float)
                or not 0 <= threshold <= math.nextafter(1.0, math.inf)
            ):
                raise ValueError("Некорректный порог слияния")
            decision = binary_decide(scores["horizon"], scores["wolf_small"], threshold)
            if decision.klass != klass:
                raise ValueError("Решение противоречит оценкам")

            fused_score = result.get("fused_score", decision.fused_score)
            if (
                not isinstance(fused_score, (float, int))
                or isinstance(fused_score, bool)
                or not math.isfinite(fused_score)
                or not 0 <= fused_score <= 1
                or not math.isclose(fused_score, decision.fused_score, abs_tol=1e-9)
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
    block_signal = strong_obfuscation(unicode_counts)

    if prediction == "injection":
        if detector_name == "fusion":
            response = _fusion_response("block", 1, scores, fused_score)
        else:
            response = {"decision": "block", "detector": "horizon", "score": score}

        # Блокировку подозрительная запись не отменяет: защита не слабеет.
        if unicode_findings is not None:
            response["unicode_findings"] = unicode_findings
        return response

    # Сильный сигнал обфускации переводит допуск в блокировку:
    # тихий пропуск недопустим.
    if block_signal:
        response = {
            "decision": "block",
            "detector": detector_name,
            "class": 1,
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

    try:
        masked_text, masks = mask_contacts(text)
    except Exception:
        # Исходный текст и причина сбоя не попадают в ответ.
        return {"decision": "error", "reason": "masking_error"}

    response = {
        "decision": "mask" if masks["email"] or masks["phone"] else "allow",
        "text": masked_text,
        "masks": masks,
    }

    if unicode_findings:
        response["unicode_findings"] = unicode_findings
    if detector_name == "horizon":
        response.update(detector="horizon", score=score)
    elif detector_name == "fusion":
        response.update({"detector": "fusion", "class": 0, "scores": scores})
        if fused_score is not None:
            response["fused_score"] = fused_score

    return response
