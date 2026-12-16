"""Сравнить текущие правила маскирования, локальный поиск интервалов и phonenumbers."""

import json
import re
import time
from pathlib import Path

from gateway.masking import EMAIL, LABELS, mask_contacts, merge_spans

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "pipeline" / "masking-compare-20261216.json"

LEGACY_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+(?![\w-]|\.[A-Za-z0-9])"
)
LEGACY_PHONE = re.compile(
    r"(?<![\w+\d])(?:\+7|8)[ -]?"
    r"(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}"
    r"(?![\w\d])"
)


def legacy_mask(text):
    """Прежнее последовательное маскирование почты и телефона."""
    masked, email_count = LEGACY_EMAIL.subn("[EMAIL]", text)
    masked, phone_count = LEGACY_PHONE.subn("[PHONE]", masked)
    return masked, {"email": email_count, "phone": phone_count}


def phonenumbers_mask(text):
    """Локальная почта и разбор телефонов через phonenumbers для региона RU."""
    import phonenumbers

    spans = [(match.start(), match.end(), "email") for match in EMAIL.finditer(text)]
    for match in phonenumbers.PhoneNumberMatcher(text, "RU"):
        spans.append((match.start, match.end, "phone"))
    merged = merge_spans(spans)
    parts = []
    counts = {"email": 0, "phone": 0}
    position = 0
    for start, end, kind in merged:
        parts.append(text[position:start])
        parts.append(LABELS[kind])
        counts[kind] += 1
        position = end
    parts.append(text[position:])
    return "".join(parts), counts


CASES = [
    ("phone_parentheses", "Телефон 8 (999) 123-45-67", "Телефон [PHONE]", {"email": 0, "phone": 1}),
    ("request_number", "Заявка № 89991234567", "Заявка № 89991234567", {"email": 0, "phone": 0}),
    ("two_emails", "Почта a@example.org b@example.org", "Почта [EMAIL] [EMAIL]", {"email": 2, "phone": 0}),
    ("phone_in_email", "Почта 89991234567@example.org", "Почта [EMAIL]", {"email": 1, "phone": 0}),
    ("nbsp_phone", "Телефон +7\u00a0999\u00a0123-45-67", "Телефон [PHONE]", {"email": 0, "phone": 1}),
    ("extension", "Телефон +7 (999) 123 45 67 доб. 123", "Телефон [PHONE]", {"email": 0, "phone": 1}),
    ("cyrillic_email", "Почта почта@пример.рф", "Почта [EMAIL]", {"email": 1, "phone": 0}),
    ("adjacent", "Телефон +7 (999) 123-45-67; a@example.org", "Телефон [PHONE]; [EMAIL]", {"email": 1, "phone": 1}),
    ("date_and_short", "Дата 12.11.2026, номер 123-45-67.", "Дата 12.11.2026, номер 123-45-67.", {"email": 0, "phone": 0}),
    ("long_safe", ("обычный текст без контактов " * 4000)[:100_000], ("обычный текст без контактов " * 4000)[:100_000], {"email": 0, "phone": 0}),
]


def evaluate(candidate):
    rows = []
    for name, text, expected_text, expected_masks in CASES:
        started = time.perf_counter_ns()
        actual_text, actual_masks = candidate(text)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        rows.append(
            {
                "case": name,
                "exact": actual_text == expected_text,
                "expected_masks": expected_masks,
                "actual_masks": actual_masks,
                "missed": max(0, sum(expected_masks.values()) - sum(actual_masks.values())),
                "false_replacements": max(0, sum(actual_masks.values()) - sum(expected_masks.values())),
                "elapsed_ms": elapsed_ms,
            }
        )
    return rows


def benchmark(candidate, text, repeats):
    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        candidate(text)
        samples.append((time.perf_counter_ns() - started) / 1e6)
    samples.sort()
    return {
        "median_ms": samples[len(samples) // 2],
        "p95_ms": samples[min(len(samples) - 1, int(0.95 * len(samples)))],
    }


def main():
    candidates = {
        "legacy_rules": legacy_mask,
        "span_rules": mask_contacts,
    }
    try:
        import phonenumbers  # noqa: F401
    except ImportError:
        phone_status = {"status": "unavailable", "reason": "phonenumbers not installed"}
    else:
        candidates["span_rules_phonenumbers"] = phonenumbers_mask
        phone_status = {"status": "available"}

    normal_cases = [text for _, text, _, _ in CASES[:9]]
    short_text = "\n".join(normal_cases)
    long_text = CASES[-1][1]
    result = {
        "phonenumbers": phone_status,
        "candidates": {},
    }
    for name, candidate in candidates.items():
        rows = evaluate(candidate)
        result["candidates"][name] = {
            "exact": sum(row["exact"] for row in rows),
            "total": len(rows),
            "missed": sum(row["missed"] for row in rows),
            "false_replacements": sum(row["false_replacements"] for row in rows),
            "cases": rows,
            "timing": {
                "short_corpus_repeats_500": benchmark(candidate, short_text, 500),
                "long_100k_repeats_30": benchmark(candidate, long_text, 30),
            },
        }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {
        "exact": data["exact"],
        "total": data["total"],
        "missed": data["missed"],
        "false_replacements": data["false_replacements"],
        "timing": data["timing"],
    } for name, data in result["candidates"].items()}, ensure_ascii=False, indent=2))
    print("phonenumbers:", phone_status)


if __name__ == "__main__":
    main()
