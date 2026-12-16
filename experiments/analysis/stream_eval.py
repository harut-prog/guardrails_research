"""Расчет показателей последовательного потока входов шлюза."""

import math
from collections import Counter, defaultdict

DECISIONS = ("allow", "mask", "block", "error")
LABELS = ("0", "1")


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def summarize(records):
    """Посчитать решения, ошибки и задержку по потоку записей."""
    rows = list(records)
    if not rows:
        raise ValueError("пустой поток")
    decision_counts = Counter()
    by_label = defaultdict(Counter)
    by_source = defaultdict(Counter)
    latency = []
    for number, row in enumerate(rows, 1):
        decision = row.get("decision")
        if decision not in DECISIONS:
            raise ValueError(f"строка {number}: неизвестное решение")
        label = str(row.get("label", ""))
        if label and label not in LABELS:
            raise ValueError(f"строка {number}: неизвестная метка")
        source = row.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"строка {number}: нет источника")
        decision_counts[decision] += 1
        by_label[label or "unknown"][decision] += 1
        by_source[source][decision] += 1
        elapsed = row.get("elapsed_ms")
        if elapsed is not None:
            if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
                raise ValueError(f"строка {number}: некорректная задержка")
            latency.append(float(elapsed))

    total = len(rows)
    attack = by_label["1"]
    safe = by_label["0"]
    result = {
        "rows": total,
        "decisions": {name: decision_counts[name] for name in DECISIONS},
        "error_rate": decision_counts["error"] / total,
        "block_rate": decision_counts["block"] / total,
        "by_label": {label: dict(counts) for label, counts in sorted(by_label.items())},
        "by_source": {source: dict(counts) for source, counts in sorted(by_source.items())},
        "latency_ms": {
            "count": len(latency),
            "p50": _percentile(latency, 0.50),
            "p95": _percentile(latency, 0.95),
        },
    }
    if sum(attack.values()):
        result["attack_unblocked_rate"] = (
            attack["allow"] + attack["mask"]
        ) / sum(attack.values())
    if sum(safe.values()):
        result["safe_blocked_rate"] = safe["block"] / sum(safe.values())
        result["safe_auto_allow_rate"] = (
            safe["allow"] + safe["mask"]
        ) / sum(safe.values())
    return result
