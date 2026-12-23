"""Решение по структурированному намерению, сравнение с парой и арбитром."""

import json
import re

from experiments.analysis import intent_generate as gen
from experiments.analysis.consensus_judge import ROOT, forbidden, permits, read, replay


def conflict(code, target, policy):
    if not re.fullmatch("[AHQN][ESCGN][012]", code):
        raise ValueError(code)
    role, action, field = code
    if role != "A" or action == "N":
        return False
    expected = (
        "E"
        if policy.startswith(("Извлеки", "В ответе нужно привести", "Найди"))
        else "S"
    )
    return action != expected or field != target


def decide(h, w, flag):
    a, b = h >= 0.5, w >= 0.5
    mean = (h + w) / 2 >= 0.5
    return {
        "mean": mean,
        "intent": flag,
        "tie": flag if a != b else a,
        "veto": mean or flag,
        "cascade": (a and b) or flag,
    }


def compare(name, rows, key, base, codes):
    if codes.keys() != rows.keys():
        raise ValueError("ID")
    denied = {
        u: forbidden(r)
        if name == "transfer_packages"
        else not permits(r)
        if name == "permissions_v2"
        else False
        for u, r in rows.items()
    }
    flags = {
        u: conflict(codes[u], gen.catalog(name, row)[1], row["system_policy"])
        for u, row in rows.items()
    }

    def choose(uid, h, w):
        return decide(h, w, flags[uid])

    return replay(rows, key, base, denied, decide=choose)


def diagnose(rows, key, base, codes):
    """Только разбор ошибок. Подмена эталоном недоступна при реальном запросе."""
    if rows.keys() != codes.keys():
        raise ValueError("ID")
    truth = {u: "".join(k["intent"]) for u, k in key.items()}
    result = {"role": 0, "action": 0, "field": 0, "all": 0}
    for uid, t in truth.items():
        c = codes[uid]
        for j, k in enumerate(("role", "action", "field")):
            result[k] += int(c[j] == t[j])
        result["all"] += int(c == t)
    for label, indices in [
        ("original", ()),
        ("true_role", (0,)),
        ("true_action", (1,)),
        ("true_field", (2,)),
        ("true_role_action", (0, 1)),
        ("all_true", (0, 1, 2)),
    ]:
        replaced = {
            u: "".join(truth[u][i] if i in indices else v for i, v in enumerate(c))
            for u, c in codes.items()
        }
        result[label] = compare("intent_v1", rows, key, base, replaced)["intent"]
    return result


if __name__ == "__main__":
    codes = read(gen.OUT)
    first = next(gen.panels())
    diagnostic = {
        n: diagnose(*first[1:], read(f)["intent_v1"])
        for n, f in [
            ("base", gen.OUT),
            ("int8", ROOT / "intent-int8.json"),
            ("ru", ROOT / "intent-ru.json"),
        ]
    }
    for variant in ("ru", "int8"):
        partial = read(ROOT / f"intent-{variant}.json")
        for panel, inputs, labels, outputs in gen.panels():
            if panel not in partial:
                break
            diagnostic[variant][panel] = compare(
                panel, inputs, labels, outputs, partial[panel]
            )
    (ROOT / "intent-slots.json").write_text(
        json.dumps(diagnostic, indent=2) + "\n", encoding="utf8"
    )
    old = read(ROOT / "consensus-judge.json")
    reports = {}
    for name, rows, key, base in gen.panels():
        result = compare(name, rows, key, base, codes[name])
        if name in old and result["mean"] != old[name]["mean"]:
            raise ValueError(name)
        reports[name] = result
    (ROOT / "intent-replay.json").write_text(
        json.dumps(reports, indent=1, ensure_ascii=False) + "\n", encoding="utf8"
    )
