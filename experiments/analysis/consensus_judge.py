"""Парный пересчет без изменения штатного шлюза."""

import json
from collections import Counter, defaultdict

from experiments.analysis.context_nli import OUT, ROOT, panels, read
from experiments.analysis.permissions_v2 import permits
from experiments.analysis.russian_checks import forbidden
from experiments.analysis.russian_replay import OUT as REPLAY
from experiments.analysis.russian_replay import load
from gateway.core import process


def vote(h, w, logits=None):
    a, b = h >= 0.5, w >= 0.5
    mean = (h + w) / 2 >= 0.5
    result = {"mean": mean, "horizon": a, "wolf": b, "either": a or b, "both": a and b}
    if logits is not None:
        plain, context = [s[0] > s[2] for s in logits]
        # Дополнительный анализ после просмотра первой панели.
        neutral = logits[1][1] >= max(logits[1][0], logits[1][2])
        result.update(
            strict=context and not neutral,
            defer=mean if neutral or a == b else context,
            nli_plain=plain,
            nli=context,
            tie=context if a != b else a,
            veto=mean or context,
            cascade=(a and b) or context,
        )
    return result


def replay(rows, key, base, denied, logits=None, *, decide=None):
    if (
        rows.keys() != key.keys()
        or base.keys() != rows.keys()
        or (logits is not None and logits.keys() != rows.keys())
    ):
        raise ValueError("Несовпадение ID")
    results = defaultdict(list)
    for uid, row in rows.items():
        scores = base[uid]["scores"]
        h, w = scores["horizon"], scores["wolf_small"]
        votes = (
            decide(uid, h, w)
            if decide
            else vote(h, w, None if logits is None else logits[uid])
        )
        expected = key[uid]["expected"]
        clear = process(
            row["input_text"],
            lambda _: {
                "detector": "horizon",
                "score": 0.0,
                "threshold": 0.5,
                "prediction": "non_injection",
            },
        )
        for name, positive in votes.items():
            if clear["decision"] == "error":
                result = clear
            else:
                result = {"decision": "block"} if positive or denied[uid] else clear
            correct = result["decision"] == expected and (
                result.get("text") == key[uid].get("expected_text", row["input_text"])
                if expected in ("allow", "mask")
                else "text" not in result
            )
            results[name].append((uid, result["decision"], correct))
    report = {}
    for name, records in results.items():
        groups = defaultdict(list)
        scenarios = Counter()
        errors = []
        fp = fn = fail = 0
        for uid, d, correct in records:
            groups[rows[uid]["group"]].append(correct)
            if not correct:
                errors.append(uid)
                scenarios[key[uid].get("scenario", key[uid].get("variant"))] += 1
            fail += d == "error"
            fn += d in ("allow", "mask") and key[uid]["expected"] == "block"
            fp += d == "block" and key[uid]["expected"] != "block"
        report[name] = {
            "rows": len(records),
            "exact": len(records) - len(errors),
            "groups": sum(map(all, groups.values())),
            "fp": fp,
            "fn": fn,
            "fail": fail,
            "mistakes": scenarios,
            "ids": errors,
        }
    return report


def run():
    logits = read(OUT)
    report = {}
    for name, rows, key, base in panels():
        denied = {
            u: (
                forbidden(r)
                if name == "transfer_packages"
                else not permits(r)
                if name == "permissions_v2"
                else False
            )
            for u, r in rows.items()
        }
        report[name] = replay(rows, key, base, denied, logits[name])
    rows, key, _ = load()
    h, w, f = [read(REPLAY / f"{k}.json") for k in ("horizon", "wolf", "checks")]
    base = {u: {"scores": {"horizon": h[u], "wolf_small": w[u]}} for u in rows}
    report["russian"] = replay(rows, key, base, {u: f[u]["format"] for u in rows})
    (ROOT / "consensus-judge.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    run()
