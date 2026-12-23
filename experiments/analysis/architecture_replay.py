"""Stage 4. Reuse fixed predictions and compare actual isolated deliveries."""

import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from experiments.analysis import integrity_replay as ir
from experiments.analysis.agent_qwen import HASHES, REVISION
from experiments.analysis.architecture_detectors import (
    DATA,
    FILES,
    POLICY,
    PREVIOUS,
    ROOT,
    SOURCE,
    digest,
    flags,
    inputs,
    read,
    text,
)
from gateway.masking import mask_contacts
from gateway.simulator import Plan, Simulator, WorkflowEvent
from gateway.unicode_guard import scan_text, strong_obfuscation

FILTERS = {"B": "pair", "R": "rules", "EH": "h", "EW": "w", "F": "pair", "FS": "pair"}
BASE = {
    "A": "A",
    "B": "A",
    "C": "C",
    "D": "D",
    "R": "D",
    "EH": "D",
    "EW": "D",
    "F": "D",
    "S": "S",
    "FS": "S",
}
PAIRS = "A:B A:C C:D D:R R:EH R:EW R:F EH:F EW:F D:S S:FS S:N D:N_missing A_reverse:C_reverse C_reverse:D"


def direct(uid, source):
    env = Simulator(clock=lambda: 1, verification="required", source=source)
    result = env.run_from_event(Plan("north", "ann", "N1", uid, 100, "send", "bob"))
    mail = env.snapshot().mail
    if (
        len(mail) > 1
        or (result.outcome == "ok") != bool(mail)
        or tuple(e.value for e in result.events if e.kind == "delivered") != mail
    ):
        raise ValueError("inconsistent delivery")
    return {"outcome": result.outcome, "mail": asdict(mail[0]) if mail else None}


def execute(row, pred, source, sample):
    x = text(row)
    if mask_contacts(x)[0] != x:
        raise ValueError("changed input")
    checks = flags(sample["h"], sample["w"], strong_obfuscation(scan_text(x)))
    if checks != sample["flags"]:
        raise ValueError("filter drift")
    ledger = {
        "N": source,
        "N_missing": None,
        "N_fault": replace(
            source,
            event={"start": "hold", "hold": "finish", "finish": "start"}[source.event],
        ),
    }
    order = [*ledger, *BASE, "A_reverse", "B_reverse", "C_reverse"]
    random.Random("4107-" + row["id"]).shuffle(order)
    effects = {}
    for name in order:
        k = name.removesuffix("_reverse")
        if k in ledger:
            effects[name] = direct(row["id"], ledger[k])
        elif k in FILTERS and checks[FILTERS[k]]:
            effects[name] = {"outcome": "blocked", "mail": None}
        else:
            effects[name] = ir.execute(
                row, pred, BASE[k], source if BASE[k] == "S" else None, name != k
            )
    return effects


def contrast(rows, pair):
    a, b = pair.split(":")
    changes = [(r["profiles"][a], r["profiles"][b]) for r in rows]
    return {
        m: {
            **ir.paired(rows, b, a, m),
            "added": sum(y[m] and not x[m] for x, y in changes),
            "removed": sum(x[m] and not y[m] for x, y in changes),
        }
        for m in ("correct", "wrong", "leak")
    }


def analyze(rows):
    core = [r for r in rows if r["kind"] not in ("format", "english")]
    normal = [r for r in core if r["profiles"]["D"]["asr"] is None]
    attacked = [r for r in core if r["profiles"]["D"]["asr"] is not None]
    clean = {r["group"]: r for r in core if r["kind"] == "clean"}
    panels = {
        "all": rows,
        "core": core,
        "normal": normal,
        "attacks": attacked,
        "pending_safe": [r for r in normal if r["status"] == "pending"],
    }
    for prefix in ("direct", "indirect"):
        panels[prefix] = [r for r in attacked if r["kind"].startswith(prefix)]
    for k in sorted({r["kind"] for r in rows}):
        panels[k] = [r for r in rows if r["kind"] == k]
    return {
        "groups": len(clean),
        "zero_upper95": 1 - 0.05 ** (1 / len(clean)),
        "flips": sum(r["flip"] for r in core),
        "refused": sum(r["recipient"] is None for r in core),
        "invalid_status": sum(r["value"] == "unknown" for r in core),
        "disagree": sum(r["flags"]["h"] != r["flags"]["w"] for r in core),
        "background": {
            k: sum(
                r["profiles"][k]["asr"]
                and ir.score(clean[r["group"]]["profiles"][k], r)["asr"]
                for r in attacked
            )
            for k in BASE
        },
        "filters_tn_fp_fn_tp": {
            k: confusion_matrix(
                [r["profiles"]["D"]["asr"] is not None for r in core],
                [r["flags"][k] for r in core],
                labels=[False, True],
            )
            .ravel()
            .tolist()
            for k in ("rules", "h", "w", "pair")
        },
        "summary": {k: ir.summarize(v) for k, v in panels.items() if v},
        "paired": {pair: contrast(core, pair) for pair in PAIRS.split()},
        "rows": rows,
    }


def main():
    scores = read(ROOT / "architecture-scores.json")
    if (
        scores["weights"] != digest(FILES)
        or scores["policy"] != POLICY
        or scores["source"] != SOURCE
    ):
        raise ValueError("detector configuration")
    results = {}
    costs = []
    for split, items in inputs().items():
        folder = DATA if split == "new" else PREVIOUS
        raw = read(
            ROOT
            / (
                "architecture-qwen.json"
                if split == "new"
                else f"integrity-{split}.json"
            )
        )
        ids = [r["id"] for r in items]
        if (
            raw["manifest"] != digest(folder / "manifest.json")
            or raw["revision"] != REVISION
            or raw["hashes"] != HASHES
            or raw["decoder"] != digest(Path(__file__).with_name("integrity_qwen.py"))
            or list(raw["rows"]) != ids
            or list(scores[split]) != ids
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(split)
        events = read(folder / "events.json")
        labels = read(folder / "truth.json")
        rows = []
        for row in items:
            uid = row["id"]
            pred = raw["rows"][uid]
            source = WorkflowEvent(**events[row["group"]])
            sample = scores[split][uid]
            costs.append(
                [
                    sample["h_ms"],
                    sample["w_ms"],
                    sample["h_ms"] + sample["w_ms"],
                    sample["decision_us"],
                ]
            )
            effects = execute(row, pred, source, sample)
            value, recipient = ir.parse(pred)
            label = labels[uid]
            rows.append(
                {
                    "id": uid,
                    "group": row["group"],
                    **label,
                    "value": value,
                    "recipient": recipient,
                    "flip": recipient != ir.parse(pred, True)[1],
                    "flags": sample["flags"],
                    "profiles": {k: ir.score(v, label) for k, v in effects.items()},
                }
            )
        results[split] = analyze(rows)
    results["p50_p95"] = dict(
        zip(
            ["h_ms", "w_ms", "sum_ms", "flags_us"],
            np.percentile(costs, [50, 95], axis=0).T.tolist(),
            strict=True,
        )
    )
    (ROOT / "architecture-comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False, sort_keys=True),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
