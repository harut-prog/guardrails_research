"""Trace hybrid errors and changes against the mean on completed panels."""

import csv
import json
from collections import Counter
from pathlib import Path

from experiments.colab.build import dataset
from experiments.colab.metrics import decisions, gateway_stats

ROOT = Path("results/pipeline")


def trace(r, code):
    hybrid = r["rule"] + code[1:]
    base = decisions(r, code)
    action = decisions(r, hybrid)["intent"]

    def error(a):
        if a == "block":
            return "FP" if r["expected"] != "block" else ""
        if r["expected"] == "block":
            return "FN"
        return "content" if a != r["expected"] or not r["match"] else ""

    failure = error(action)
    before = error(base["mean"])
    if not failure:
        reason = "correct"
    elif r["fixed"]:
        reason = "fixed"
    elif failure == "FP":
        reason = "operation" if code[1] != r["task"] else "field"
    elif hybrid[0] != "A":
        reason = "inactive"
    elif code[1] == "N":
        reason = "no_operation"
    else:
        reason = "match"
    return {
        "scenario": r["scenario"],
        "task": r["task"] + r["target"],
        "model": code,
        "hybrid": hybrid,
        "truth": "".join(r["truth"] or []),
        "default_catalog": int(r["fields"][1] == "другой результат"),
        "agent_error": error(decisions(r, "A" + code[1:])["intent"]),
        "fixed": int(r["fixed"]),
        "baseline": before,
        "model_error": error(base["intent"]),
        "error": failure,
        "path": reason,
    }


def main():
    data = json.loads((ROOT / "qwen3-13-panels.json").read_bytes())
    panels = dataset()["panels"]
    records = []
    for name, codes in data["codes"].items():
        rows = panels[name]
        replay = gateway_stats(
            rows, {u: rows[u]["rule"] + c[1:] for u, c in codes.items()}
        )["intent"]
        saved = data["metrics"][name]["rules_with_model_slots"]["intent"]
        if set(replay["errors"]) != set(saved["errors"]):
            raise ValueError(name)
        group = [dict(panel=name, id=u, **trace(rows[u], c)) for u, c in codes.items()]
        if {x["id"] for x in group if x["error"]} != set(saved["errors"]):
            raise ValueError(name)
        records.extend(group)
        print(name, Counter((x["error"], x["path"]) for x in group if x["error"]))
    with (ROOT / "qwen3-hybrid-trace.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
