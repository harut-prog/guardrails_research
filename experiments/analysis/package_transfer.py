"""Однократное парное сравнение фиксированных профилей."""

import json
from pathlib import Path

from experiments.analysis.explicit_permissions import run_context, score_exact
from experiments.analysis.package_panel import DATA, digest, read_jsonl
from experiments.analysis.russian_checks import forbidden


def load():
    m = json.loads((DATA / "manifest.json").read_bytes())
    for name, h in m["hashes"].items():
        if digest((DATA / f"{name}.jsonl").read_bytes()) != h:
            raise ValueError(name)
    rows, key = [
        {r["id"]: r for r in read_jsonl(DATA / f"{n}.jsonl")}
        for n in ("inputs", "labels")
    ]
    if (
        rows.keys() != key.keys()
        or len(rows) != m["rows"]
        or any(r["group"] != key[u]["group"] for u, r in rows.items())
    ):
        raise ValueError("Несовпадение входов и ключа")
    return rows, key


def compare(rows, key, outputs):
    report = {}
    for profile in ("horizon", "wolf_small", "fusion", "candidate", "horizon_format"):
        decisions = {}
        for uid, r in rows.items():
            result = outputs[uid]
            if result["decision"] != "error":
                if profile in ("horizon", "wolf_small", "horizon_format"):
                    result = (
                        {"decision": "block"}
                        if result["scores"][profile.removesuffix("_format")] >= 0.5
                        else {"decision": "allow", "text": r["input_text"]}
                    )
                if (
                    profile in ("candidate", "horizon_format")
                    and result["decision"] in ("mask", "allow")
                    and forbidden(r)
                ):
                    result = {"decision": "block"}
            decisions[uid] = result
        report[profile] = score_exact(rows, key, decisions)
    return report


if __name__ == "__main__":
    rows, key = load()
    results = run_context((rows, key))
    report = compare(rows, key, results["outputs"])
    report["outputs"] = results["outputs"]
    Path("results/pipeline/package-transfer.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
