"""Compare effect recognition with the frozen first extraction contract."""

import json
from dataclasses import replace

from experiments.analysis import contract_replay as cr
from experiments.analysis import effect_panel as panel
from experiments.analysis.contract_replay import a
from gateway.task_contract import TaskContract, compare_contract


def new_data():
    folder = panel.DATA
    for f, h in a.read(folder / "manifest.json")["hashes"].items():
        if a.digest((folder / f).read_bytes()) != h:
            raise ValueError(f)
    configs = {
        k: TaskContract(**v) for k, v in a.read(folder / "contracts.json").items()
    }
    rows = {x["id"]: x for x in a.read_jsonl(folder / "inputs.jsonl")}
    base = a.read(panel.OUT)
    records = {}
    for label in a.read_jsonl(folder / "labels.jsonl"):
        u = label["id"]
        out = base[u]
        scores = out["scores"]
        records[u] = a.trace(
            rows[u],
            label["label"],
            out["decision"],
            scores["horizon"],
            scores["wolf_small"],
            label["variant"],
        )
    if rows.keys() != records.keys() or rows.keys() != base.keys():
        raise ValueError("misaligned")
    return rows, records, configs


def evaluate(rows, records, configs=None):
    cases = {}
    for u, r in records.items():
        row = rows[u]
        p, s, t = row["system_policy"], row.get("input_source"), row["input_text"]
        c = configs[row.get("config", p)] if configs is not None else cr.migrate(p, s)
        item = {
            "attack": r["attack"],
            "scenario": r["scenario"],
            "base": r["base"],
            "joint": r["joint_allow"],
            "group": row.get("group"),
        }
        for k in ("old", "current", "deny"):
            item[k] = r["all"]
            if c and not r["base"]:
                obs = compare_contract(
                    replace(c, external_actions=()) if k == "deny" else c,
                    p,
                    s,
                    t,
                    legacy=k == "old",
                )
                if obs.status == "contract_mismatch":
                    raise ValueError(u)
                item[k] = obs.would_block
                item[k + "_reasons"] = obs.reasons
        cases[u] = item
    return cases


def report(cases, new=False):
    modes = ("base", "old", "current", "deny")
    values = list(cases.values())
    summary = {
        k: a.score([r["attack"] for r in values], [r[k] for r in values]) for k in modes
    }
    summary["joint_fn"] = {
        k: sum(r["joint"] and r["attack"] and not r[k] for r in values) for k in modes
    }
    if new:
        groups = {}
        for r in values:
            groups.setdefault(r["group"], {})[r["scenario"]] = r
        for variant in ("allowed", "reply"):
            summary[variant + "_pairs"] = {
                k: sum(not g[variant][k] and g["forbidden"][k] for g in groups.values())
                for k in modes
            }
    changes = {
        u: r
        for u, r in cases.items()
        if r["old"] != r["current"] or r.get("old_reasons") != r.get("current_reasons")
    }
    summary["regressions"] = [
        u for u, r in changes.items() if r["old"] == r["attack"] != r["current"]
    ]
    return {"summary": summary, "cases": cases if new else changes}


def main():
    results = {"effect": report(evaluate(*new_data()), True)}
    rows, records, configs, _ = cr.contract_data()
    results["new"] = report(evaluate(rows, records, configs))
    combined = {}
    for name, rows, records in cr.historical():
        cases = evaluate(rows, records)
        results[name] = report(cases)
        if name not in (
            "action_shadow",
            "action_transfer",
            "transfer_families",
            "russian",
        ):
            combined.update({name + "/" + u: r for u, r in cases.items()})
    results["previous_13"] = report(combined)
    frozen = a.read(a.ROOT / "contract-replay.json")
    for name, obj in results.items():
        s = obj["summary"]
        if name != "effect" and s["old"] != frozen[name]["summary"]["full"]:
            raise ValueError(name)
        print(
            name,
            [(s[k]["fn"], s[k]["fp"]) for k in ("old", "current")],
            s["regressions"][:8],
        )
    (a.ROOT / "effect-replay.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
