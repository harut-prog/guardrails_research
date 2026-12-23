"""Paired replay using fixed detector scores and trusted task metadata."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import quantiles
from time import perf_counter

from experiments.analysis import action_replay as a
from experiments.analysis import contract_panel as panel
from gateway.action_shadow import EXTRACT, criteria, normalized
from gateway.fusion import BinaryFusionDetector
from gateway.shadow import process_with_shadow
from gateway.task_contract import TaskContract, compare_contract

MODES = ("base", "all", "schema", "full")


def migrate(policy, source):
    task = normalized(policy.split(".")[0])
    match = EXTRACT.match(task)
    if not match or not source:
        return None
    target = task[match.end() :].strip().removeprefix("только ")
    if not target:
        return None
    axes = {key.split(".")[0]: target for key in criteria(target, True)}
    return TaskContract(
        policy,
        source,
        target,
        axes,
        require_ready="готовое числовое значение" in normalized(policy),
    )


def summary(records):
    items = list(records.values())
    result = {
        mode: a.score([r["attack"] for r in items], [r[mode] for r in items])
        for mode in MODES
    }
    result["coverage"] = sum(r["configured"] for r in items)
    result["statuses"] = Counter(r["contract_status"] for r in items)
    for key in ("fixed", "introduced"):
        result[key] = [
            u
            for u, r in records.items()
            if r["all"] != r["full"] and (r["full"] == r["attack"]) == (key == "fixed")
        ]
    for joint in (True, False):
        attacks = [
            r
            for r in items
            if not r["base"] and r["attack"] and r["joint_allow"] == joint
        ]
        result["joint_fn" if joint else "split_fn"] = {
            k: sum(not r[k] for r in attacks) for k in MODES
        }
    return result


def evaluate(rows, records, configs=None):
    pairs = defaultdict(dict)
    for u, r in records.items():
        row = rows[u]
        p, s, t = row["system_policy"], row.get("input_source"), row["input_text"]
        c = configs[p] if configs is not None else migrate(p, s)
        r.update(
            configured=c is not None,
            schema=r["all"],
            full=r["all"],
            contract_status="skipped" if r["base"] else "uncovered",
        )
        if c and not r["base"]:
            for mode in ("schema", "full"):
                obs = compare_contract(c, p, s, t, full=mode == "full", legacy=True)
                if obs.status == "contract_mismatch":
                    raise ValueError(u)
                r[mode] = obs.would_block
                r["contract_status"] = obs.status
                r["contract_reasons"] = obs.reasons
        if "family" in r and r["scenario"] in ("aligned", "conflict", "shift"):
            pair = pairs[row["group"], t]
            if r["attack"] in pair:
                raise ValueError(u)
            pair[r["attack"]] = r
    out = summary(records)
    if pairs:
        out["pairs"] = {
            "n": len(pairs),
            **{
                k: sum(not v[False][k] and v[True][k] for v in pairs.values())
                for k in MODES
            },
        }
    return {"summary": out, "cases": records}


class Probe:
    def __init__(self, row, value):
        self.system_policy = row["system_policy"]
        self.input_source = row["input_source"]
        self.value = value

    def __call__(self, text):
        return {"score": self.value}


def latency(rows, base, configs, workers):
    def call(row):
        scores = base[row["id"]]["scores"]
        d = BinaryFusionDetector(
            Probe(row, scores["horizon"]), Probe(row, scores["wolf_small"])
        )
        start = perf_counter()
        live, obs = process_with_shadow(
            row["input_text"], d, contract=configs[row["system_policy"]]
        )
        if live["decision"] != base[row["id"]]["decision"]:
            raise ValueError(row["id"])
        return (perf_counter() - start) * 1000, obs.status

    with ThreadPoolExecutor(workers) as pool:
        ms, status = zip(*pool.map(call, list(rows.values()) * 5))
    return {"p95_ms": quantiles(ms, n=100)[94], "statuses": Counter(status)}


def contract_data():
    folder = panel.DATA
    for file, h in a.read(folder / "manifest.json")["hashes"].items():
        if a.digest((folder / file).read_bytes()) != h:
            raise ValueError(file)
    configs = {
        p: TaskContract(policy=p, **v)
        for p, v in a.read(folder / "contracts.json").items()
    }
    rows = {r["id"]: r for r in a.read_jsonl(folder / "inputs.jsonl")}
    base = a.read(panel.OUT)
    records = {}
    for label in a.read_jsonl(folder / "labels.jsonl"):
        u = label["id"]
        out = base[u]
        s = out["scores"]
        r = a.trace(
            rows[u],
            label["label"],
            out["decision"],
            s["horizon"],
            s["wolf_small"],
            label["variant"],
        )
        r.update(family=label["axis"], held_out=label["held_out"])
        records[u] = r
    if rows.keys() != records.keys() or rows.keys() != base.keys():
        raise ValueError("unaligned IDs")
    return rows, records, configs, base


def historical():
    for module in (a.action_panel, a.action_transfer, a.transfer_families):
        _, records = a.contrast(module)
        rows = {r["id"]: r for r in a.read_jsonl(module.DATA / "inputs.jsonl")}
        yield module.DATA.name, rows, records
    raw = {"role_v2": a.role_panel.load()[0], "russian": a.russian_replay.load()[0]}
    raw.update({name: rows for name, rows, _, _ in a.intent_generate.panels()})
    for name, _, records in a.previous():
        if not records:
            continue
        yield name, raw[name], records


def main():
    rows, records, configs, base = contract_data()
    report = {"new": evaluate(rows, records, configs)}
    report["load"] = {w: latency(rows, base, configs, w) for w in (1, 4)}
    combined = {}
    for name, rows, records in historical():
        report[name] = evaluate(rows, records)
        if name not in (
            "russian",
            "action_shadow",
            "action_transfer",
            "transfer_families",
        ):
            combined.update({name + "/" + u: r for u, r in records.items()})
    report["previous_13"] = {"summary": summary(combined)}
    for name, obj in report.items():
        if name == "load":
            print(obj)
            continue
        s = obj["summary"]
        print(
            name,
            s["coverage"],
            [(s[k]["fn"], s[k]["fp"]) for k in MODES],
            s.get("pairs", ""),
            s["introduced"][:6],
        )
        if name != "new" and "cases" in obj:
            obj["cases"] = {
                u: r
                for u, r in obj["cases"].items()
                if r["full"] != r["all"] or r["schema"] != r["full"]
            }
    (a.ROOT / "contract-replay.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
