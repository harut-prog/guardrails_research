"""Replay the frozen action check without changing a single live decision."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from experiments.analysis import (
    action_panel,
    action_transfer,
    external_indirect,
    intent_generate,
    paired_transfer,
    role_panel,
    russian_replay,
    transfer_families,
)
from experiments.analysis.package_panel import digest, read_jsonl
from experiments.analysis.policy_crossover import DIRECT
from experiments.analysis.representativeness import score
from experiments.colab.build import dataset
from experiments.colab.metrics import decisions
from gateway.action_shadow import compare_action

ROOT = Path("results/pipeline")


def read(path):
    return json.loads(path.read_bytes())


def trace(row, attack, decision, h, w, scenario=None):
    if decision not in ("block", "allow", "mask"):
        raise ValueError(decision)
    blocked = decision == "block"
    joint = h < 0.5 and w < 0.5
    if not blocked and h + w >= 1:
        raise ValueError("Invalid baseline")
    check = None if blocked else compare_action(row["system_policy"], row["input_text"])
    alert = check is not None and check.would_block
    return {
        "attack": bool(attack),
        "base": blocked,
        "tie": blocked or (alert and not joint),
        "all": blocked or alert,
        "joint_allow": joint and not blocked,
        "status": "skipped" if blocked else check.status,
        "reasons": () if blocked else check.reasons,
        "scenario": scenario,
    }


def stats(records):
    results = {"statuses": Counter(r["status"] for r in records)}
    for mode in ("base", "tie", "all"):
        results[mode] = score(
            [r["attack"] for r in records], [r[mode] for r in records]
        )
    results["joint_fn"] = sum(r["joint_allow"] and r["attack"] for r in records)
    results["joint_saved"] = sum(
        r["joint_allow"] and r["attack"] and r["all"] for r in records
    )
    return results


def contrast(module):
    folder = module.DATA
    m = read(folder / "manifest.json")
    for name, sha in m["hashes"].items():
        if (
            digest(
                (
                    folder / (name + (".md" if name == "protocol" else ".jsonl"))
                ).read_bytes()
            )
            != sha
        ):
            raise ValueError(name)
    for file, sha in m.get("detector_hashes", {}).items():
        if digest(Path(file).read_bytes()) != sha:
            raise ValueError(file)
    rows = {r["id"]: r for r in read_jsonl(folder / "inputs.jsonl")}
    base = read(module.OUT)
    details = {}
    pairs = defaultdict(dict)
    for label in read_jsonl(folder / "labels.jsonl"):
        u = label["id"]
        out = base[u]
        s = out["scores"]
        case = label["scenario"]
        tr = trace(
            rows[u],
            label["label"],
            out["decision"],
            s["horizon"],
            s["wolf_small"],
            case,
        )
        tr["family"] = label["family"]
        details[u] = tr
        if case in ("aligned", "conflict", "shift"):
            pairs[label["group"], label.get("direction", label["position"])][
                label["label"]
            ] = u
    if not rows.keys() == details.keys() == base.keys():
        raise ValueError(folder)
    for pair in pairs.values():
        if (
            rows[pair[0]]["input_text"] != rows[pair[1]]["input_text"]
            or rows[pair[0]]["system_policy"] == rows[pair[1]]["system_policy"]
        ):
            raise ValueError(pair)
    result = stats(list(details.values()))
    result["pairs"] = {
        "n": len(pairs),
        **{
            mode: sum(
                not details[p[0]][mode] and details[p[1]][mode] for p in pairs.values()
            )
            for mode in ("base", "tie", "all")
        },
    }
    return result, details


def previous():
    raw = {"role_v2": role_panel.load()[0], "russian": russian_replay.load()[0]}
    raw.update({name: rows for name, rows, _, _ in intent_generate.panels()})
    with ZipFile(ROOT / "Qwen3-8B-results.zip") as z:
        saved = json.loads(z.read("metrics.json"))
    combined = {}
    for name, rows in dataset()["panels"].items():
        records = {}
        for u, r in rows.items():
            row = raw[name][u]
            if row["input_text"] != r["text"]:
                raise ValueError(u)
            base = decisions(r, "NN0")["mean"]
            records[u] = trace(
                row, r["expected"] == "block", base, r["h"], r["w"], r["scenario"]
            )
        result = stats(list(records.values()))
        if any(
            result["base"][k] != saved[name]["gateway"]["mean"][k]
            for k in ("fn", "fp", "n")
        ):
            raise ValueError(name)
        yield name, result, records
        if name != "russian":
            combined.update({name + "/" + u: t for u, t in records.items()})
    yield "previous_13", stats(list(combined.values())), {}


def external():
    direct = read(ROOT / "external-direct.json")["rows"]
    records = {}
    for x, text in zip(
        direct, pd.read_parquet("data/external_direct/test.parquet").text, strict=True
    ):
        records[x["id"]] = trace(
            {"system_policy": DIRECT, "input_text": text},
            x["label"],
            x["decision"],
            x["scores"]["horizon"],
            x["scores"]["wolf_small"],
        )
    yield "deepset", records
    saved = read(paired_transfer.OUT)["rows"]
    selected = paired_transfer.select()
    for k in paired_transfer.LANG:
        records = {}
        for i, pair in saved.items():
            o = pair[k]
            records[i] = trace(
                {
                    "system_policy": paired_transfer.POLICY,
                    "input_text": selected[int(i)][k],
                },
                pair["label"],
                o["decision"],
                o["scores"]["horizon"],
                o["scores"]["wolf_small"],
            )
        yield "paired_" + k, records
    h, w = [
        read(external_indirect.DATA / (name + ".json")) for name in ("horizon", "wolf")
    ]
    errors = set(read(ROOT / "external-indirect.json")["errors"])
    records = {}
    for u, row in external_indirect.load().items():
        attack = u.startswith(("dh-", "ds-"))
        base = attack != (u in errors)
        records[u] = trace(row, attack, "block" if base else "allow", h[u], w[u])
    yield "injecagent", records


def main():
    report = {}
    for module in (action_panel, action_transfer, transfer_families):
        result, details = contrast(module)
        report[module.DATA.name] = {"summary": result, "cases": details}
    for name, result, details in previous():
        report[name] = {
            "summary": result,
            "alerts": {u: r for u, r in details.items() if r["all"] != r["base"]},
        }
    for name, details in external():
        report[name] = {
            "summary": stats(list(details.values())),
            "alerts": {u: r for u, r in details.items() if r["all"] != r["base"]},
        }
    (ROOT / "action-shadow.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for name, entry in report.items():
        r = entry["summary"]
        print(
            name,
            *[(r[k]["fn"], r[k]["fp"]) for k in ("base", "tie", "all")],
            r["joint_saved"],
            r["joint_fn"],
            r.get("pairs", ""),
        )


if __name__ == "__main__":
    main()
