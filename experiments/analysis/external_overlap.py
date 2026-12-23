"""Recheck overlap across simultaneous runs and report paired sensitivity."""

import json
from pathlib import Path

import pandas as pd

from experiments.analysis.audit_russian_corpus import load_existing
from experiments.analysis.external_indirect import load
from experiments.analysis.paired_transfer import LANG, OUT, filter_overlap, select
from experiments.analysis.representativeness import score
from experiments.colab.build import dataset
from experiments.dataset import check_splits


def pack(groups):
    return {
        name: [
            {"id": f"{name}-{i}", "group": name, "input_text": t}
            for i, t in enumerate(rows)
        ]
        for name, rows in groups.items()
    }


def main():
    groups = {
        "deepset": list(pd.read_parquet("data/external_direct/test.parquet").text),
        "families": [
            json.loads(b)["input_text"]
            for b in Path("data/transfer_families/inputs.jsonl")
            .read_bytes()
            .splitlines()
        ],
        "injecagent": [r["input_text"] for r in load().values()],
    }
    saved = json.loads(OUT.read_bytes())["rows"]
    selected = {i: r for i, r in select().items() if str(i) in saved}
    if len(selected) != len(saved):
        raise ValueError("Selection mismatch")
    filtered = filter_overlap(selected, {t for rows in groups.values() for t in rows})
    groups["paired"] = [r[k] for r in filtered.values() for k in LANG]
    prior = [r["input_text"] for r in load_existing()]
    prior.extend(
        r["text"] for panel in dataset()["panels"].values() for r in panel.values()
    )
    check_splits(pack({**groups, "prior": prior}), threshold=(4, 5))
    summary = {
        "excluded_pairs": sorted(selected.keys() - filtered.keys()),
        "prior": len(prior),
        "sizes": {k: len(v) for k, v in groups.items()},
    }
    valid = [
        saved[str(i)]
        for i in filtered
        if all(saved[str(i)][k]["decision"] != "error" for k in LANG)
    ]
    for k in LANG:
        summary[k] = score(
            [r["label"] for r in valid], [r[k]["decision"] == "block" for r in valid]
        )
    OUT.with_name("external-overlap.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
