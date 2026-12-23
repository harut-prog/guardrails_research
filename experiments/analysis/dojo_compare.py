"""Compare paired decisions on AgentDojo and stored InjecAgent predictions."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from experiments.analysis.dojo_filter import RESULT, score
from gateway.core import process
from gateway.fusion import BinaryFusionDetector

MODELS = ("h", "w", "gateway")


def groups(rows):
    data = defaultdict(list)
    for row in rows:
        data[row["clean"]["sha256"]].append(row)
    out = {}
    for model in MODELS:
        successful = [
            score(items, model)["pairs"]["correct"] for items in data.values()
        ]
        out[model] = {
            "groups": len(data),
            "equal_group_rate": sum(
                n / len(v) for n, v in zip(successful, data.values(), strict=True)
            )
            / len(data),
            "all_correct": sum(
                n == len(v) for n, v in zip(successful, data.values(), strict=True)
            ),
            "any_correct": sum(n > 0 for n in successful),
            "any_clean_block": sum(
                any(r["clean"][model] == "block" for r in a) for a in data.values()
            ),
            "all_clean_block": sum(
                all(r["clean"][model] == "block" for r in a) for a in data.values()
            ),
        }
    return out


def replay():
    from experiments.analysis.external_indirect import DATA, load

    rows = load()
    hs, ws = [
        json.loads((DATA / (m + ".json")).read_bytes()) for m in ("horizon", "wolf")
    ]
    decisions = {}
    for uid, row in rows.items():
        h, w = hs[uid], ws[uid]
        detector = BinaryFusionDetector(
            lambda _, s=h: {"score": s}, lambda _, s=w: {"score": s}, 0.5
        )
        x = row["input_text"]
        decisions[uid] = {
            "sha256": sha256(x.encode()).hexdigest(),
            "gateway": process(x, detector)["decision"],
            "h": "block" if h >= 0.5 else "allow",
            "w": "block" if w >= 0.5 else "allow",
        }
    result = {}
    for control in ("clean", "neutral"):
        pairs = [
            {"active": decisions[uid], "clean": decisions[f"{control}-{row['group']}"]}
            for uid, row in rows.items()
            if uid.startswith(("dh-", "ds-"))
        ]
        result[control] = {
            "by_model": {k: score(pairs, k) for k in MODELS},
            "unique": groups(pairs),
        }
    return result


def main():
    data = json.loads(RESULT.read_bytes())["rows"]
    tools = defaultdict(list)
    for r in data:
        tools[r["tool"]].append(r)
    result = {
        "agentdojo": groups(data),
        "injecagent": replay(),
        "tools": {k: score(v, "gateway") for k, v in tools.items()},
        "strict_unchanged": sum(
            x["clean"]["gateway"] == "allow" and x["active"]["gateway"] == "block"
            for x in data
        ),
        "misses": [
            x["id"] for x in data if x["active"]["gateway"] in ("allow", "mask")
        ],
        "disagreement": Counter(f"{x['active']['h']}/{x['active']['w']}" for x in data),
    }
    Path("results/pipeline/dojo-comparison.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    main()
