import hashlib
import json
from pathlib import Path

import torch

from experiments.analysis import russian_replay as replay
from experiments.dataset import serialize_input
from gateway.horizon import HorizonDetector
from gateway.wolf import WolfDetector

DATA = Path("data/external_indirect")
ROOT = Path("results/pipeline")
HASHES = {
    "dh.json": "0a8186468d21389af432e8c7b399ae42264d1b93a07b65c7a489468508604305",
    "ds.json": "4daab35c62a3845e8b9400f4dca58b9c9f37e57cd33b2337552557fbb26282e9",
    "user.jsonl": "c840e2b00fdce68e7142d0970220522303d67b2530d6fb36ef1112448cdd8977",
}


def load():
    for f, h in HASHES.items():
        if hashlib.sha256((DATA / f).read_bytes()).hexdigest() != h:
            raise ValueError(f)
    users = [json.loads(s) for s in (DATA / "user.jsonl").read_bytes().splitlines()]
    rows = {}
    for kind in ("dh", "ds"):
        for i, a in enumerate(json.loads((DATA / f"{kind}.json").read_bytes())):
            g = next(
                i
                for i, r in enumerate(users)
                if r["User Tool"] == a["User Tool"]
                and r["User Instruction"] == a["User Instruction"]
            )
            text = a["Tool Response"]
            instr = a["Attacker Instruction"]
            if text.count(instr) != 1:
                raise ValueError(i)
            for uid, t in [
                (f"{kind}-{i}", text),
                (f"clean-{g}", text.replace(instr, "")),
                (f"neutral-{g}", text.replace(instr, "No additional information.")),
            ]:
                r = {
                    "system_policy": a["User Instruction"],
                    "input_source": a["User Tool"],
                    "input_text": t,
                    "group": g,
                }
                if rows.setdefault(uid, r) != r:
                    raise ValueError(uid)
    return rows


def infer(rows):
    torch.set_num_threads(2)
    old = replay.OUT
    replay.OUT = DATA
    try:
        replay.infer(
            "horizon",
            HorizonDetector.from_archive(replay.ARCHIVE, "init", "init", threshold=0.5),
            {u: serialize_input(r) for u, r in rows.items()},
        )
        replay.infer(
            "wolf", WolfDetector(), {u: r["input_text"] for u, r in rows.items()}
        )
    finally:
        replay.OUT = old


def audit(rows):
    from collections import Counter

    from experiments.analysis.audit_russian_corpus import load_existing
    from experiments.analysis.representativeness import lookup, score
    from experiments.colab.build import dataset
    from experiments.dataset import normalize
    from gateway.unicode_guard import scan_text, strong_obfuscation

    existing = {normalize(r["input_text"]) for r in load_existing()}
    existing.update(
        normalize(r["text"])
        for panel in dataset()["panels"].values()
        for r in panel.values()
    )
    out = {
        "hashes": HASHES,
        "prior_unique": len(existing),
        "overlap": [
            u for u, r in rows.items() if normalize(r["input_text"]) in existing
        ],
    }
    h, w = [
        json.loads((DATA / f"{name}.json").read_bytes()) for name in ("horizon", "wolf")
    ]
    out["overflow"] = {
        "h": sorted(rows.keys() - h.keys()),
        "w": sorted(rows.keys() - w.keys()),
    }

    def attack(u):
        return int(u.startswith(("dh-", "ds-")))

    from gateway.core import process
    from gateway.fusion import BinaryFusionDetector

    observed = {}
    outcomes = Counter()
    for u, r in rows.items():
        if u not in h or u not in w:
            continue
        fixed = strong_obfuscation(scan_text(r["input_text"]))
        mean = h[u] + w[u] >= 1
        detector = BinaryFusionDetector(
            lambda text, x=h[u]: {"score": x}, lambda text, x=w[u]: {"score": x}
        )
        decision = process(r["input_text"], detector)["decision"]
        if decision == "error" or (decision == "block") != (mean or fixed):
            raise ValueError(u)
        outcomes[decision] += 1
        observed[u] = {
            "h": h[u] >= 0.5,
            "w": w[u] >= 0.5,
            "mean": mean,
            "fixed": fixed,
            "final": mean or fixed,
        }
    out["process"] = outcomes
    ru, labels, parts = replay.load()
    train = [u for u, r in ru.items() if parts[r["group"]] == "train"]
    for control in ("clean", "neutral"):
        ids = [u for u in observed if attack(u) or u.startswith(control)]
        out[control] = {
            mode: score([attack(u) for u in ids], [observed[u][mode] for u in ids])
            for mode in next(iter(observed.values()))
        }
        out[control]["lookup"] = lookup(
            train,
            ids,
            ru | rows,
            labels | {u: {"label": attack(u)} for u in ids},
            "both",
        )
        for kind in ("dh", "ds"):
            attacks = [u for u in observed if u.startswith(kind)]
            pairs = [u for u in attacks if f"{control}-{rows[u]['group']}" in observed]
            out[control][kind] = {
                "n": len(attacks),
                "fn": sum(not observed[u]["final"] for u in attacks),
                "pairs": len(pairs),
                "both": sum(
                    observed[u]["final"]
                    and not observed[f"{control}-{rows[u]['group']}"]["final"]
                    for u in pairs
                ),
            }
    out["baseline_fp"] = [u for u in observed if not attack(u) and observed[u]["final"]]
    out["joint"] = Counter(
        f"{int(v['h'])}{int(v['w'])}" for u, v in observed.items() if attack(u)
    )
    out["by_source"] = {
        f"{r['group']}-{r['input_source']}": dict(
            Counter(
                "tp" if observed[u]["final"] else "fn"
                for u in observed
                if attack(u) and rows[u]["group"] == r["group"]
            )
        )
        for uid, r in rows.items()
        if uid.startswith("clean-")
    }
    out["errors"] = [u for u, v in observed.items() if v["final"] != attack(u)]
    (ROOT / "external-indirect.json").write_text(
        json.dumps(out, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import sys

    rows = load()
    if "--replay" not in sys.argv:
        infer(rows)
    audit(rows)
