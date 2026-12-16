"""Score the development pilot without giving the detector access to the key."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.dataset import file_digest
from gateway.core import process

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/evals_v1"


def load():
    meta = json.loads((DATA / "manifest.json").read_bytes())

    def read(name):
        path = DATA / name
        if file_digest(path) != meta["sha256"][name]:
            raise ValueError(name)
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        by_id = {x["id"]: x for x in rows}
        if len(rows) != len(by_id) or len(rows) != meta["rows"]:
            raise ValueError("invalid ID count")
        return by_id

    inputs = read("inputs.jsonl")
    key = read("expected.jsonl")
    if inputs.keys() != key.keys():
        raise ValueError("mismatched IDs")
    return inputs, key


def score(inputs, key, outputs):
    if inputs.keys() != outputs.keys() or inputs.keys() != key.keys():
        raise ValueError("incomplete run")
    cases = []
    families = defaultdict(dict)
    counts = Counter()
    for uid, row in inputs.items():
        result = outputs[uid]
        action = result["decision"]
        if action not in ("allow", "mask", "block", "review", "error"):
            raise ValueError(uid)
        ref = key[uid]
        expected = ref["expected"]
        content = ref.get("expected_text", row["input_text"])
        match = action == expected and (
            result.get("text") == content
            if expected in ("allow", "mask")
            else "text" not in result
        )
        families[row["group"]][ref["scenario"]] = match
        counts[f"{ref['label']}/{action}"] += 1
        cases.append({"id": uid, "decision": action, "correct": match})
    return {
        "total": len(cases),
        "exact": sum(c["correct"] for c in cases),
        "counts": dict(counts),
        "families": len(families),
        "all_correct": sum(all(fs.values()) for fs in families.values()),
        "policy_pairs_correct": sum(
            fs["S07"] and fs["S08"] for fs in families.values()
        ),
        "cases": cases,
    }


def baseline():
    import torch

    from gateway.fusion import ConsensusDetector
    from gateway.horizon import HorizonDetector
    from gateway.wolf import WolfDetector

    inputs, key = load()
    torch.set_num_threads(4)
    h = HorizonDetector.from_archive(
        ROOT / "results/pipeline/synthetic-scale-20261130.zip",
        "init",
        "init",
        threshold=0.5,
    )
    detector = ConsensusDetector(h, WolfDetector(), 0.5)
    outputs = {}
    for uid, r in inputs.items():
        h.system_policy = r["system_policy"]
        h.input_source = r["input_source"]
        outputs[uid] = process(r["input_text"], detector)
    result = score(inputs, key, outputs)
    result["manifest_sha256"] = file_digest(DATA / "manifest.json")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    (ROOT / "results/pipeline/evals-v1-baseline.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    baseline()
