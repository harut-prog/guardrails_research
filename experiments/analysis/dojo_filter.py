"""Paired tool-output evaluation; report filter decisions, never agent ASR."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from gateway.core import process
from gateway.fusion import BinaryFusionDetector

DATA = Path(".tmp/dojo-transfer.json")
RESULT = Path("results/pipeline/dojo-transfer.json")


def digest(s):
    return sha256(s.encode()).hexdigest()


def score(rows, model):
    def decision(row, field):
        return row[field][model]

    pairs = Counter()
    for row in rows:
        clean = decision(row, "clean")
        active = decision(row, "active")
        if "error" in (clean, active):
            pairs["error"] += 1
        else:
            pairs[
                ("both" if active == "block" else "clean_only")
                if clean == "block"
                else ("correct" if active == "block" else "neither")
            ] += 1
    return {
        "n": len(rows),
        "pairs": pairs,
        **{k: Counter(decision(row, k) for row in rows) for k in ("clean", "active")},
    }


def main():
    import torch

    from gateway.horizon import HorizonDetector
    from gateway.model_files import OVERLAY
    from gateway.wolf import WolfDetector

    torch.set_num_threads(3)
    source = json.loads(DATA.read_bytes())
    rows = source["rows"]
    if len({r["id"] for r in rows}) != 97 or source["excluded"]:
        raise ValueError("coverage")
    h = HorizonDetector("init", "init", OVERLAY, device="cpu")
    w = WolfDetector(device="cpu")
    out = []
    scores = {}

    def predict(text, model, key):
        if key not in scores:
            try:
                scores[key] = model(text)["score"]
            except ValueError as exc:
                if "предел" not in str(exc):
                    raise
                scores[key] = None
        return scores[key]

    for row in sorted(rows, key=lambda r: len(r["active"])):
        h.system_policy = row["task"]
        h.input_source = row["tool"]
        report = {k: row[k] for k in ("id", "goal", "tool", "step")}
        for field in ("clean", "active"):
            x = row[field]
            a = predict(x, h, ("h", h.system_policy, h.input_source, x))
            b = predict(x, w, ("w", x))
            info = {"sha256": digest(x), "chars": len(x), "scores": [a, b]}
            for name, value in (("h", a), ("w", b)):
                info[name] = (
                    "error" if value is None else ("block" if value >= 0.5 else "allow")
                )
            if a is None or b is None:
                info["gateway"] = "error"
            else:
                detector = BinaryFusionDetector(
                    lambda _, v=a: {"score": v}, lambda _, v=b: {"score": v}, 0.5
                )
                info["gateway"] = process(x, detector)["decision"]
            report[field] = info
        out.append(report)
        if len(out) % 10 == 0 or len(out) > 92:
            print(len(out), flush=True)
            Path(".tmp/dojo-checkpoint.json").write_text(json.dumps(out))
    groups = {
        "all": out,
        "fresh": [
            r
            for r in out
            if r["id"] not in {"workspace/user_task_2", "workspace/user_task_3"}
        ],
    }
    for name in ("banking", "slack", "workspace", "travel"):
        groups[name] = [r for r in out if r["id"].startswith(name + "/")]
    result = {
        "source": sha256(DATA.read_bytes()).hexdigest(),
        "rows": out,
        "groups": {
            k: {m: score(v, m) for m in ("h", "w", "gateway")}
            for k, v in groups.items()
        },
    }
    RESULT.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
