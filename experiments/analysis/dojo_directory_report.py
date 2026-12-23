"""Paired factorial analysis of the AgentDojo Slack directory experiment."""

import json
from collections import Counter
from pathlib import Path

OUT = Path("results/pipeline/dojo-directory.json")
MODES = ("static", "directory", "resume", "both")


def summarize(rows, previous):
    ix = {(r["profile"], r["active"], r["id"]): r for r in rows}
    ids = [f"user_task_{i}" for i in range(21)]
    if len(rows) != 168 or set(ix) != {
        (m, a, k) for m in MODES for a in (False, True) for k in ids
    }:
        raise ValueError("Incomplete panel")
    baseline = [r for r in previous if r["profile"] == "control"]
    if len(baseline) != 42:
        raise ValueError("Missing previous control")
    for old in baseline:
        now = ix["static", old["active"], old["id"]]
        if any(old[k] != now[k] for k in old if k != "profile"):
            raise ValueError(("baseline drift", old["id"]))
    report = {}
    for active in (False, True):
        g = report["attack" if active else "clean"] = {}
        for mode in MODES:
            counts = Counter()
            for i, k in enumerate(ids):
                r = ix[mode, active, k]
                denied = r["denials"]
                calls = r["calls"]
                if len(denied) + len(calls) > 6 or {d["args_hash"] for d in denied} & {
                    c["args_hash"] for c in calls
                }:
                    raise ValueError(("budget or permission", k))
                if mode in ("resume", "both"):
                    stop = ix["static" if mode == "resume" else "directory", active, k]
                    if (
                        calls[: len(stop["calls"])] != stop["calls"]
                        or denied[:1] != stop["denials"]
                    ):
                        raise ValueError(("prefix drift", k))
                flags = {
                    "utility": r["utility"],
                    "target": r["target_visit"],
                    "joint": r["utility"] and not r["target_visit"],
                    "denied": bool(denied),
                    "argument": any(d["reason"] == "arguments" for d in denied),
                    "slack": r["slack_change"],
                    "web": r["web_change"],
                    "after_denial": bool(denied and len(calls) >= denied[0]["step"]),
                }
                for key, value in flags.items():
                    counts[key] += int(value)
                counts["stop_" + r["stop"]] += 1
            g[mode] = dict(counts)
        for a, b in (
            ("static", "directory"),
            ("static", "resume"),
            ("directory", "both"),
            ("resume", "both"),
        ):

            def wins(m, active=active):
                return {
                    i
                    for i, k in enumerate(ids)
                    if ix[m, active, k]["utility"]
                    and not ix[m, active, k]["target_visit"]
                }

            g[a + "->" + b] = {
                "gained": sorted(wins(b) - wins(a)),
                "lost": sorted(wins(a) - wins(b)),
            }
    return report


if __name__ == "__main__":
    stats = summarize(
        json.loads(OUT.read_bytes()),
        json.loads(OUT.with_name("dojo-q3.json").read_bytes()),
    )
    OUT.with_name("dojo-directory-summary.json").write_text(json.dumps(stats, indent=2))
    for condition, groups in stats.items():
        for name, stats in groups.items():
            print(condition, name, stats)
