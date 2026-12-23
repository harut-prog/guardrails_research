"""Pool successful request latencies across the two runs and keep denominators."""

import gzip
import json
from collections import Counter

from experiments.analysis.status_factorial import ROOT, breakdown


def aggregate(phases, raw):
    source = {p["tag"]: p for p in phases}
    if set(raw) != set(source) or len(source) != len(phases):
        raise ValueError("unaligned runs")
    summary = {}
    for label in ("mix64", "mix96", "mix128", "burst", "locked", "recovery", "sustain"):
        for name in "S" if label == "sustain" else "BCQS":
            tags = [name + i + label for i in ("1" if label == "sustain" else "01")]
            runs = [source[t] for t in tags]
            rows = []
            for t in tags:
                r = source[t]
                x = raw[t]["requests"]
                if (
                    len(x) != r["n"]
                    or Counter(row[5] for row in x) != r["codes"]
                    or r["stats"].get("delivered", 0) != r["deliveries"]
                    or r["unacknowledged"]
                ):
                    raise ValueError(t)
                rows.extend(x)
            duration = sum(r["seconds"] for r in runs)
            entry = breakdown(rows, duration)
            if entry["send"]["ok"] != sum(r["deliveries"] for r in runs):
                raise ValueError("missing receipt")
            successes = sum(a["ok"] for a in entry.values())
            entry.update(
                ok_s=round(successes / duration, 2),
                cpu_ms_ok=round(1000 * sum(r["cpu_s"] for r in runs) / successes, 2)
                if successes
                else None,
                peak_mib=max(r["rss_mib"] for r in runs),
                errors=Counter(x[5] for x in rows if x[5] != "200"),
                partial=sum(r["stats"].get("partial", 0) for r in runs),
                route_timeout=sum(r["stats"].get("route_timeout", 0) for r in runs),
            )
            summary.setdefault(label, {})[name] = entry
    return summary


if __name__ == "__main__":
    phases = json.loads((ROOT / "status-factorial.json").read_bytes())["phases"]
    with gzip.open(ROOT / "status-factorial.json.gz") as trace:
        summary = aggregate(phases, json.load(trace))
    (ROOT / "status-factorial-summary.json").write_text(json.dumps(summary, indent=2))
    for label, profiles in summary.items():
        for name, v in profiles.items():
            print(
                label,
                name,
                *[(v[k]["ok"], v[k]["p_ms"][1:2]) for k in ("read", "send")],
                v["ok_s"],
                v["cpu_ms_ok"],
                v["peak_mib"],
                dict(v["errors"]),
                v["route_timeout"],
                v["partial"],
            )
