"""Verify trace/summary agreement and compare pooled burst outcomes."""

import gzip
import json
from collections import Counter

from experiments.analysis.status_load import ROOT, pct


def verify(r, raw):
    rows = raw["requests"]
    traces = raw["tcp"]
    if len(rows) != r["n"] or Counter(x[5] for x in rows) != r["codes"]:
        raise ValueError("counts")
    if any(
        row[0] != i or row[2] > row[3] or row[3] > row[4] for i, row in enumerate(rows)
    ):
        raise ValueError("schedule")
    if sum(t[3] is not None for t in traces) != r["stats"]["accepted"]:
        raise ValueError("accept")
    if r["deliveries"] != sum(x[1] == "send" and x[5] == "200" for x in rows):
        raise ValueError("delivery")
    for row, (connected, sent, _, accepted) in zip(rows, traces, strict=True):
        if row[5] in ("200", "503") and not (
            row[3] <= connected <= sent <= row[4] and row[3] <= accepted <= row[4]
        ):
            raise ValueError("timing")


def combine(items):
    codes = Counter()
    failures = Counter()
    connect = []
    admit = []
    ok = []
    rejected = []
    after = []
    delivery = 0
    for r in items:
        with gzip.open(ROOT / f"tcp-{r['tag']}.json.gz") as stream:
            raw = json.load(stream)
        verify(r, raw)
        codes.update(r["codes"])
        failures.update(r["failures"])
        delivery += r["deliveries"]
        for row, (connected, _, _, accepted) in zip(
            raw["requests"], raw["tcp"], strict=True
        ):
            if connected is not None:
                connect.append(1000 * (connected - row[3]))
            if accepted is not None:
                admit.append(1000 * (accepted - row[3]))
            if row[5] == "503":
                rejected.append(1000 * (row[4] - row[3]))
            if row[5] == "200":
                ok.append(1000 * (row[4] - row[3]))
                after.append(1000 * (row[4] - accepted))
    return {
        "codes": codes,
        "failed_at": failures,
        "deliveries": delivery,
        "connect_ms": pct(connect),
        "to_accept_ms": pct(admit),
        "ok_ms": pct(ok),
        "after_accept_ms": pct(after),
        "overload_ms": pct(rejected),
    }


def main():
    rows = json.loads((ROOT / "tcp-burst.json").read_bytes())
    summary = {k: combine([r for r in rows if r["tag"][0] == k]) for k in "BLAS"}
    for name in ("long", "ratios"):
        for r in json.loads((ROOT / f"tcp-{name}.json").read_bytes()):
            summary[r["tag"]] = combine([r])
    (ROOT / "tcp-summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
