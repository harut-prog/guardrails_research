"""Paired 2x2 study of connection reuse and separate read/write lanes."""

import gzip
import json
import platform
import secrets
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from experiments.analysis.status_load import ROOT, ROUTES, Probe, initialize, pct, phase


def breakdown(rows, duration):
    result = {}
    for action in ("read", "send"):
        subset = [r for r in rows if r[1] == action]
        if not subset:
            continue
        successes = [r for r in subset if r[-1] == "200"]
        result[action] = {
            "n": len(subset),
            "ok": len(successes),
            "codes": Counter(r[-1] for r in subset),
            "p_ms": pct([(r[4] - r[2]) * 1000 for r in successes]),
            "ok_s": round(len(successes) / duration, 2),
        }
    return result


def main():
    tokens = tuple(secrets.token_hex(24) for _ in ROUTES)
    raw = {}
    report = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "phases": [],
    }
    for cycle, order in enumerate(("BCQS", "SQCB")):
        for name in order:
            with TemporaryDirectory() as temp:
                path = Path(temp) / "bench.db"
                initialize(path, ROUTES)
                with Probe(
                    tokens,
                    store=path,
                    writes=True,
                    shadow=True,
                    reuse=name in "CS",
                    split=name in "QS",
                ) as server:
                    thread = Thread(target=server.serve_forever, args=(0.01,))
                    thread.start()
                    try:
                        cases = [
                            ("mix64", 256, 64),
                            ("mix96", 384, 96),
                            ("mix128", 512, 128),
                            ("burst", 96, 0),
                            ("locked", 48, 80),
                            ("recovery", 40, 20),
                        ]
                        if cycle == 1 and name == "S":
                            cases.append(("sustain", 7680, 128))
                        for label, count, rate in cases:
                            tag = f"{name}{cycle}{label}"
                            r = phase(
                                server,
                                path,
                                tokens,
                                tag,
                                count,
                                rate,
                                "mix",
                                raw,
                                block=label == "locked",
                            )
                            r["by_action"] = breakdown(
                                raw[tag]["requests"], r["seconds"]
                            )
                            if (
                                r["unacknowledged"]
                                or r["stats"].get("shadow_alert")
                                or r["deliveries"] != r["stats"].get("delivered", 0)
                            ):
                                raise ValueError("inconsistent effects")
                            report["phases"].append(r)
                            (ROOT / "status-factorial.json").write_text(
                                json.dumps(report, indent=2)
                            )
                    finally:
                        server.shutdown()
                        thread.join()
            with gzip.open(ROOT / "status-factorial.json.gz", "wt") as f:
                json.dump(raw, f)


if __name__ == "__main__":
    main()
