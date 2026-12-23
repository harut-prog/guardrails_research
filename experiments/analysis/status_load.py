"""Open-loop localhost benchmark. Client and service use separate processes."""

import ctypes
import gzip
import json
import os
import platform
import secrets
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from multiprocessing import Pipe, Process
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter as now
from time import process_time, sleep

from gateway.status_api import ROUTES, Service
from gateway.status_store import initialize

ROOT = Path("results/pipeline")


def rss():
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("peak", ctypes.c_size_t),
            ("current", ctypes.c_size_t),
            ("rest", ctypes.c_size_t * 6),
        ]

    m = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(m), ctypes.sizeof(m)
    ):
        raise OSError("memory counters")
    return m.current / 2**20


def pct(values):
    import numpy as np

    return (
        [round(float(v), 3) for v in np.percentile(values, [50, 95, 99])]
        if values
        else []
    )


def drive(pipe, port, tokens, count, rate, kind, tag, trace_tcp=False):
    def call(i, due):
        org = i % 2
        action = "read" if kind == "read" or (kind == "mix" and i % 4 < 2) else "send"
        if kind in ("heavy_read", "heavy_send"):
            action = "read" if i % 8 < (6 if kind == "heavy_read" else 2) else "send"
        key = f"{tag}-{i}"
        body = json.dumps({"key": key, "ticket": ROUTES[org][2], "revision": 1})
        connected = sent = local_port = None
        start = now()
        try:
            with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as c:
                if trace_tcp:
                    c.connect()
                    connected = now()
                    local_port = c.sock.getsockname()[1]
                c.request(
                    "POST",
                    "/v1/status/" + action,
                    body,
                    {
                        "Authorization": "Bearer " + tokens[org],
                        "Content-Type": "application/json",
                    },
                )
                sent = now()
                response = c.getresponse()
                data = json.loads(response.read() or b"{}")
                code = str(response.status)
                if code == "200":
                    expected = "sent" if action == "send" else ("pending", "open")[org]
                    if data != {"outcome": "ok", "value": expected}:
                        code = "bad_response"
                elif data:
                    code = data["outcome"]
        except (OSError, HTTPException, ValueError) as exc:
            code = type(exc).__name__
        row = [i, action, due, start, now(), code]
        return (row, [connected, sent, local_port]) if trace_tcp else row

    with ThreadPoolExecutor(48) as pool:
        pipe.send("ready")
        pipe.recv()
        t = now() + 0.05
        jobs = []
        for i in range(count):
            due = t + (i / rate if rate else 0)
            if due > now():
                sleep(max(0, due - now()))
            jobs.append(pool.submit(call, i, due))
        pipe.send([j.result() for j in jobs])


class Probe(Service):
    def __init__(self, *args, **kwargs):
        self.waits = []
        self.peak = 0
        super().__init__(*args, **kwargs)

    def count(self, **values):
        super().count(**values)
        if "wait_us" in values:
            self.waits.append(values["wait_us"] / 1000)
        if values.get("queued") == 1:
            self.peak = max(self.peak, self.snapshot()["queued"])


def audit(rows, letters, tag):
    correct = set()
    actual = set()
    for org, sender, key, rev, recipient, ticket, status in letters:
        i = int(key.split("-")[-1])
        expected, user, resource, to, _ = ROUTES[i % 2]
        if (org, sender, key, rev, recipient, ticket, status) != (
            expected,
            user,
            f"{tag}-{i}",
            1,
            to,
            resource,
            ("pending", "open")[i % 2],
        ):
            raise ValueError("wrong effect")
        actual.add(i)
    for i, action, _, _, _, code in rows:
        if code == "bad_response":
            raise ValueError(code)
        if action == "send" and code == "200":
            correct.add(i)
        elif i in actual and (
            action == "read" or code in ("503", "storage_error", "timeout")
        ):
            raise ValueError("unexpected delivery")
    if correct - actual or len(actual) != len(letters):
        raise ValueError("missing or duplicated")
    return len(actual - correct)


def phase(
    server, path, tokens, tag, count, rate, kind, raw, block=False, *, trace_tcp=False
):
    pipe, other = Pipe()
    client = Process(
        target=drive,
        args=(other, server.server_port, tokens, count, rate, kind, tag, trace_tcp),
    )
    client.start()
    other.close()
    if pipe.recv() != "ready":
        raise RuntimeError("client start")
    start = server.snapshot()
    server.waits.clear()
    server.peak = 0
    with closing(sqlite3.connect(path)) as db:
        if block:
            db.execute("BEGIN IMMEDIATE")
        cpu = process_time()
        memory = [rss()]
        pipe.send(True)
        while not pipe.poll(0.025):
            memory.append(rss())
        rows = pipe.recv()
        if trace_tcp:
            rows, tcp = map(list, zip(*rows, strict=True))
        if block:
            db.rollback()
        limit = now() + 6
        while (
            server.snapshot().get("completed", 0) < start.get("completed", 0) + count
            and now() < limit
        ):
            if now() - max(x[4] for x in rows) > 0.3 and not server.snapshot().get(
                "active"
            ):
                break
            sleep(0.005)
        cpu = process_time() - cpu
        memory.append(rss())
        letters = db.execute(
            "SELECT * FROM mail WHERE key GLOB ?", (tag + "-*",)
        ).fetchall()
    client.join()
    pipe.close()
    stats = Counter(server.snapshot()) - Counter(start)
    ok = [x for x in rows if x[5] == "200"]
    duration = max(max(x[4] for x in rows) - rows[0][2], count / rate if rate else 0)
    out = {
        "tag": tag,
        "kind": kind,
        "rate": rate,
        "n": count,
        "seconds": round(duration, 4),
        "codes": Counter(x[5] for x in rows),
        "goodput": round(len(ok) / duration, 2),
        "client_ms": pct([(x[4] - x[3]) * 1000 for x in ok]),
        "total_ms": pct([(x[4] - x[2]) * 1000 for x in ok]),
        "late_ms": pct([(x[3] - x[2]) * 1000 for x in rows]),
        "queue_ms": pct(server.waits),
        "rejected_ms": pct([(x[4] - x[3]) * 1000 for x in rows if x[5] != "200"]),
        "peak_queue": server.peak,
        "stats": stats,
        "cpu_s": round(cpu, 4),
        "rss_mib": round(max(memory), 2),
        "deliveries": len(letters),
        "unacknowledged": audit(rows, letters, tag),
    }
    raw[tag] = {"requests": rows, "queue_ms": server.waits.copy()}
    if trace_tcp:
        raw[tag]["tcp"] = tcp
    print(tag, out["codes"], out["goodput"], out["total_ms"], flush=True)
    return out


def main():
    tokens = tuple(secrets.token_hex(24) for _ in ROUTES)
    report = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "logical": os.cpu_count(),
        "phases": [],
    }
    raw = {}
    with TemporaryDirectory() as temp:
        path = Path(temp) / "load.db"
        initialize(path, ROUTES)
        with Probe(tokens, store=path, writes=True, shadow=True) as server:
            thread = Thread(target=server.serve_forever, args=(0.01,))
            thread.start()

            def run(tag, n, rate, kind="mix", block=False):
                report["phases"].append(
                    phase(server, path, tokens, tag, n, rate, kind, raw, block)
                )
                (ROOT / "status-load.json").write_text(json.dumps(report, indent=2))

            try:
                for rate in [1, 4, 8, 32, 64, 96, 128, 160, 256, 512]:
                    run(f"mix{rate}", rate * 4, rate)
                for rate, kinds in [(64, ["read", "send"]), (256, ["send", "read"])]:
                    for kind in kinds:
                        run(kind + str(rate), rate * 3, rate, kind)
                run("burst", 96, 0, "send")
                run("locked", 36, 60, "send", True)
                run("recovery", 40, 20, "send")
                run("sustain", 3840, 64)
                run("warm96", 384, 96)
                run("warm128", 512, 128)
            finally:
                server.shutdown()
                thread.join()
                with gzip.open(ROOT / "status-load-traces.json.gz", "wt") as f:
                    json.dump(raw, f)


if __name__ == "__main__":
    main()
