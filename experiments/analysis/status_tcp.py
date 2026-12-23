"""Loopback connection timing for the status gateway. No external destinations."""

import gzip
import json
import secrets
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Thread
from time import perf_counter as now

from experiments.analysis.status_factorial import breakdown
from experiments.analysis.status_load import ROOT, ROUTES, Probe, initialize, pct, phase


class TCPProbe(Probe):
    def __init__(self, *args, backlog, offload=False, **kwargs):
        self.request_queue_size = backlog
        self.accepted = defaultdict(deque)
        self.reject_ms = []
        self.offload = ThreadPoolExecutor(4) if offload else None
        self.limit = BoundedSemaphore(12)
        super().__init__(*args, **kwargs)

    def get_request(self):
        request, addr = super().get_request()
        self.accepted[addr[1]].append(now())
        return request, addr

    def reject(self, request):
        if self.offload and self.limit.acquire(False):
            self.offload.submit(self.timed_reject, request, True)
        else:
            self.timed_reject(request, False)

    def timed_reject(self, request, release):
        start = now()
        try:
            super().reject(request)
        finally:
            self.reject_ms.append((now() - start) * 1000)
            if release:
                self.limit.release()

    def server_close(self):
        super().server_close()
        if self.offload:
            self.offload.shutdown()


def timing(raw, accepted):
    connect, admit, after = [], [], []
    failures = Counter()
    for row, tcp in sorted(
        zip(raw["requests"], raw["tcp"], strict=True), key=lambda pair: pair[0][3]
    ):
        connected, sent, port = tcp
        if connected is not None:
            connect.append(1000 * (connected - row[3]))
        stamp = (
            accepted[port].popleft()
            if port is not None and accepted.get(port)
            else None
        )
        tcp.append(stamp)
        if stamp is not None:
            admit.append(1000 * (stamp - row[3]))
            if row[5] == "200":
                after.append(1000 * (row[4] - stamp))
        if row[5] not in ("200", "503"):
            failures[
                "connect" if connected is None else "send" if sent is None else "reply"
            ] += 1
        if row[5] in ("200", "503") and stamp is None:
            raise ValueError("missing accept")
    return {
        "connect_ms": pct(connect),
        "accepted_ms": pct(admit),
        "after_accept_ok_ms": pct(after),
        "failures": failures,
    }


def run(tag, backlog, offload, rate, n, kind):
    tokens = tuple(secrets.token_hex(24) for _ in ROUTES)
    raw = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "tcp.db"
        initialize(path, ROUTES)
        with TCPProbe(
            tokens,
            store=path,
            writes=True,
            shadow=True,
            reuse=True,
            split=True,
            backlog=backlog,
            offload=offload,
        ) as server:
            thread = Thread(target=server.serve_forever, args=(0.01,))
            thread.start()
            try:
                r = phase(server, path, tokens, tag, n, rate, kind, raw, trace_tcp=True)
            finally:
                server.shutdown()
                thread.join()
        if (
            r["unacknowledged"]
            or r["deliveries"] != r["stats"].get("delivered", 0)
            or r["stats"].get("shadow_alert")
        ):
            raise ValueError("delivery")
        trace = raw[tag]
        r.update(timing(trace, server.accepted))
        r.update(
            backlog=backlog,
            offload=offload,
            reject_worker_ms=pct(server.reject_ms),
            by_action=breakdown(trace["requests"], r["seconds"]),
        )
        if rate and n >= rate * 60:
            r["minutes"] = [
                breakdown(trace["requests"][i : i + 60 * rate], 60)
                for i in range(0, n, 60 * rate)
            ]
        return r, trace


def main(mode):
    if mode == "burst":
        cases = [
            (f"{name}{i}", 5 if name in "BA" else 128, name in "AS", 0, 96, "mix")
            for i, order in enumerate(("BLAS", "SALB", "ABSL"))
            for name in order
        ]
    elif mode == "long":
        cases = [
            (f"steady{rate}", 128, False, rate, rate * 180, "mix") for rate in (96, 128)
        ]
    elif mode == "ratios":
        cases = [
            (kind, 128, False, 128, 128 * 8, kind)
            for kind in ("heavy_read", "heavy_send")
        ]
    else:
        raise ValueError(mode)
    report = []
    for args in cases:
        r, raw = run(*args)
        report.append(r)
        (ROOT / f"tcp-{mode}.json").write_text(json.dumps(report, indent=2))
        with gzip.open(ROOT / f"tcp-{r['tag']}.json.gz", "wt") as f:
            json.dump(raw, f)


if __name__ == "__main__":
    main(sys.argv[1])
