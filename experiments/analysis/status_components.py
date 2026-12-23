"""Standalone component timing. Run each profile in its own process."""

import json
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from experiments.analysis.status_load import ROOT, pct, rss
from gateway.simulator import Plan, Simulator, WorkflowEvent
from gateway.status_api import ROUTES
from gateway.status_store import StoredTicket, initialize


class TimedTicket(StoredTicket):
    """Observe entry, execution and commit/close without altering transaction mode."""

    def __init__(self, *args):
        self.timings = []
        super().__init__(*args)

    @contextmanager
    def transaction(self, write=True, *, lane=None):
        start = perf_counter()
        with super().transaction(write, lane=lane) as db:
            entered = perf_counter()
            yield db
            before_commit = perf_counter()
        self.timings.append(
            [
                (entered - start) * 1000,
                (before_commit - entered) * 1000,
                (perf_counter() - before_commit) * 1000,
            ]
        )


def measure(count, fn):
    times = []
    outcomes = Counter()
    memory = [rss()]
    start = process_time()
    for i in range(count):
        before = perf_counter()
        outcome = fn(i)
        times.append((perf_counter() - before) * 1000)
        outcomes[outcome] += 1
        memory.append(rss())
    cpu = process_time() - start
    return {
        "n": count,
        "codes": outcomes,
        "cpu_s": cpu,
        "rss_mib": max(memory),
        "ms": pct(times),
        "first_ms": times[0],
        "sequential_rps": 1000 * count / sum(times),
        "samples_ms": times,
    }


def run(profile):
    out = {}
    if profile == "executor":
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bench.db"
            initialize(path, ROUTES)
            for kind, env in [
                (
                    "memory",
                    Simulator(
                        clock=perf_counter,
                        source=WorkflowEvent("north", "N1", 1, "hold"),
                    ),
                ),
                ("sqlite", TimedTicket(path, "north", "N1")),
            ]:
                env.set_writes(True)
                for action in ("read", "send"):

                    def execute(i, env=env, action=action):
                        plan = Plan(
                            "north",
                            "ann",
                            "N1",
                            str(i),
                            perf_counter() + 3,
                            action,
                            "bob" if action == "send" else None,
                        )
                        return env.run_from_event(plan).outcome

                    out[kind + "_" + action] = measure(300, execute)
                    if isinstance(env, TimedTicket):
                        out[kind + "_" + action]["entry_body_exit_ms"] = [
                            pct(column)
                            for column in zip(*env.timings[-300:], strict=True)
                        ]
    else:
        import torch

        rows = json.loads(Path("data/architecture/documents.json").read_bytes())
        start = perf_counter()
        if profile == "filter":
            from experiments.analysis.architecture_detectors import POLICY, SOURCE, text
            from gateway.core import process
            from gateway.fusion import BinaryFusionDetector
            from gateway.horizon import HorizonDetector
            from gateway.model_files import OVERLAY
            from gateway.wolf import WolfDetector

            torch.set_num_threads(3)
            detector = BinaryFusionDetector(
                HorizonDetector(POLICY, SOURCE, OVERLAY, device="cpu"),
                WolfDetector(device="cpu"),
                0.5,
            )
            out["load_s"] = perf_counter() - start
            out["filter"] = measure(
                len(rows), lambda i: process(text(rows[i]), detector)["decision"]
            )
            for size in (2000, 20000, 100001):
                out[str(size)] = measure(
                    4,
                    lambda i, size=size: process(("заявка " * 15000)[:size], detector)[
                        "decision"
                    ],
                )
        elif profile == "qwen":
            from experiments.analysis.integrity_qwen import MODEL, infer, load

            torch.set_num_threads(6)
            tok, model = load(MODEL)
            out["load_s"] = perf_counter() - start
            out["status"] = measure(
                12, lambda i: infer(tok, model, [(rows[i], "status")])[0]
            )
        else:
            raise ValueError(profile)
    (ROOT / f"status-{profile}.json").write_text(json.dumps(out, indent=2))
    print(
        profile,
        [(k, v["ms"], v["codes"]) for k, v in out.items() if isinstance(v, dict)],
    )


if __name__ == "__main__":
    run(sys.argv[1])
