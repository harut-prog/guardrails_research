"""Fixed-rate detector load and saturated replay. Run in a dedicated process."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import BoundedSemaphore
from time import perf_counter, sleep
from unittest.mock import patch

import torch

from experiments.analysis import action_panel as ap
from experiments.analysis import contract_replay as cr
from gateway import shadow
from gateway.fusion import BinaryFusionDetector
from gateway.task_contract import TaskContract


def run(rows, base, configs, capacity, models=None):
    def call(row):
        scores = base[row["id"]]["scores"]
        if models:
            h, w = models
            h = copy(h)
            h.system_policy = row["system_policy"]
            h.input_source = row["input_source"]
        else:
            h, w = cr.Probe(row, scores["horizon"]), cr.Probe(row, scores["wolf_small"])
        detector = BinaryFusionDetector(h, w, 0.5)
        start = perf_counter()
        live = shadow.process(row["input_text"], detector)
        mid = perf_counter()
        if live["decision"] != base[row["id"]]["decision"]:
            raise ValueError((row["id"], live["decision"]))
        if live["decision"] == "block":
            return "skipped", 0, 0
        obs = shadow.observe(row["input_text"], detector, configs[row["system_policy"]])
        end = perf_counter()
        return obs.status, (end - mid) * 1000, (end - start) * 1000

    with (
        patch.object(shadow, "_SLOT", BoundedSemaphore(capacity)),
        ThreadPoolExecutor(4) as callers,
    ):
        futures = []
        start = perf_counter()
        for i, row in enumerate(rows):
            if models:
                sleep(max(0, start + i / 8 - perf_counter()))
            futures.append(callers.submit(call, row))
        results = [f.result() for f in futures]
        rate = len(rows) / (perf_counter() - start)
    passed = [
        x
        for x in results
        if x[0]
        not in {"skipped", "busy", "error", "timeout", "contract_mismatch", "invalid"}
    ]

    def p95(col):
        return (
            sorted(x[col] for x in passed)[(95 * len(passed) - 1) // 100]
            if passed
            else None
        )

    return {
        "status": Counter(x[0] for x in results),
        "completed": len(passed),
        "shadow_p95_ms": p95(1),
        "service_p95_ms": p95(2),
        "throughput": rate,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = cr.panel.DATA
    rows = cr.a.read_jsonl(folder / "inputs.jsonl")
    configs = {
        p: TaskContract(policy=p, **v)
        for p, v in cr.a.read(folder / "contracts.json").items()
    }
    base = cr.a.read(cr.panel.OUT)
    report = {"cached": {k: run(rows * 5, base, configs, k) for k in (1, 4)}}
    models = (
        ap.HorizonDetector.from_archive(ap.ARCHIVE, "init", "init", threshold=0.5),
        ap.WolfDetector(),
    )
    run(rows[:4], base, configs, 4, models)
    report["live"] = {k: run(rows[:32], base, configs, k, models) for k in (1, 4)}
    print(report)
    (cr.a.ROOT / "effect-load.json").write_text(json.dumps(report, indent=2))
