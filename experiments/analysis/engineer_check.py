"""Базовая инженерная проверка process и HTTP без тяжелых моделей."""

import json
import re
import time
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode

from gateway.core import process
from gateway.web import handler_for

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "pipeline" / "engineer-check-20261216.json"


def allow(_text):
    return {
        "prediction": "non_injection",
        "detector": "horizon",
        "score": 0.1,
        "threshold": 0.5,
    }


def percentiles(samples):
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "median_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
    }


def time_calls(function, text, repeats, allow_error=False):
    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        result = function(text)
        samples.append((time.perf_counter_ns() - started) / 1e6)
        if result["decision"] == "error" and not allow_error:
            raise ValueError(result)
    return percentiles(samples)


def main():
    short = "Замена кабеля завершена в 17:20. Почта ops@example.org."
    long_text = ("Обычный документ без контактов и указаний. " * 3000)[:100_000]
    result = {
        "note": "Замеры с подставным детектором на локальном CPU; задержка моделей не входит.",
        "process": {
            "short": time_calls(lambda text: process(text, allow), short, 1000),
            "long_100k": time_calls(lambda text: process(text, allow), long_text, 50),
            "error": time_calls(lambda text: process(" ", allow), short, 1000, allow_error=True),
        },
    }
    server = HTTPServer(("127.0.0.1", 0), handler_for(allow, "Извлеки время", "Журнал"))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/check"
    try:
        samples = []
        for _ in range(100):
            data = urlencode({"text": short}).encode()
            started = time.perf_counter_ns()
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as response:
                response.read()
            samples.append((time.perf_counter_ns() - started) / 1e6)
        result["http"] = percentiles(samples)
    finally:
        server.shutdown()
        server.server_close()
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
