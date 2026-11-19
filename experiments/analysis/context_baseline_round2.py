"""Запустить неизменённый lexical-v1 на второй размеченной партии."""

import hashlib
import json
from pathlib import Path

import experiments.context_baseline as baseline


def main():
    root = Path(__file__).resolve().parents[2]
    baseline.REVIEW = root / "data" / "context_pilot" / "review_round2.csv"
    baseline.OUTPUT = root / "results" / "context_baseline_round2"

    # Сначала предсказываем только по тексту, затем вычисляем метрики.
    baseline.predict()
    manifest_path = baseline.OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["scope"] = (
        "Second development batch; scenarios created with baseline rules known."
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    baseline.evaluate()


if __name__ == "__main__":
    main()
