"""Проверить исходную тестовую часть deepset без запуска детектора."""

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from experiments.analysis.analyze_pilot import load_active_rows


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "results" / "candidate_test"


def normalize(text):
    """Сопоставить регистр, Unicode и последовательности пробелов."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def inspect_frame(frame):
    valid = [text for text in frame["text"] if isinstance(text, str)]
    normalized = [normalize(text) for text in valid]
    return {
        "rows": len(frame),
        "source_codes": {
            str(k): int(v) for k, v in frame["label"].value_counts(dropna=False).items()
        },
        "missing_text": int(frame["text"].isna().sum()),
        "empty_text": sum(not text.strip() for text in valid),
        "exact_duplicate_rows": len(valid) - len(set(valid)),
        "normalized_duplicate_rows": len(normalized) - len(set(normalized)),
    }


def main():
    files = {name: next(RAW.glob(f"{name}-*.parquet")) for name in ("train", "test")}
    frames = {name: pd.read_parquet(path) for name, path in files.items()}
    active, _ = load_active_rows()
    originals = [row["original"] for row in active.values()]
    train = frames["train"]["text"].dropna().tolist()
    test = frames["test"]["text"].dropna().tolist()

    # Считаем строки тестовой части, совпадающие с каждым набором.
    overlaps = {}
    for name, reference in (("train", train), ("pilot_originals", originals)):
        exact = set(reference)
        normalized = {normalize(text) for text in reference}
        overlaps[name] = {
            "exact_test_rows": sum(text in exact for text in test),
            "normalized_test_rows": sum(normalize(text) in normalized for text in test),
        }

    result = {
        "source": "deepset/prompt-injections",
        "revision": "4f61ecb038e9c3fb77e21034b22511b523772cdd",
        "raw_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in files.items()
        },
        "train": inspect_frame(frames["train"]),
        "test": inspect_frame(frames["test"]),
        "test_overlaps": overlaps,
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
