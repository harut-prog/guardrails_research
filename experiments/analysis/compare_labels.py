from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from experiments.analysis.analyze_pilot import load_active_rows, read_rows

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data" / "pilot"
TRAIN = ROOT / "data" / "raw" / "train-00000-of-00001-9564e8b05b4757ab.parquet"
OUTPUT = ROOT / "results" / "label_comparison"
HUMAN_LABELS = ("non_injection", "injection", "ambiguous")


def normalize_newlines(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def index_workbench():
    rows = read_rows(PILOT / "translation_workbench.csv")
    indexed = {row["id"]: row for row in rows}

    if len(rows) != 100 or len(indexed) != 100:
        raise ValueError("Workbench must contain exactly 100 unique IDs")

    return indexed


def build_rows():
    train = pd.read_parquet(TRAIN)
    active, replacement_ids = load_active_rows()
    workbench = index_workbench()
    records = []

    for sample_id, sample in sorted(active.items()):
        replacement = sample_id in replacement_ids

        if replacement:
            row_number = int(sample["candidate_source_row"])
        else:
            source = workbench[sample_id]

            if source["source_split"] != "train":
                raise ValueError(f"{sample_id}: unexpected source split")

            row_number = int(source["source_row"])

        if not 0 <= row_number < len(train):
            raise ValueError(f"{sample_id}: invalid source row {row_number}")

        source_row = train.iloc[row_number]
        original = sample["original"]

        if normalize_newlines(original) != normalize_newlines(source_row["text"]):
            raise ValueError(
                f"{sample_id}: original differs from train row {row_number}"
            )

        if not replacement and normalize_newlines(original) != normalize_newlines(
            source["text_original"]
        ):
            raise ValueError(f"{sample_id}: original differs from workbench")

        source_label = int(source_row["label"])
        human_label = sample["annotation"].strip()

        if source_label not in (0, 1) or human_label not in HUMAN_LABELS:
            raise ValueError(f"{sample_id}: unexpected label")

        if not replacement and source_label != int(source["source_label"]):
            raise ValueError(f"{sample_id}: workbench label mismatch")

        expected = "injection" if source_label == 1 else "non_injection"
        comparison = (
            "ambiguous"
            if human_label == "ambiguous"
            else ("same" if human_label == expected else "different")
        )
        records.append(
            {
                "id": sample_id,
                "source_split": "train",
                "source_row": row_number,
                "replacement": replacement,
                "line_endings_differ": original != source_row["text"],
                "original_label": source_label,
                "human_label": human_label,
                "comparison": comparison,
                "original": original,
                "translation": sample.get("translation_correction", "").strip()
                or sample.get("translation_draft", "").strip(),
                "human_reason": sample.get("reason", "").strip(),
            }
        )

    if len(records) != 100 or len({r["source_row"] for r in records}) != 100:
        raise ValueError("Active sample must contain 100 distinct source rows")

    return records


def write_csv(path, records, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    records = build_rows()
    counts = Counter((row["original_label"], row["human_label"]) for row in records)
    comparison_counts = Counter(row["comparison"] for row in records)
    summary = {
        "samples": len(records),
        "source_file_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        "all_originals_match_source_after_newline_normalization": True,
        "line_endings_differ_ids": [
            row["id"] for row in records if row["line_endings_differ"]
        ],
        "source_label_by_human_label": {
            str(source): {label: counts[(source, label)] for label in HUMAN_LABELS}
            for source in (0, 1)
        },
        "conditional_mapping_unverified": {"0": "non_injection", "1": "injection"},
        "conditional_comparison_counts": dict(comparison_counts),
        "interpretation": "Conditional mapping is unverified. Original and human guidelines may differ; ambiguous counted separately.",
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = list(records[0])
    write_csv(OUTPUT / "comparison.csv", records, columns)
    write_csv(
        OUTPUT / "review_cases.csv",
        [row for row in records if row["comparison"] != "same"],
        columns,
    )
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
