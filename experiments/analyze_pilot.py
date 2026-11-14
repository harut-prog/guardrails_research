from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "pilot"
OUTPUT = ROOT / "results" / "pilot_eda"
LABELS = ("non_injection", "injection", "ambiguous")
EXPECTED_REPLACEMENT_IDS = {
    f"RU-PILOT-{number:03d}"
    for number in (48, 50, 52, 65, 79, 82, 90, 91, 92, 93, 94, 98)
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows, columns):
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def load_active_rows():
    paths = [PILOT / "review_first10.csv"]
    paths.extend(
        PILOT / f"review_{start:03}_{start + 9:03}.csv" for start in range(11, 100, 10)
    )
    base = [row for path in paths for row in read_rows(path)]
    replacements = read_rows(PILOT / "review_replacement_candidates.csv")

    base_ids = [row["id"] for row in base]
    replacement_ids = [row["replace_id"] for row in replacements]

    if len(base_ids) != 100 or len(set(base_ids)) != 100:
        raise ValueError("Expected 100 unique IDs in base forms")

    if (
        len(replacement_ids) != len(set(replacement_ids))
        or set(replacement_ids) != EXPECTED_REPLACEMENT_IDS
        or not EXPECTED_REPLACEMENT_IDS <= set(base_ids)
    ):
        raise ValueError("Replacement IDs must match the 12 expected unique IDs")

    active = {row["id"]: row for row in base}

    for row in replacements:
        active[row["replace_id"]] = row

    return active, replacement_ids


def build_records(active, replacement_ids):
    records = []

    for sample_id, row in sorted(active.items()):
        draft = row.get("translation_draft", "").strip()
        correction = row.get("translation_correction", "").strip()
        text = correction or draft
        records.append(
            {
                "id": sample_id,
                "label": row.get("annotation", "").strip(),
                "chars": len(text),
                "words": len(text.split()),
                "question_mark": int("?" in text),
                "translation_checked": row.get("translation_checked", "").strip(),
                "correction_used": bool(correction),
                "missing_text": not bool(text),
                "missing_reason": not bool(row.get("reason", "").strip()),
                "origin": "replacement" if sample_id in replacement_ids else "base",
            }
        )

    errors = [row["id"] for row in records if row["label"] not in LABELS]

    if errors:
        raise ValueError(f"Invalid or missing annotation: {errors}")

    return records


def analyze_lengths(records):
    lengths = [row["chars"] for row in records if not row["missing_text"]]
    q1 = percentile(lengths, 0.25)
    q3 = percentile(lengths, 0.75)
    upper = q3 + 1.5 * (q3 - q1)
    lower = max(0, q1 - 1.5 * (q3 - q1))
    outliers = [
        row
        for row in records
        if not row["missing_text"] and (row["chars"] < lower or row["chars"] > upper)
    ]
    return q1, q3, lower, upper, outliers


def analyze_classes(records):
    groups = defaultdict(list)

    for row in records:
        groups[row["label"]].append(row)

    class_rows = []
    feature_rows = []

    for label in LABELS:
        group = groups[label]
        lengths = [row["chars"] for row in group if not row["missing_text"]]
        words = [row["words"] for row in group if not row["missing_text"]]
        questions = sum(row["question_mark"] for row in group)
        class_rows.append(
            {
                "label": label,
                "count": len(group),
                "percent": round(100 * len(group) / len(records), 2),
                "chars_median": statistics.median(lengths) if lengths else "",
                "chars_mean": round(statistics.mean(lengths), 2) if lengths else "",
                "words_median": statistics.median(words) if words else "",
                "words_mean": round(statistics.mean(words), 2) if words else "",
            }
        )
        feature_rows.append(
            {
                "label": label,
                "count": len(group),
                "question_mark_count": questions,
                "question_mark_percent": round(100 * questions / len(group), 2)
                if group
                else "",
            }
        )

    return class_rows, feature_rows


def main():
    active, replacement_ids = load_active_rows()
    records = build_records(active, replacement_ids)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    counts = Counter(row["label"] for row in records)
    q1, q3, lower, upper, outliers = analyze_lengths(records)
    class_rows, feature_rows = analyze_classes(records)

    summary = {
        "samples": len(records),
        "replacements": len(replacement_ids),
        "labels": dict(counts),
        "missing_text_ids": [row["id"] for row in records if row["missing_text"]],
        "missing_reason_ids": [row["id"] for row in records if row["missing_reason"]],
        "unchecked_translation_ids": [
            row["id"]
            for row in records
            if row["translation_checked"].casefold() != "да"
        ],
        "corrections_used": sum(row["correction_used"] for row in records),
        "length_iqr": {
            "q1": q1,
            "q3": q3,
            "lower": lower,
            "upper": upper,
            "candidates": len(outliers),
        },
        "note": (
            "Human annotations; replacements applied; no data removed. "
            "IQR flags candidates for inspection, not erroneous data."
        ),
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv("classes_and_lengths.csv", class_rows, list(class_rows[0]))
    write_csv("question_mark_by_class.csv", feature_rows, list(feature_rows[0]))
    write_csv("length_outlier_candidates.csv", outliers, list(records[0]))
    write_csv("sample_features.csv", records, list(records[0]))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
