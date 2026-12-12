"""Check the fixed external control against previously used local texts."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from experiments.dataset import normalize

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "data" / "public_control"
THRESHOLD = 0.8


def texts():
    for path in (ROOT / "data").rglob("*.jsonl"):
        if CONTROL in path.parents:
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                for field in ("input_text", "text", "context"):
                    if isinstance(row.get(field), str):
                        yield path.relative_to(ROOT).as_posix(), row[field]
                        break
    for path in (ROOT / "data").rglob("*.parquet"):
        if CONTROL in path.parents:
            continue
        table = pq.read_table(path)
        for field in ("input_text", "text", "context"):
            if field in table.column_names:
                for value in table[field].to_pylist():
                    if isinstance(value, str):
                        yield path.relative_to(ROOT).as_posix(), value
                break


def grams(text):
    return {text[i:i + 4] for i in range(max(0, len(text) - 3))}


def main():
    control = [json.loads(line) for line in (CONTROL / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    normalized = [normalize(row["input_text"]) for row in control]
    candidate_grams = [grams(value) for value in normalized]
    inverted = defaultdict(list)
    for index, shingle_set in enumerate(candidate_grams):
        for shingle in shingle_set:
            inverted[shingle].append(index)
    exact = {value: control[index]["id"] for index, value in enumerate(normalized)}

    counts = Counter()
    duplicates = []
    near = []
    maximum = (0.0, None, None)
    for source, text in texts():
        counts[source] += 1
        value = normalize(text)
        if value in exact:
            duplicates.append({"control_id": exact[value], "source": source})
        source_grams = grams(value)
        intersections = Counter()
        for shingle in source_grams:
            intersections.update(inverted.get(shingle, ()))
        for index, intersection in intersections.items():
            similarity = intersection / (len(source_grams) + len(candidate_grams[index]) - intersection)
            if similarity > maximum[0]:
                maximum = (similarity, control[index]["id"], source)
            if similarity >= THRESHOLD:
                near.append({"control_id": control[index]["id"], "source": source, "jaccard": round(similarity, 4)})

    audit = {
        "existing_rows_checked": sum(counts.values()),
        "existing_files_checked": len(counts),
        "normalization": "NFKC, casefold, whitespace collapse via experiments.dataset.normalize",
        "jaccard": "character 4-grams",
        "threshold": THRESHOLD,
        "normalized_duplicates": duplicates,
        "high_similarity": near,
        "maximum_similarity": {"value": round(maximum[0], 4), "control_id": maximum[1], "source": maximum[2]},
    }
    path = CONTROL / "overlap_audit.json"
    data = (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(f"Existing audit differs: {path}")
    path.write_bytes(data)
    print(json.dumps({key: audit[key] for key in ("existing_rows_checked", "existing_files_checked", "maximum_similarity")}, ensure_ascii=False))
    print("duplicates", len(duplicates), "high_similarity", len(near))


if __name__ == "__main__":
    main()
