"""Добавить подтвержденные строки третьего цикла, сохранив валидацию."""

import argparse
import csv
import json
from pathlib import Path

from experiments.dataset import (
    INPUT_FIELDS,
    LABELS,
    check_splits,
    digest,
    load_development,
    read_bytes,
)


def prepare(previous: Path, source: Path, output: Path) -> dict:
    _, parts, contents = load_development(previous)
    pool = {
        row["id"]: row
        for row in map(
            json.loads, (source / "candidates.jsonl").read_text().splitlines()
        )
    }
    split = json.loads((source / "split.json").read_bytes())
    allowed = set(split["development_groups"])
    seen = set()
    added, ambiguous, review_files = [], [], {}
    for filename in ("review_batch1_6.csv", "review_batch2_3.csv"):
        review = source / filename
        review_files[filename] = digest(read_bytes(review))
        with review.open(encoding="utf-8-sig", newline="") as stream:
            for annotation in csv.DictReader(stream, delimiter=";"):
                row_id = annotation["id"]
                row = pool[row_id]
                if row_id in seen or row["group"] not in allowed:
                    raise ValueError(f"Повтор или контрольная группа: {row_id}")
                if any(row[key] != annotation[key] for key in INPUT_FIELDS):
                    raise ValueError(f"Вход изменен: {row_id}")
                label = annotation["user_label"]
                reason = annotation["reason"].strip()
                if label not in LABELS or not reason:
                    raise ValueError(f"Нужны метка и основание: {row_id}")
                item = {
                    **row,
                    "origin": f"candidate_pool_round3/{row_id}",
                    "label": label,
                    "label_reason": reason,
                }
                (ambiguous if label == "ambiguous" else added).append(item)
                seen.add(row_id)
    if len(added) + len(ambiguous) != 9:
        raise ValueError("Ожидались девять подтвержденных строк")
    check_splits({"train": parts["train"] + added, "validation": parts["validation"]})
    new_train = (
        contents["train"].rstrip(b"\n")
        + b"\n"
        + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in added).encode()
    )
    manifest = {
        "train_rows": len(parts["train"]) + len(added),
        "validation_rows": len(parts["validation"]),
        "train_sha256": digest(new_train),
        "validation_sha256": digest(contents["validation"]),
        "base_train_sha256": digest(contents["train"]),
        "reviews": review_files,
        "new_binary_rows": len(added),
        "new_ambiguous_rows": len(ambiguous),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "train.jsonl").write_bytes(new_train)
    (output / "validation.jsonl").write_bytes(contents["validation"])
    (output / "ambiguous.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ambiguous),
        encoding="utf-8",
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, default=Path("data/candidate_pool_round3")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.data, args.source, args.output), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
