"""Экспорт подтвержденных случаев очереди с ручными группами в JSONL."""

import argparse
import json
from pathlib import Path

from gateway.review_queue import ReviewQueue


def export_reviews(db_path, groups_path, output_path):
    if not Path(db_path).is_file():
        raise FileNotFoundError(db_path)
    groups = json.loads(Path(groups_path).read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or not groups:
        raise ValueError("group map must be a nonempty JSON object")
    if any(not isinstance(key, str) or not isinstance(value, str) or not value.strip()
           for key, value in groups.items()):
        raise ValueError("group map must contain nonempty string IDs and groups")
    rows = {row["id"]: row for row in ReviewQueue(db_path).resolved()}
    missing = groups.keys() - rows.keys()
    if missing:
        raise ValueError(f"unknown, unresolved or expired IDs: {', '.join(sorted(missing))}")
    records = []
    for review_id in sorted(groups):
        row = rows[review_id]
        records.append({
            "id": review_id,
            "group": groups[review_id].strip(),
            "label": row["label"],
            "system_policy": row["system_policy"],
            "input_source": row["input_source"],
            "input_text": row["input_text"],
            "origin": "local_review_queue",
            "created_at": row["created_at"],
            "resolved_at": row["resolved_at"],
            "profile": row["profile"],
            "reason": row["reason"],
            "horizon_score": row["horizon_score"],
            "wolf_score": row["wolf_score"],
        })
    with Path(output_path).open("x", encoding="utf-8", newline="\n") as output:
        output.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True,
                        help="JSON object: review ID -> manually assigned related-example group")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"exported={export_reviews(args.db, args.groups, args.output)}")


if __name__ == "__main__":
    main()
