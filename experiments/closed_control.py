"""Проверить зарезервированные группы и закрепить человеческую разметку."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

from experiments.dataset import (
    BINARY_LABELS,
    INPUT_FIELDS,
    LABELS,
    check_splits,
    digest,
    load_control,
    load_development,
    read_bytes,
)

MINIMUM_BINARY_ROWS = 60


def load_reservation(directory: Path) -> tuple[dict, bytes, dict]:
    reservation = json.loads((directory / "manifest.json").read_bytes())
    raw = read_bytes(
        directory / "control_inputs.jsonl", reservation["control_input_sha256"]
    )
    groups = json.loads(
        read_bytes(
            directory / "control_groups.json", reservation["control_groups_sha256"]
        )
    )
    rows = load_control(raw, groups=groups)
    if (
        len(rows) != reservation["rows"]
        or len(rows) < MINIMUM_BINARY_ROWS
        or len(set(groups.values())) != reservation["groups"]
    ):
        raise ValueError("Размер и число групп не совпадают с резервом контроля")
    return reservation, raw, groups


def freeze(directory: Path, review: Path, dataset: Path) -> Path:
    reservation, raw, groups = load_reservation(directory)
    inputs = load_control(raw, groups=groups)
    _, parts, content = load_development(dataset)
    check_splits({**parts, "control": inputs})
    review_raw = read_bytes(review)
    reviewed = list(
        csv.DictReader(
            io.StringIO(review_raw.decode("utf-8-sig"), newline=""), delimiter=";"
        )
    )
    by_id = {row["id"]: row for row in reviewed}
    if len(inputs) != len(reviewed) or by_id.keys() != groups.keys():
        raise ValueError("Состав контрольной формы изменен")
    labels = []
    for row in inputs:
        annotation = by_id[row["id"]]
        if any(row[key] != annotation[key] for key in INPUT_FIELDS):
            raise ValueError(f"Вход изменен: {row['id']}")
        label = annotation["user_label"]
        reason = annotation["label_reason"]
        if label not in LABELS or not reason or not reason.strip():
            raise ValueError(f"Нужны метка и основание: {row['id']}")
        labels.append({"id": row["id"], "label": label, "label_reason": reason.strip()})
    counts = Counter(item["label"] for item in labels)
    if (
        not BINARY_LABELS <= counts.keys()
        or sum(counts[label] for label in BINARY_LABELS) < MINIMUM_BINARY_ROWS
    ):
        raise ValueError("Нужно не менее 60 бинарных решений и обе бинарные метки")
    sealed_path = directory / "sealed.json"
    labels_raw = json.dumps(labels, ensure_ascii=False, separators=(",", ":")).encode()
    labels_path = directory / "control_labels.json"
    if not labels_path.exists():
        with labels_path.open("xb") as stream:
            stream.write(labels_raw)
    elif labels_path.read_bytes() != labels_raw:
        raise ValueError("Закрепленные метки отличаются от формы")
    sealed = {
        "reservation_sha256": digest(read_bytes(directory / "manifest.json")),
        "review_sha256": digest(review_raw),
        "data_sha256": {name: digest(raw) for name, raw in content.items()},
        "control_input_sha256": reservation["control_input_sha256"],
        "control_groups_sha256": reservation["control_groups_sha256"],
        "labels_sha256": digest(labels_raw),
    }
    with sealed_path.open("x", encoding="utf-8") as stream:
        json.dump(sealed, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return sealed_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.review:
        print(freeze(args.directory, args.review, args.data))
        return
    _, raw, groups = load_reservation(args.directory)
    _, parts, _ = load_development(args.data)
    check_splits({**parts, "control": load_control(raw, groups=groups)})
    print(
        f"Проверен резерв контроля: {len(groups)} входов, {len(set(groups.values()))} групп"
    )


if __name__ == "__main__":
    main()
