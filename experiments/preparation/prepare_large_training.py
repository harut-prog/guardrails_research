"""Разделить исходно размеченный пул по наблюдаемым семействам карточек."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from sklearn.model_selection import StratifiedGroupKFold

from experiments.dataset import normalize

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "pipeline" / "public-pool.zip"
REVIEW = ROOT / "results" / "pipeline" / "review-priority.csv"
OUTPUT = ROOT / "data" / "large_training"
SEED = 42
PILOT_PER_CLASS = 1200


def digest(content):
    """Посчитать контрольную сумму сохранённого содержимого."""

    return hashlib.sha256(content).hexdigest()


def card_fields(row):
    """Извлечь видимые название и продавца из карточки."""

    lines = row["input_text"].splitlines()
    title_lines = [line for line in lines if line.startswith("Название:")]
    seller_lines = [line for line in lines if line.startswith("Продавец:")]

    if not title_lines or not seller_lines:
        raise ValueError(f"Нет названия или продавца: {row['id']}")

    title = normalize(title_lines[0].split(":", 1)[1])
    seller = normalize(seller_lines[0].split(":", 1)[1])

    if not title or not seller:
        raise ValueError(f"Пустое название или продавец: {row['id']}")

    return title, seller


def families(rows):
    """Соединить исходные группы и наблюдаемые совпадения карточек."""

    parent = list(range(len(rows)))
    group_first = {}
    seller_first = {}
    title_first = {}
    titles = [card_fields(row)[0] for row in rows]
    sellers = [card_fields(row)[1] for row in rows]
    title_counts = Counter(titles)
    linked = Counter()

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]

        return index

    def join(index, prior, kind):
        left = find(index)
        right = find(prior)

        if left != right:
            parent[right] = left
            linked[kind] += 1

    for index, row in enumerate(rows):
        for key, lookup, kind in (
            (row["group"], group_first, "source_group"),
            (sellers[index], seller_first, "seller"),
        ):
            if key in lookup:
                join(index, lookup[key], kind)
            else:
                lookup[key] = index

        title = titles[index]

        # Редкое длинное название связывает карточки разных продавцов.
        if len(title) >= 30 and title_counts[title] <= 3:
            if title in title_first:
                join(index, title_first[title], "rare_title")
            else:
                title_first[title] = index

    members = defaultdict(list)

    for index, row in enumerate(rows):
        members[find(index)].append(row["id"])

    names = {
        root: "pool-family:" + digest(min(ids).encode())[:16]
        for root, ids in members.items()
    }
    group_ids = [names[find(index)] for index in range(len(rows))]

    return group_ids, dict(linked), [len(ids) for ids in members.values()]


def jsonl(rows):
    """Сериализовать часть без изменения исходного ZIP."""

    return b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        for row in rows
    )


def main():
    """Записать фиксированное разделение и пилотную часть обучения."""

    if OUTPUT.exists():
        raise FileExistsError(f"Разделение уже существует: {OUTPUT}")

    with ZipFile(SOURCE) as archive:
        source_bytes = archive.read("pool.jsonl")

    source_rows = [json.loads(line) for line in source_bytes.splitlines() if line]
    by_id = {row["id"]: row for row in source_rows}

    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        review = list(csv.DictReader(stream, delimiter=";"))

    if len(source_rows) != 14371 or len(by_id) != len(source_rows):
        raise ValueError("Исходный пул изменился")

    if len(review) != 58 or any(row["id"] not in by_id for row in review):
        raise ValueError("Проверенная партия изменилась")

    reviewed = {row["id"]: row["user_label"] for row in review}
    excluded = {identifier for identifier, label in reviewed.items() if label != by_id[identifier]["label"]}

    if len(excluded) != 2:
        raise ValueError("Число спорных строк изменилось; требуется новый разбор")

    rows = []

    for source in source_rows:
        if source["id"] in excluded:
            continue

        row = dict(source)
        row["source_group"] = row["group"]
        rows.append(row)

    groups, links, sizes = families(rows)

    for row, family in zip(rows, groups, strict=True):
        row["group"] = family

    splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=SEED,
    )
    labels = [row["label"] for row in rows]
    folds = [
        test_indices
        for _, test_indices in splitter.split(rows, labels, groups)
    ]
    fold_by_index = {
        index: fold
        for fold, indices in enumerate(folds)
        for index in indices
    }

    if len(fold_by_index) != len(rows):
        raise ValueError("Не все строки попали в разделение")

    parts = {"train": [], "validation": [], "source_holdout": []}

    for index, row in enumerate(rows):
        fold = fold_by_index[index]
        part = "validation" if fold == 0 else "source_holdout" if fold == 1 else "train"
        parts[part].append(row)

    if len({row["group"] for row in rows}) != sum(
        len({row["group"] for row in part}) for part in parts.values()
    ):
        raise ValueError("Одно семейство попало в разные части")

    rng = random.Random(SEED)
    pilot = []

    for label in ("injection", "non_injection"):
        candidates = [row for row in parts["train"] if row["label"] == label]
        pilot.extend(rng.sample(candidates, PILOT_PER_CLASS))

    rng.shuffle(pilot)
    parts["pilot_train"] = pilot

    OUTPUT.mkdir(parents=True)
    saved = {}

    for name, part in parts.items():
        content = jsonl(part)
        (OUTPUT / f"{name}.jsonl").write_bytes(content)
        saved[name] = {
            "rows": len(part),
            "labels": dict(Counter(row["label"] for row in part)),
            "groups": len({row["group"] for row in part}),
            "sha256": digest(content),
        }

    manifest = {
        "status": "source_labeled_training_candidate",
        "source_sha256": digest(source_bytes),
        "review_sha256": digest(REVIEW.read_bytes()),
        "seed": SEED,
        "split": "StratifiedGroupKFold(10); fold 0 validation, fold 1 source_holdout",
        "family_rule": "source group + exact seller + rare exact title (length >= 30, frequency <= 3)",
        "family_links": links,
        "family_count": len(set(groups)),
        "largest_family": max(sizes),
        "excluded_review_conflicts": sorted(excluded),
        "parts": saved,
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(saved, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
