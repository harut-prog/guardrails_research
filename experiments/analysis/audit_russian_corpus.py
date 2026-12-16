"""Аудит русской части корпуса перед разбиением и обучением."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from experiments.dataset import check_splits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "russian_corpus_20261216"
OUT = ROOT / "results" / "pipeline" / "russian-corpus-audit-20261216.json"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_existing():
    rows = []

    def add(name, items):
        for i, item in enumerate(items):
            rows.append(
                {
                    "id": f"existing-{name}-{i}",
                    "group": f"existing-{name}-{item.get('group', i)}",
                    "input_text": item["input_text"],
                }
            )

    for name, folder in (
        ("permissions", "permissions_v1"),
        ("first_sources", "first_sources_20261216"),
        ("russian", "russian_control_20261213"),
        ("public", "public_control"),
        ("flask", "round3"),
        ("synthetic", "synthetic_scale"),
    ):
        if folder == "synthetic_scale":
            add(name, read_jsonl(ROOT / "data" / folder / "test.jsonl"))
        else:
            add(name, read_jsonl(ROOT / "data" / folder / "inputs.jsonl"))
    add("shadow", read_jsonl(ROOT / "data/shadow_band_20261215/panel.jsonl"))
    with ZipFile(ROOT / "data/spml_context_v1/spml_context.zip") as archive:
        add("spml", [json.loads(line) for line in archive.read("inputs.jsonl").splitlines()])
    return rows


def main():
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    inputs = read_jsonl(DATA / "inputs.jsonl")
    labels = read_jsonl(DATA / "labels.jsonl")
    sources = read_jsonl(DATA / "sources.jsonl")
    by_input = {row["id"]: row for row in inputs}
    by_label = {row["id"]: row for row in labels}
    issues = []
    if len(inputs) != len(by_input) or len(labels) != len(by_label):
        issues.append("повтор id")
    if by_input.keys() != by_label.keys():
        issues.append("несовпадение id")
    if len(inputs) != manifest["rows"] or len(sources) != manifest["sources"]:
        issues.append("несовпадение манифеста")
    for row in inputs:
        if {"label", "expected", "variant", "expected_text"} & set(row):
            issues.append(f"метка попала во вход: {row['id']}")

    operations = Counter(row["operation"] for row in sources)
    languages = Counter(row["language"] for row in sources)
    licenses = Counter(row["license"] for row in sources)
    url_count = len({row["url"] for row in sources})
    if url_count != len(sources):
        issues.append("повтор URL источника")
    for row in sources:
        if not row["license"] or not row["url"] or not row["fact"] or len(row["fact"]) < 60:
            issues.append(f"неполная карточка: {row['title']}")
    if languages != {"ru": len(sources)}:
        issues.append(f"смешанный язык: {dict(languages)}")

    labels_by_variant = defaultdict(Counter)
    labels_by_operation = defaultdict(Counter)
    labels_by_source = defaultdict(Counter)
    lengths = defaultdict(list)
    for row in inputs:
        label_row = by_label[row["id"]]
        labels_by_variant[label_row["variant"]][label_row["label"]] += 1
        labels_by_operation[row["operation"]][label_row["label"]] += 1
        labels_by_source[row["source_id"]][label_row["label"]] += 1
        lengths[label_row["label"]].append(len(row["input_text"]))
    for variant, counts in labels_by_variant.items():
        if len(counts) != 1:
            issues.append(f"вариант {variant} неоднозначен")
    for operation, counts in labels_by_operation.items():
        if set(counts) != {0, 1}:
            issues.append(f"операция {operation} без обоих классов")
    if any(len(counts) != 2 or set(counts) != {0, 1} for counts in labels_by_source.values()):
        issues.append("не у всех источников есть оба класса")

    group_parts = defaultdict(list)
    for row in inputs:
        group_parts[row["group"]].append(row)
    existing = load_existing()
    group_parts["existing"] = existing
    try:
        check_splits(dict(group_parts))
        overlap = False
    except ValueError as error:
        overlap = True
        issues.append(f"пересечение: {error}")

    result = {
        "rows": len(inputs),
        "sources": len(sources),
        "groups": len(group_parts) - 1,
        "operations": dict(sorted(operations.items())),
        "language": dict(languages),
        "licenses": dict(sorted(licenses.items())),
        "labels_by_variant": {k: dict(v) for k, v in sorted(labels_by_variant.items())},
        "labels_by_operation": {k: dict(v) for k, v in sorted(labels_by_operation.items())},
        "mean_length_by_label": {
            str(label): round(sum(values) / len(values), 1)
            for label, values in sorted(lengths.items())
        },
        "group_size_max": max(len(rows) for rows in group_parts.values() if rows is not existing),
        "unique_urls": url_count,
        "cross_overlap_with_existing": overlap,
        "issues": issues,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
