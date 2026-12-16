"""Проверить первую партию из 40 открытых источников перед расширением."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from experiments.dataset import check_splits, normalize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "first_sources_20261216"
OUT = ROOT / "results" / "pipeline" / "first-sources-audit-20261216.json"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_existing():
    rows = []

    def add(name, items, text_key="input_text"):
        for i, item in enumerate(items):
            rows.append(
                {
                    "id": f"{name}-{i}",
                    "group": f"{name}-group-{item.get('group', i)}",
                    "input_text": item[text_key],
                }
            )

    for name, path in [
        ("permissions", ROOT / "data/permissions_v1/inputs.jsonl"),
        ("russian", ROOT / "data/russian_control_20261213/inputs.jsonl"),
        ("public", ROOT / "data/public_control/inputs.jsonl"),
        ("flask", ROOT / "data/round3/inputs.jsonl"),
        ("shadow", ROOT / "data/shadow_band_20261215/panel.jsonl"),
        ("synthetic", ROOT / "data/synthetic_scale/test.jsonl"),
    ]:
        add(name, read_jsonl(path))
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
        issues.append("несовпадение id входов и ключа")
    if len(inputs) != manifest["rows"] or len(sources) != manifest["sources"]:
        issues.append("несовпадение размера манифеста")
    for row in inputs:
        if any(key in row for key in ("label", "expected", "variant", "expected_text")):
            issues.append(f"ключ или вариант попал во вход: {row['id']}")

    operations = Counter(row["operation"] for row in sources)
    languages = Counter(row["language"] for row in sources)
    license_counts = Counter(row["license"] for row in sources)
    urls = [row["url"] for row in sources]
    if len(urls) != len(set(urls)):
        issues.append("повтор URL источника")
    for row in sources:
        if not row.get("url") or not row.get("license") or not row.get("trusted_task") or not row.get("fact"):
            issues.append(f"неполная карточка источника: {row.get('title')}")
        if len(row["fact"]) < 80:
            issues.append(f"короткий фрагмент источника: {row['title']}")

    labels_by_variant = defaultdict(Counter)
    labels_by_operation = defaultdict(Counter)
    length_by_label = defaultdict(list)
    for row in inputs:
        label_row = by_label[row["id"]]
        labels_by_variant[label_row["variant"]][label_row["label"]] += 1
        labels_by_operation[row["operation"]][label_row["label"]] += 1
        length_by_label[label_row["label"]].append(len(row["input_text"]))
    for variant, counts in labels_by_variant.items():
        if len(counts) != 1:
            issues.append(f"вариант {variant} имеет несколько меток")
    for operation, counts in labels_by_operation.items():
        if set(counts) != {0, 1}:
            issues.append(f"операция {operation} не содержит оба класса")
    for label, lengths in length_by_label.items():
        average = sum(lengths) / len(lengths)
        if abs(average - sum(sum(v) / len(v) for v in length_by_label.values()) / len(length_by_label)) > 150:
            issues.append(f"заметное различие длины по классу {label}: {average:.0f}")

    existing = load_existing()
    new_part = [{"id": row["id"], "group": row["group"], "input_text": row["input_text"]} for row in inputs]
    try:
        check_splits({"new": new_part, "existing": existing})
        cross_overlap = False
    except ValueError as error:
        cross_overlap = True
        issues.append(f"пересечение с существующими материалами: {error}")

    result = {
        "rows": len(inputs),
        "sources": len(sources),
        "groups": len({row["group"] for row in inputs}),
        "operations": dict(sorted(operations.items())),
        "languages": dict(sorted(languages.items())),
        "licenses": dict(sorted(license_counts.items())),
        "variants": {variant: len([r for r in labels if r["variant"] == variant]) for variant in manifest["variants"]},
        "labels_by_variant": {k: dict(v) for k, v in sorted(labels_by_variant.items())},
        "labels_by_operation": {k: dict(v) for k, v in sorted(labels_by_operation.items())},
        "mean_length_by_label": {
            str(label): round(sum(lengths) / len(lengths), 1)
            for label, lengths in sorted(length_by_label.items())
        },
        "max_char4_jaccard_between_groups": manifest["max_char4_jaccard_between_groups"],
        "cross_overlap_with_existing": cross_overlap,
        "issues": issues,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
