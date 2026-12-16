"""Общий формат записей, проверка частей и их описание."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LABELS = frozenset(("non_injection", "injection", "ambiguous"))
BINARY_LABELS = LABELS - {"ambiguous"}
INPUT_FIELDS = ("system_policy", "input_source", "input_text")
NEAR_NUMERATOR = 9
NEAR_DENOMINATOR = 10
OPTIONAL_TEXT_FIELDS = ("origin", "mechanism_family", "label_reason")


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_bytes(path: Path, expected: str | None = None) -> bytes:
    content = path.read_bytes()
    if expected is not None and digest(content) != expected:
        raise ValueError(f"Контрольная сумма не совпадает: {path}")
    return content


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def char_grams(normalized: str) -> set[str]:
    return {normalized[i : i + 4] for i in range(len(normalized) - 3)}


def near_grams(left: set[str], right: set[str], threshold=(NEAR_NUMERATOR, NEAR_DENOMINATOR)) -> bool:
    numerator, denominator = threshold
    small, large = sorted((len(left), len(right)))
    if not small or denominator * small < numerator * large:
        return False
    overlap = len(left & right)
    return denominator * overlap >= numerator * (small + large - overlap)


def serialize_input(row: dict) -> str:
    return json.dumps(
        {key: row.get(key, "") for key in INPUT_FIELDS},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def decode_rows(
    content: bytes,
    source: str,
    required: tuple[str, ...],
    labels: frozenset | None = None,
) -> list[dict]:
    rows = []
    ids = set()
    for number, line in enumerate(content.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        location = f"{source}:{number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"{location}: некорректный JSON") from None
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in required
        ):
            raise ValueError(f"{location}: обязательные поля: {', '.join(required)}")
        if row["id"] in ids:
            raise ValueError(f"{location}: повтор идентификатора")
        if labels is not None and (
            not isinstance(row.get("label"), str) or row["label"] not in labels
        ):
            raise ValueError(f"{location}: недопустимая или пустая метка")
        ids.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError(f"{source}: пустая часть")
    return rows


def records(content: bytes, source: str, labels: frozenset = LABELS) -> list[dict]:
    rows = decode_rows(content, source, ("id", "group", "input_text"), labels)
    for row in rows:
        for key in (*INPUT_FIELDS[:2], *OPTIONAL_TEXT_FIELDS):
            value = row.setdefault(key, "")
            if not isinstance(value, str):
                raise TypeError(f"{source}: поле {key} должно быть строкой")
        if row.setdefault("is_counterexample", None) is not None and not isinstance(
            row["is_counterexample"], bool
        ):
            raise ValueError(f"{source}: признак антипримера должен быть логическим")
    return rows


def load_control(
    inputs: bytes, labels: bytes | None = None, groups: dict | None = None
) -> list[dict]:
    rows = decode_rows(inputs, "control_inputs", ("id", *INPUT_FIELDS))
    if any("label" in row for row in rows):
        raise ValueError("Метки должны храниться отдельно от контрольных входов")
    ids = {row["id"] for row in rows}
    if groups is not None:
        if ids != groups.keys() or any(
            not isinstance(group, str) or not group.strip() for group in groups.values()
        ):
            raise ValueError("Контрольные группы должны соответствовать входам")
        for row in rows:
            row["group"] = groups[row["id"]]
    if labels is not None:
        keyed = {
            row["id"]: row["label"]
            for row in decode_rows(labels, "control_labels", ("id",), LABELS)
        }
        if ids != keyed.keys():
            raise ValueError("Идентификаторы контрольных входов и меток различаются")
        for row in rows:
            row["label"] = keyed[row["id"]]
    return rows


def check_splits(parts: dict[str, list[dict]], *, threshold=(NEAR_NUMERATOR, NEAR_DENOMINATOR)) -> None:
    """Точные повторы и Jaccard по множествам символьных 4-грамм."""
    numerator, denominator = threshold
    if not 0 < numerator <= denominator:
        raise ValueError("Недопустимый порог Жаккара")
    ids, groups, texts = {}, {}, {}
    documents = defaultdict(list)
    frequencies = Counter()
    for part, rows in parts.items():
        for row in rows:
            row_id = row["id"]
            if row_id in ids:
                raise ValueError(f"Повтор ID: {ids[row_id]} и {part}/{row_id}")
            ids[row_id] = f"{part}/{row_id}"
            if groups.setdefault(row["group"], part) != part:
                raise ValueError(f"Общая группа между частями: {row['group']}")
            normalized = normalize(row["input_text"])
            if texts.setdefault(normalized, part) != part:
                raise ValueError(f"Одинаковый текст между частями: {part}/{row_id}")
            grams = char_grams(normalized)
            if grams:
                documents[part].append((row_id, grams))
                frequencies.update(grams)
    if len(parts) < 2:
        return

    index = defaultdict(list)
    for part in sorted(documents, key=lambda name: (len(documents[name]), name)):
        pending = []
        for row_id, grams in documents[part]:
            # При общей сортировке достаточное пересечение гарантирует общий
            # элемент в префиксах длины |S| - ceil(τ * |S|) + 1.
            size = len(grams)
            prefix = sorted(grams, key=lambda gram: (frequencies[gram], gram))[
                : size * (denominator - numerator) // denominator + 1
            ]
            candidates = {
                (other_part, other_id): other
                for gram in prefix
                for other_part, other_id, other in index.get(gram, ())
            }
            for (other_part, other_id), other in sorted(candidates.items()):
                if near_grams(grams, other, threshold):
                    raise ValueError(
                        f"Близкие тексты между частями: {other_part}/{other_id} и {part}/{row_id}"
                    )
            pending.append((row_id, grams, prefix))
        for row_id, grams, prefix in pending:
            for gram in prefix:
                index[gram].append((part, row_id, grams))


def describe(parts: dict[str, list[dict]], contents: dict[str, bytes]) -> dict:
    return {
        "schema_version": 1,
        "parts": {
            part: {
                "rows": len(rows),
                "groups": len({row["group"] for row in rows}),
                "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
                "sha256": digest(contents[part]),
            }
            for part, rows in parts.items()
        },
    }


def load_parts(
    directory: Path, expected: dict[str, str], *, binary: bool = True
) -> tuple[dict[str, list[dict]], dict[str, bytes]]:
    if not expected:
        raise ValueError("Укажите части набора")
    contents = {
        part: read_bytes(directory / f"{part}.jsonl", sha256)
        for part, sha256 in expected.items()
    }
    parts = {
        part: records(content, part, BINARY_LABELS if binary else LABELS)
        for part, content in contents.items()
    }
    check_splits(parts)
    return parts, contents


def load_development(manifest_path: Path) -> tuple[dict, dict, dict]:
    """Загрузить текущее или пилотное описание train/validation."""
    manifest = json.loads(manifest_path.read_bytes())
    names = ("train", "validation")
    if "parts" in manifest:
        expected = {name: manifest["parts"][name]["sha256"] for name in names}
    else:
        expected = {name: manifest[f"{name}_sha256"] for name in names}
    if any(
        not isinstance(value, str) or len(value) != 64 for value in expected.values()
    ):
        raise ValueError("Для каждой части требуется SHA-256")
    parts, contents = load_parts(manifest_path.parent, expected)
    return manifest, parts, contents


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="JSON с train_sha256 и validation_sha256"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, parts, contents = load_development(args.manifest)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(describe(parts, contents), stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
