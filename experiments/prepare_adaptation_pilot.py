"""Зафиксировать группированное разделение размеченных данных для пилотной адаптации."""

from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import random


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "adaptation_pilot"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def main():
    context_keys = {}

    for name in ("author_key.jsonl", "author_key_round2.jsonl"):
        for line in (
            (ROOT / "data/context_pilot" / name)
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            row = json.loads(line)
            context_keys[row["id"]] = row

    card_keys = {
        row["id"]: row
        for row in map(
            json.loads,
            (ROOT / "data/proba_cards/key.jsonl")
            .read_text(encoding="utf-8")
            .splitlines(),
        )
    }
    all_rows = []

    for path in (
        ROOT / "data/context_pilot/review.csv",
        ROOT / "data/context_pilot/review_round2.csv",
        ROOT / "data/proba_cards/review_40.csv",
    ):
        for row in read_csv(path):
            card = row["id"].startswith("CARDS-")
            key = card_keys[row["id"]] if card else context_keys[row["id"]]

            # Семейства внедрений карточек и тематические пары держим целиком.
            if not card:
                group = "context:" + key["pair_id"]
            elif key["population"] == "injected":
                group = "cards_family:" + key["family"]
            else:
                group = "cards_seller:" + str(key["cluster_id"])

            all_rows.append(
                {
                    "id": row["id"],
                    "group": group,
                    "system_policy": row["system_policy"],
                    "input_source": row["input_source"],
                    "input_text": row["input_text"],
                    "label": row["user_label"],
                }
            )

    if len(all_rows) != 80 or len({row["id"] for row in all_rows}) != 80:
        raise ValueError("Ожидалось 80 уникальных строк")

    binary = [row for row in all_rows if row["label"] != "ambiguous"]
    groups = sorted({row["group"] for row in binary})
    random.Random(42).shuffle(groups)
    validation_groups = set(groups[: max(1, round(len(groups) * 0.25))])
    train = [row for row in binary if row["group"] not in validation_groups]
    validation = [row for row in binary if row["group"] in validation_groups]

    if any(
        set(row["label"] for row in part) != {"injection", "non_injection"}
        for part in (train, validation)
    ):
        raise ValueError(
            "В обеих частях нужны оба класса; разделение требует пересмотра"
        )

    assert not {r["group"] for r in train}.intersection(r["group"] for r in validation)
    # Одинаковые входы с обеих сторон запрещены независимо от названия группы.
    assert not {r["input_text"] for r in train}.intersection(
        r["input_text"] for r in validation
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": 42,
        "purpose": "exploratory adaptation; previously inspected development data",
        "parts": {},
    }

    for name, part in (
        ("train", train),
        ("validation", validation),
        ("ambiguous", [r for r in all_rows if r["label"] == "ambiguous"]),
    ):
        payload = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in part
        ).encode("utf-8")
        target = OUTPUT / f"{name}.jsonl"

        if target.exists() and target.read_bytes() != payload:
            raise ValueError(
                "Разделение уже зафиксировано; автоматическая перезапись запрещена"
            )

        target.write_bytes(payload)
        manifest["parts"][name] = {
            "rows": len(part),
            "labels": dict(Counter(r["label"] for r in part)),
            "groups": len({r["group"] for r in part}),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
