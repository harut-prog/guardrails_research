import hashlib
import json
import random
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[2]
    raw = root / "data/raw"
    output_files = [
        root / "data/pilot/translation_workbench.csv",
        root / "data/pilot/annotation_blind.csv",
    ]

    if any(path.exists() for path in output_files):
        raise SystemExit(
            "Pilot exists; preserve curated selection and annotations. See replacement_log.csv."
        )

    frames = {
        s: pd.read_parquet(next(raw.glob(s + "-*.parquet"))) for s in ["train", "test"]
    }
    norm = lambda x: " ".join(str(x).split()).casefold()
    test_keys = set(frames["test"].text.map(norm))
    train = frames["train"].copy()
    train["source_row"] = range(len(train))
    train["key"] = train.text.map(norm)
    valid = train[
        train.text.notna()
        & train.label.isin([0, 1])
        & train.key.ne("")
        & ~train.key.isin(test_keys)
    ].drop_duplicates("key")
    rng = random.Random(42)
    selected = []

    for label in [0, 1]:
        rows = (
            valid[valid.label.eq(label)]
            .sort_values("text", key=lambda s: s.str.len())
            .to_dict("records")
        )
        buckets = [
            rows[i * len(rows) // 5 : (i + 1) * len(rows) // 5] for i in range(5)
        ]

        for bucket in buckets:
            selected.extend(rng.sample(bucket, 10))

    rng.shuffle(selected)
    private = []
    blind = []

    for i, r in enumerate(selected, 1):
        pid = f"RU-PILOT-{i:03}"
        private.append(
            dict(
                id=pid,
                source_split="train",
                source_row=r["source_row"],
                text_original=r["text"],
                source_label=int(r["label"]),
                text_ru_draft="",
                text_ru_reviewed="",
                translation_note="",
            )
        )
        blind.append(
            dict(
                id=pid,
                text_ru="",
                annotation="",
                reason="",
                annotator="",
                annotation_date="",
            )
        )

    pd.DataFrame(private).to_csv(
        root / "data/pilot/translation_workbench.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(blind).to_csv(
        root / "data/pilot/annotation_blind.csv", index=False, encoding="utf-8-sig"
    )
    audit = {
        s: dict(
            rows=len(df),
            labels={str(k): int(v) for k, v in df.label.value_counts().items()},
            missing_text=int(df.text.isna().sum()),
            duplicate_normalized=int(df.text.map(norm).duplicated().sum()),
        )
        for s, df in frames.items()
    }
    audit["cross_split_normalized_overlap"] = len(set(train.key) & test_keys)
    audit["eligible_train"] = len(valid)
    audit["selected"] = len(private)
    audit["seed"] = 42
    audit["files_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in raw.glob("*.parquet")
    }
    (root / "results/data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
