"""Оценить разброс порога внутри train на независимых группах."""

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from experiments.dataset import check_splits, load_development, serialize_input
from experiments.metrics import select_operating_point

SEED = 42


def run(rows: list[dict]) -> dict:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = [row["group"] for row in rows]
    labels = [row["label"] for row in rows]
    texts = [serialize_input(row) for row in rows]
    folds = []
    for train, held_out in splitter.split(texts, labels, groups):
        check_splits(
            {
                "train": [rows[i] for i in train],
                "fold": [rows[i] for i in held_out],
            }
        )
        model = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2),
            LogisticRegression(random_state=SEED),
        )
        model.fit([texts[i] for i in train], [labels[i] for i in train])
        positive = list(model.classes_).index("injection")
        scores = model.predict_proba([texts[i] for i in held_out])[:, positive]
        results = [
            {"id": rows[i]["id"], "score": float(score), "label": labels[i]}
            for i, score in zip(held_out, scores, strict=True)
        ]
        folds.append(
            {
                "train_groups": len({groups[i] for i in train}),
                "validation_groups": len({groups[i] for i in held_out}),
                "operating_point": select_operating_point(
                    scores, [labels[i] for i in held_out]
                ),
                "predictions": results,
            }
        )
    thresholds = [fold["operating_point"]["threshold"] for fold in folds]
    return {
        "model": "TF-IDF по символьным 3–5-граммам и логистическая регрессия",
        "seed": SEED,
        "folds": folds,
        "threshold_range": [min(thresholds), max(thresholds)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, parts, _ = load_development(args.manifest)
    result = run(parts["train"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
