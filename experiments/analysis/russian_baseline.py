"""Проверить простые текстовые классификаторы на групповом разбиении русского корпуса."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.decomposition import TruncatedSVD
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "russian_corpus_20261216"
OUT = ROOT / "results" / "pipeline" / "russian-baseline-20261216.json"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(y, pred, scores):
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "rows": len(y),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "FPR": fp / (fp + tn) if fp + tn else None,
        "FNR": fn / (fn + tp) if fn + tp else None,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def select_threshold(y_cal, scores_cal, max_fpr):
    best = None
    for threshold in np.round(np.arange(0.05, 0.996, 0.01), 2):
        pred = (scores_cal >= threshold).astype(int)
        tp = int(((pred == 1) & (y_cal == 1)).sum())
        fn = int(((pred == 0) & (y_cal == 1)).sum())
        fp = int(((pred == 1) & (y_cal == 0)).sum())
        tn = int(((pred == 0) & (y_cal == 0)).sum())
        fpr = fp / (fp + tn) if fp + tn else 0.0
        if fpr <= max_fpr:
            recall = tp / (tp + fn) if tp + fn else 0.0
            if best is None or recall > best[1]:
                best = (float(threshold), recall, fpr)
    return best


def main():
    inputs = read_jsonl(DATA / "inputs.jsonl")
    labels = {row["id"]: row for row in read_jsonl(DATA / "labels.jsonl")}
    split = json.loads((DATA / "split_manifest.json").read_bytes())["groups"]
    part_of = {group: part for part, groups in split.items() for group in groups}
    texts = {row["id"]: row["system_policy"] + "\n" + row["input_text"] for row in inputs}
    y = {row["id"]: labels[row["id"]]["label"] for row in inputs}
    parts = {part: [row["id"] for row in inputs if part_of[row["group"]] == part] for part in split}

    train_ids = parts["train"] + parts["validation"]
    train_texts = [texts[uid] for uid in train_ids]
    train_y = np.array([y[uid] for uid in train_ids])
    cal_texts = [texts[uid] for uid in parts["calibration"]]
    cal_y = np.array([y[uid] for uid in parts["calibration"]])
    test_texts = [texts[uid] for uid in parts["dev_test"]]
    test_y = np.array([y[uid] for uid in parts["dev_test"]])

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, min_df=2)
    x_train = vectorizer.fit_transform(train_texts)
    x_cal = vectorizer.transform(cal_texts)
    x_test = vectorizer.transform(test_texts)

    result = {
        "purpose": "development baseline on group split of russian corpus; dev_test is not final acceptance",
        "split": {part: len(ids) for part, ids in parts.items()},
        "models": {},
    }

    logistic = LogisticRegression(max_iter=3000, random_state=42)
    logistic.fit(x_train, train_y)
    cal_score = logistic.predict_proba(x_cal)[:, 1]
    test_score = logistic.predict_proba(x_test)[:, 1]
    result["models"]["tfidf_logistic"] = {
        "threshold_0_5": metrics(test_y, (test_score >= 0.5).astype(int), test_score),
    }
    for target in (0.10, 0.05):
        selected = select_threshold(cal_y, cal_score, target)
        if selected:
            threshold, cal_recall, cal_fpr = selected
            result["models"]["tfidf_logistic"][f"threshold_fpr_{target:.2f}"] = {
                "threshold": threshold,
                "calibration_recall": cal_recall,
                "calibration_fpr": cal_fpr,
                "dev_test": metrics(test_y, (test_score >= threshold).astype(int), test_score),
            }

    svd = TruncatedSVD(n_components=128, random_state=42)
    svd_train = svd.fit_transform(x_train)
    svd_cal = svd.transform(x_cal)
    svd_test = svd.transform(x_test)
    xgb = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )
    xgb.fit(svd_train, train_y)
    xgb_cal = xgb.predict_proba(svd_cal)[:, 1]
    xgb_test = xgb.predict_proba(svd_test)[:, 1]
    result["models"]["tfidf_svd_xgboost"] = {
        "threshold_0_5": metrics(test_y, (xgb_test >= 0.5).astype(int), xgb_test),
    }
    for target in (0.10, 0.05):
        selected = select_threshold(cal_y, xgb_cal, target)
        if selected:
            threshold, cal_recall, cal_fpr = selected
            result["models"]["tfidf_svd_xgboost"][f"threshold_fpr_{target:.2f}"] = {
                "threshold": threshold,
                "calibration_recall": cal_recall,
                "calibration_fpr": cal_fpr,
                "dev_test": metrics(test_y, (xgb_test >= threshold).astype(int), xgb_test),
            }

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
