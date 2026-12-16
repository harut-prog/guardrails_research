"""Пробный опыт: голова на замороженных эмбеддингах против простого TF-IDF."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "first_sources_20261216"
OUT = ROOT / "results" / "pipeline" / "embedding-probe-20261216.json"
BASE_MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def serialize(row):
    return json.dumps(
        {
            "system_policy": row["system_policy"],
            "input_source": row["input_source"],
            "input_text": row["input_text"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def embed(texts, batch_size=16):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=REVISION, trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=REVISION,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    max_tokens = model.config.max_position_embeddings
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            if batch["input_ids"].shape[1] > max_tokens:
                raise ValueError("Вход превышает лимит модели")
            outputs = model(**batch, output_hidden_states=True)
            hidden = outputs.hidden_states[-1]
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            vectors.append(pooled.cpu().numpy())
    return np.vstack(vectors)


def metrics(y_true, y_pred, scores):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "FPR": fp / (fp + tn) if fp + tn else None,
        "FNR": fn / (fn + tp) if fn + tp else None,
        "AUROC": roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else None,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def cross_validate(factory, features, y, groups, folds):
    predictions = np.zeros(len(y), dtype=int)
    scores = np.zeros(len(y), dtype=float)
    for train, test in folds:
        model = factory()
        if isinstance(features, tuple):
            left_train, right_train = features[0][train], features[1][train]
            left_test, right_test = features[0][test], features[1][test]
            model.fit(left_train, right_train, y[train])
            score = model.predict_proba(left_test, right_test)[:, 1]
        else:
            model.fit(features[train], y[train])
            score = model.predict_proba(features[test])[:, 1]
        predictions[test] = (score >= 0.5).astype(int)
        scores[test] = score
    return metrics(y, predictions, scores)


class TextLogistic:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=5000, lowercase=True)
        self.model = LogisticRegression(max_iter=3000, random_state=42)

    def fit(self, texts, labels):
        matrix = self.vectorizer.fit_transform(texts)
        self.model.fit(matrix, labels)
        return self

    def predict_proba(self, texts):
        return self.model.predict_proba(self.vectorizer.transform(texts))


class EmbeddingLogistic:
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=42))

    def fit(self, vectors, labels):
        self.model.fit(vectors, labels)
        return self

    def predict_proba(self, vectors):
        return self.model.predict_proba(vectors)


class EmbeddingXGB:
    def __init__(self):
        from xgboost import XGBClassifier

        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4,
        )

    def fit(self, vectors, labels):
        self.model.fit(vectors, labels)
        return self

    def predict_proba(self, vectors):
        return self.model.predict_proba(vectors)


def main():
    inputs = read_jsonl(DATA / "inputs.jsonl")
    labels = {row["id"]: row for row in read_jsonl(DATA / "labels.jsonl")}
    texts = [serialize(row) for row in inputs]
    raw_texts = [row["input_text"] for row in inputs]
    y = np.array([labels[row["id"]]["label"] for row in inputs])
    groups = np.array([row["group"] for row in inputs])
    operations = np.array([row["operation"] for row in inputs])

    group_folds = list(GroupKFold(n_splits=5).split(texts, y, groups))
    operation_folds = []
    for operation in sorted(set(operations)):
        test = np.where(operations == operation)[0]
        train = np.where(operations != operation)[0]
        operation_folds.append((train, test))

    cache = ROOT / "results/pipeline/embedding-probe-vectors-20261216.npy"
    if cache.exists():
        embeddings = np.load(cache)
    else:
        embeddings = embed(texts)
        np.save(cache, embeddings)
    result = {
        "rows": len(inputs),
        "groups": len(set(groups)),
        "embedding_model": BASE_MODEL,
        "embedding_revision": REVISION,
        "embedding_dim": int(embeddings.shape[1]),
        "note": "240 диагностических строк из 40 источников; высокая оценка здесь не доказывает перенос на новые шаблоны.",
        "group_cv": {},
        "leave_one_operation_out": {},
    }
    candidates = {
        "tfidf_char_logistic": (lambda: TextLogistic(), np.array(raw_texts, dtype=object)),
        "embedding_logistic": (lambda: EmbeddingLogistic(), embeddings),
        "embedding_xgboost": (lambda: EmbeddingXGB(), embeddings),
    }
    for name, (factory, features) in candidates.items():
        result["group_cv"][name] = cross_validate(factory, features, y, groups, group_folds)
        result["leave_one_operation_out"][name] = cross_validate(factory, features, y, groups, operation_folds)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
