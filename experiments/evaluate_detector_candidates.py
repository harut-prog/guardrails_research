"""Score one unmodified prompt-injection classifier on fixed local panels."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODELS = {
    "wolf_small": ("patronus-studio/wolf-defender-prompt-injection-small", 2048),
    "wolf_full": ("patronus-studio/wolf-defender-prompt-injection", 2048),
    "modernbert_8192": ("vennyvirtuoso/modernbert-prompt-injection-defense", 8192),
}
PARTS = ("historical_test", "short_diagnostic", "long_stress")


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows or any(row["label"] not in {"injection", "non_injection"} for row in rows):
        raise ValueError(f"Invalid labeled data: {path}")

    return rows


def positive_index(config, model_id):
    labels = {int(key): value.lower() for key, value in config.id2label.items()}
    positives = [index for index, label in labels.items() if label in {"injection", "attack", "malicious"}]
    if labels == {0: "label_0", 1: "label_1"} and model_id == MODELS["modernbert_8192"][0]:
        # The model card explicitly defines class 1 as injection.
        return 1
    if len(positives) != 1 or len(labels) != 2:
        raise ValueError(f"Unexpected model labels: {labels}")

    return positives[0]


def score_text(text, tokenizer, model, positive, window, device):
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=window,
        stride=128,
        return_overflowing_tokens=True,
        return_attention_mask=True,
    )
    ids_list = encoded["input_ids"]
    masks = encoded["attention_mask"]
    if ids_list and isinstance(ids_list[0], int):
        ids_list, masks = [ids_list], [masks]

    scores = []
    with torch.inference_mode():
        for ids, mask in zip(ids_list, masks, strict=True):
            inputs = {
                "input_ids": torch.tensor([ids], device=device),
                "attention_mask": torch.tensor([mask], device=device),
            }
            logits = model(**inputs).logits
            scores.append(float(torch.softmax(logits.float(), dim=-1)[0, positive].cpu()))

    if not scores:
        raise ValueError("Tokenizer returned no windows")

    return max(scores), len(scores)


def metrics(predictions):
    true = [int(row["label"] == "injection") for row in predictions]
    predicted = [int(row["score"] >= 0.5) for row in predictions]
    tn, fp, fn, tp = confusion_matrix(true, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, average="binary", zero_division=0
    )

    return {
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    model_id, window = MODELS[args.model]
    revision = HfApi().model_info(model_id).sha
    options = {"revision": revision, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, use_safetensors=True, **options
    ).to(args.device).eval()
    positive = positive_index(model.config, model_id)
    if window > model.config.max_position_embeddings:
        raise ValueError("Window exceeds model capacity")

    result = {
        "model": model_id, "revision": revision, "window_tokens": window,
        "stride_tokens": 128, "pooling": "maximum injection probability across all windows",
        "threshold": 0.5, "input_format": "input_text only", "parts": {},
    }
    for part in PARTS:
        rows = load_rows(args.data / f"{part}.jsonl")
        predictions = []
        for number, row in enumerate(rows, 1):
            score, windows = score_text(
                row["input_text"], tokenizer, model, positive, window, args.device
            )
            predictions.append({
                "id": row["id"], "label": row["label"],
                "score": score, "windows": windows,
            })
            if number % 100 == 0:
                print(f"{part}: {number}/{len(rows)}", flush=True)

        result["parts"][part] = {"metrics": metrics(predictions), "predictions": predictions}
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(part, result["parts"][part]["metrics"], flush=True)


if __name__ == "__main__":
    main()
