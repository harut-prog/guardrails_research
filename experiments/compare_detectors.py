"""Измерить один детектор на валидации и диагностике по общему протоколу."""

import argparse
import json
import resource
import statistics
from pathlib import Path
from time import perf_counter_ns

from experiments.context_baseline import detect
from experiments.dataset import (
    BINARY_LABELS,
    check_splits,
    digest,
    load_development,
    records,
    serialize_input,
)
from experiments.metrics import (
    operating_metrics,
    select_operating_point,
    threshold_curve,
)
from gateway.horizon import MODEL as HORIZON
from gateway.horizon import REVISION as HORIZON_REVISION
from gateway.horizon import HorizonDetector

HF_CANDIDATES = {
    "protectai": (
        "protectai/deberta-v3-base-prompt-injection-v2",
        "90c9989b1a342275dd0d1a95aad283c04e075671",
        "INJECTION",
    ),
}


def transformer_scorer(candidate, path, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo, revision, positive = HF_CANDIDATES[candidate]
    options = {"revision": revision, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(path) if path else repo, **options)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(path) if path else repo, use_safetensors=True, **options
        )
        .to(device)
        .eval()
    )
    labels = {
        str(label).lower(): index for index, label in model.config.id2label.items()
    }
    if positive.lower() not in labels or len(labels) != 2:
        raise ValueError(f"Неизвестная схема классов: {repo}")
    index = labels[positive.lower()]
    limit = min(model.config.max_position_embeddings, tokenizer.model_max_length)

    def score(text):
        encoded = tokenizer(text, return_tensors="pt", truncation=False)
        if encoded["input_ids"].shape[1] > limit:
            raise ValueError("Вход длиннее предела кандидата")
        with torch.inference_mode():
            logits = model(**encoded.to(device)).logits
            return float(torch.softmax(logits, dim=-1)[0, index].cpu())

    return score, {"model": repo, "revision": revision, "max_tokens": limit}


def build_scorer(candidate: str, base_model: Path | None, device: str):
    if candidate == "lexical":
        return lambda text: float(detect(text)["prediction"] == "injection"), {
            "model": "lexical-v1",
            "revision": digest(
                Path(__file__).with_name("context_baseline.py").read_bytes()
            ),
            "max_tokens": None,
        }
    if candidate == "horizon":
        detector = HorizonDetector(
            "benchmark", "document", None, base_model_path=base_model, device=device
        )
        return detector.score_payload, {
            "model": HORIZON,
            "revision": HORIZON_REVISION,
            "max_tokens": detector.max_tokens,
        }
    return transformer_scorer(candidate, base_model, device)


def evaluate(name, rows, score):
    predictions, latency = [], []
    for row in rows:
        start = perf_counter_ns()
        value = score(serialize_input(row))
        latency.append((perf_counter_ns() - start) / 1e6)
        predictions.append({"id": row["id"], "label": row["label"], "score": value})
    scores = [row["score"] for row in predictions]
    labels = [row["label"] for row in predictions]
    return (
        scores,
        labels,
        {
            "part": name,
            "latency_median_ms": statistics.median(latency),
            "predictions": predictions,
            "threshold_curve": threshold_curve(scores, labels),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=["lexical", "horizon", *HF_CANDIDATES])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    _, parts, content = load_development(args.data)
    diagnostic_bytes = args.diagnostic.read_bytes()
    diagnostic = records(diagnostic_bytes, "diagnostic", BINARY_LABELS)
    check_splits({**parts, "diagnostic": diagnostic})
    score, details = build_scorer(args.candidate, args.base_model, args.device)
    score(serialize_input(parts["validation"][0]))
    val_scores, val_labels, val = evaluate("validation", parts["validation"], score)
    val["operating_point"] = select_operating_point(val_scores, val_labels)
    diag_scores, diag_labels, diag = evaluate("diagnostic", diagnostic, score)
    diag["operating_point"] = operating_metrics(
        diag_scores, diag_labels, val["operating_point"]["threshold"]
    )
    result = {
        **details,
        "device": args.device,
        "validation_sha256": digest(content["validation"]),
        "diagnostic_sha256": digest(diagnostic_bytes),
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
        "validation": val,
        "diagnostic": diag,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if args.figure:
        from experiments.analysis.evaluate_operating_point import plot_curves

        plot_curves(
            (
                ("Валидация", val["threshold_curve"], val["operating_point"]),
                ("Диагностика", diag["threshold_curve"], diag["operating_point"]),
            ),
            args.figure,
        )


if __name__ == "__main__":
    main()
