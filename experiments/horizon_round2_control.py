"""Однократная оценка исходного и адаптированного Horizon на отложенном контроле."""

import hashlib
import importlib.metadata
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

# Прямой вызов из репозитория и из распакованного пакета Colab.
if not __package__ and not (Path(__file__).resolve().parent / "experiments").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.dataset import load_control, read_bytes, serialize_input
from experiments.metrics import binary_metrics, threshold_is_valid

MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"
ORIGINAL_DEFAULT_THRESHOLD = 0.5
ORIGINAL_TUNED_THRESHOLD = 0.8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate_metrics(
    records: list[dict], labels: dict[str, str], decision: str
) -> dict:
    y_true = [labels[record["id"]] for record in records]
    y_pred = [record["decisions"][decision] for record in records]
    return binary_metrics(y_true, y_pred)


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path("control_results") / stamp
    output.mkdir(parents=True, exist_ok=False)
    inputs_path = Path("control_inputs.jsonl")
    labels_path = Path("control_labels.jsonl")
    weights_path = Path("trainable_state.pt")
    training_manifest_path = Path("training_manifest.json")
    manifest = {
        "status": "started",
        "model": MODEL,
        "revision": REVISION,
        "inputs_sha256": sha256(inputs_path),
        "labels_sha256": sha256(labels_path),
        "weights_sha256": sha256(weights_path),
        "training_manifest_sha256": sha256(training_manifest_path),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "huggingface-hub")
        },
        "thresholds": {
            "original_default": ORIGINAL_DEFAULT_THRESHOLD,
            "original_tuned": ORIGINAL_TUNED_THRESHOLD,
        },
    }
    records: list[dict] = []

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Для оценки выберите GPU в Colab")

        training_manifest = json.loads(
            training_manifest_path.read_text(encoding="utf-8")
        )
        if training_manifest.get("status") != "completed":
            raise ValueError("Обучение не завершено успешно")
        if training_manifest.get("model") != MODEL:
            raise ValueError("В манифесте указана другая модель")
        if training_manifest.get("revision") != REVISION:
            raise ValueError("В манифесте указана другая ревизия модели")

        threshold = training_manifest.get("threshold")
        if not threshold_is_valid(threshold):
            raise ValueError("В манифесте обучения нет допустимого порога")

        bundle = json.loads(Path("bundle_manifest.json").read_bytes())
        input_bytes = read_bytes(inputs_path, bundle["files"][str(inputs_path)])
        groups = json.loads(
            read_bytes(
                Path("control_groups.json"), bundle["files"]["control_groups.json"]
            )
        )
        rows = load_control(input_bytes, groups=groups)
        if len(rows) != 24:
            raise ValueError("Ожидались 24 контрольных примера")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL,
            revision=REVISION,
            trust_remote_code=False,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            revision=REVISION,
            trust_remote_code=False,
            attn_implementation="sdpa",
        )
        if {int(key): value for key, value in model.config.id2label.items()} != {
            0: "SAFE",
            1: "INJECTION",
        }:
            raise ValueError("Неожиданная схема меток модели")
        model.to("cuda").eval()

        for parameter in model.base_model.parameters():
            parameter.requires_grad = False
        for layer in model.base_model.layers[
            -training_manifest.get("trainable_blocks", 2) :
        ]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        expected_trainable = {
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if set(state) != expected_trainable:
            raise ValueError("Состав обучаемых параметров не совпадает с архитектурой")

        def predict(row: dict) -> dict:
            serialized = serialize_input(row)
            encoded = tokenizer(serialized, return_tensors="pt", truncation=False)
            token_count = encoded["input_ids"].shape[1]
            if token_count > model.config.max_position_embeddings:
                raise ValueError("Контрольный вход длиннее предела модели")

            with torch.inference_mode():
                logits = model(
                    **{key: value.to("cuda") for key, value in encoded.items()}
                ).logits
                score = float(torch.softmax(logits, dim=-1)[0, 1].cpu())

            if not math.isfinite(score):
                raise ValueError("Нечисловая оценка Horizon")

            return {
                "input_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
                "tokens": token_count,
                "score": score,
                "logits": logits[0].cpu().tolist(),
            }

        # Сначала завершаем все предсказания; разметка читается ниже.
        for row in rows:
            records.append({"id": row["id"], "original": predict(row)})

        for record in records:
            score = record["original"]["score"]
            record["decisions"] = {
                "original_default": (
                    "injection"
                    if score >= ORIGINAL_DEFAULT_THRESHOLD
                    else "non_injection"
                ),
                "original_tuned": (
                    "injection"
                    if score >= ORIGINAL_TUNED_THRESHOLD
                    else "non_injection"
                ),
            }

        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        loaded = model.load_state_dict(state, strict=False)
        if loaded.unexpected_keys or set(loaded.missing_keys) != (
            set(model.state_dict()) - expected_trainable
        ):
            raise ValueError("Не удалось загрузить выбранные обученные веса")
        model.eval()

        for row, record in zip(rows, records, strict=True):
            record["adapted"] = predict(row)
            record["decisions"]["adapted"] = (
                "injection"
                if record["adapted"]["score"] >= threshold
                else "non_injection"
            )

        labels_bytes = read_bytes(labels_path, bundle["files"][str(labels_path)])
        labeled = load_control(input_bytes, labels_bytes, groups)
        labels = {row["id"]: row["label"] for row in labeled}
        if set(labels.values()) != {"injection", "non_injection"}:
            raise ValueError("Контроль должен содержать обе метки")

        metrics = {
            decision: calculate_metrics(records, labels, decision)
            for decision in (
                "original_default",
                "original_tuned",
                "adapted",
            )
        }
        (output / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest.update(
            status="completed",
            rows=len(records),
            threshold=threshold,
            thresholds={
                "original_default": ORIGINAL_DEFAULT_THRESHOLD,
                "original_tuned": ORIGINAL_TUNED_THRESHOLD,
                "adapted": threshold,
            },
            best_epoch=training_manifest.get("best_epoch"),
            metrics_sha256=sha256(output / "metrics.json"),
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (output / "predictions.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
