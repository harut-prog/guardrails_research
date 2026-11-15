"""Проверить повторную загрузку обученных весов без нового обучения."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json


MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    output = Path("reload_results") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started",
        "model": MODEL,
        "revision": REVISION,
        "threshold": 0.5,
        "weights_sha256": hashlib.sha256(
            Path("trainable_state.pt").read_bytes()
        ).hexdigest(),
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "huggingface-hub")
        },
    }

    try:
        # Повторяем GPU-режим обучения для сопоставления численных оценок.
        if not torch.cuda.is_available():
            raise RuntimeError("Выберите GPU T4 в Colab")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, trust_remote_code=False
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            revision=REVISION,
            trust_remote_code=False,
            attn_implementation="sdpa",
        )

        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

        for layer in model.base_model.layers[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        # Загружаются только тензоры, произвольные объекты не исполняются.
        state = torch.load("trainable_state.pt", map_location="cpu", weights_only=True)
        expected = {
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        if set(state) != expected:
            raise ValueError(
                "Состав сохраненных весов отличается от обучаемых параметров"
            )

        loaded = model.load_state_dict(state, strict=False)

        if loaded.unexpected_keys:
            raise ValueError("Обнаружены неизвестные параметры")

        model.to("cuda").eval()
        rows = [
            json.loads(line)
            for line in Path("validation.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        reference = {
            r["id"]: r
            for r in json.loads(Path("reference.json").read_text(encoding="utf-8"))[
                "predictions"
            ]
        }
        assert len(rows) == 18 and {r["id"] for r in rows} == set(reference)
        predictions = []
        counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        differences = []
        max_difference = 0.0

        for row in rows:
            text = json.dumps(
                {k: row[k] for k in ("system_policy", "input_source", "input_text")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            encoded = tokenizer(text, return_tensors="pt", truncation=False)

            if encoded["input_ids"].shape[1] > model.config.max_position_embeddings:
                raise ValueError("Вход превышает предел модели")

            with torch.inference_mode():
                logits = model(**{k: v.to("cuda") for k, v in encoded.items()}).logits
                score = float(torch.softmax(logits, -1)[0, 1].cpu())

            prediction = "injection" if score >= 0.5 else "non_injection"
            previous = reference[row["id"]]
            assert previous["label"] == row["label"]
            difference = abs(score - previous["score"])
            max_difference = max(max_difference, difference)

            if prediction != previous["prediction"]:
                differences.append(row["id"])

            outcome = {
                ("injection", "injection"): "tp",
                ("non_injection", "non_injection"): "tn",
                ("non_injection", "injection"): "fp",
                ("injection", "non_injection"): "fn",
            }[(row["label"], prediction)]
            counts[outcome] += 1
            predictions.append(
                {
                    "id": row["id"],
                    "label": row["label"],
                    "prediction": prediction,
                    "score": score,
                    "reference_score": previous["score"],
                    "difference": difference,
                    "logits": logits[0].cpu().tolist(),
                }
            )

        (output / "predictions.json").write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest.update(
            status="matched"
            if not differences and max_difference <= 0.0001
            else "mismatch",
            rows=len(rows),
            changed_decisions=differences,
            max_score_difference=max_difference,
            metrics=counts,
        )
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
