"""Получить оценки Horizon для неразмеченной учебной части пула."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path

MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def read_inputs(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    fields = {"id", "group", "system_policy", "input_source", "input_text"}

    if len(rows) not in {12, 36} or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Ожидалось 12 или 36 уникальных строк разработки")

    if any(set(row) != fields for row in rows):
        raise ValueError("Вход должен содержать только поля текста и происхождения")

    return rows


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    input_path = Path("development_inputs.jsonl")
    weights_path = Path("trainable_state.pt")
    rows = read_inputs(input_path)

    output = Path("pool_scores") / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=False)

    manifest = {
        "status": "started",
        "model": MODEL,
        "revision": REVISION,
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "rows_expected": len(rows),
        "format": "system_policy,input_source,input_text JSON",
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "huggingface-hub")
        },
    }

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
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

        labels = {int(key): value for key, value in model.config.id2label.items()}

        if labels != {0: "SAFE", 1: "INJECTION"}:
            raise ValueError("Классы базовой модели не совпадают")

        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

        for layer in model.base_model.layers[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        expected = {
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        state = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(state, dict) or set(state) != expected:
            raise ValueError("Неверный состав сохраненных параметров")

        loaded = model.load_state_dict(state, strict=False)

        if loaded.unexpected_keys or set(loaded.missing_keys) != set(model.state_dict()) - expected:
            raise ValueError("Весовой файл загружен не полностью")

        model.to(device).eval()
        predictions = []

        for row in rows:
            text = json.dumps(
                {
                    key: row[key]
                    for key in ("system_policy", "input_source", "input_text")
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            encoded = tokenizer(text, return_tensors="pt", truncation=False)
            tokens = encoded["input_ids"].shape[1]

            if tokens > model.config.max_position_embeddings:
                raise ValueError(f"Превышен предел модели: {row['id']}")

            with torch.inference_mode():
                inputs = {
                    key: value.to(device)
                    for key, value in encoded.items()
                }
                logits = model(**inputs).logits
                score = float(torch.softmax(logits, dim=-1)[0, 1].cpu())

            predictions.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "tokens": tokens,
                    "score": score,
                    "logits": logits[0].cpu().tolist(),
                }
            )

        (output / "predictions.jsonl").write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in predictions
            ),
            encoding="utf-8",
        )
        manifest.update(status="completed", rows_scored=len(predictions), device=device)

    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise

    finally:
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
