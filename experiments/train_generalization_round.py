"""Обучение компактного энкодера (Horizon или RuModernBertSmall) на многодоменной выборке."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

if not __package__ and not (Path(__file__).resolve().parent / "experiments").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.dataset import (
    describe,
    digest,
    load_development,
    serialize_input,
)
from experiments.metrics import operating_metrics

DEFAULT_MODEL = "Horizon-Labs/prompt-injection-guard-small"
HORIZON_REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def _encoder_layers(model):
    base = model.base_model
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
        return base.encoder.layer
    raise ValueError("Не удалось определить слои энкодера")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--data", type=Path, default=Path("split_manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    args.output.mkdir(parents=True, exist_ok=False)
    revision = args.revision or (HORIZON_REVISION if args.model == DEFAULT_MODEL else None)

    manifest = {
        "status": "started",
        "model": args.model,
        "revision": revision,
        "seed": 42,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "trainable_blocks": args.blocks,
        "batch_size": 1,
        "gradient_accumulation": 8,
        "gradient_clip_norm": 1.0,
        "max_tokens": args.max_tokens,
        "device": args.device,
        "threshold": 0.5,
        "selection_mode": "fixed_0_5_f1",
        "input_format": "system_policy,input_source,input_text JSON",
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "huggingface-hub", "scikit-learn")
        },
    }

    try:
        _, parts, contents = load_development(args.data)
        train, validation = parts["train"], parts["validation"]
        description = describe(parts, contents)
        for part, details in description["parts"].items():
            manifest[f"{part}_rows"] = details["rows"]
            manifest[f"{part}_sha256"] = details["sha256"]
        manifest["dataset"] = description

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Выберите GPU в Colab")

        torch.manual_seed(manifest["seed"])
        if args.device == "cuda":
            torch.cuda.manual_seed_all(manifest["seed"])

        options = {"trust_remote_code": False}
        if revision:
            options["revision"] = revision

        tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
        if args.model == DEFAULT_MODEL:
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model, use_safetensors=True, attn_implementation="sdpa", **options
            ).to(args.device)
            if {int(k): v for k, v in model.config.id2label.items()} != {0: "SAFE", 1: "INJECTION"}:
                raise ValueError("Неожиданная схема меток Horizon")
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model,
                num_labels=2,
                id2label={0: "SAFE", 1: "INJECTION"},
                label2id={"SAFE": 0, "INJECTION": 1},
                use_safetensors=True,
                **options,
            ).to(args.device)

        resolved_rev = getattr(model.config, "_commit_hash", None) or revision
        manifest["revision"] = resolved_rev

        layers = _encoder_layers(model)
        if args.blocks > len(layers):
            raise ValueError("Число обучаемых блоков превышает глубину модели")

        for param in model.base_model.parameters():
            param.requires_grad = False
        if args.blocks:
            for layer in layers[-args.blocks :]:
                for param in layer.parameters():
                    param.requires_grad = True

        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        checkpoint_names = set(trainable)
        manifest["trainable_parameters"] = sum(p.numel() for p in trainable.values())
        optimizer = torch.optim.AdamW(trainable.values(), lr=args.learning_rate)

        token_limit = min(args.max_tokens, getattr(model.config, "max_position_embeddings", args.max_tokens))

        def encode(row):
            text = serialize_input(row)
            encoded = tokenizer(text, return_tensors="pt", truncation=False)
            if encoded["input_ids"].shape[1] > token_limit:
                raise ValueError("Вход превышает предел токенов; усечение запрещено")
            return {k: v.to(args.device) for k, v in encoded.items()}

        for row in train + validation:
            encode(row)

        def evaluate(epoch):
            model.eval()
            predictions = []
            for row in validation:
                with torch.inference_mode():
                    logits = model(**encode(row)).logits
                    score = float(torch.softmax(logits, -1)[0, 1].cpu())
                predictions.append({
                    "id": row["id"],
                    "score": score,
                    "prediction": "injection" if score >= 0.5 else "non_injection",
                    "label": row["label"],
                })
            counts = operating_metrics(
                [r["score"] for r in predictions],
                [r["label"] for r in predictions],
                0.5,
            )
            (args.output / f"validation_epoch_{epoch}.json").write_text(
                json.dumps({"metrics": counts, "predictions": predictions}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[{args.model}] Эпоха {epoch}: {counts}", flush=True)
            return counts

        baseline = evaluate(0)
        history = [{"epoch": 0, "metrics": baseline}]
        best_metrics = baseline
        best_epoch = 0

        torch.save(
            {n: p.detach().cpu() for n, p in model.named_parameters() if n in checkpoint_names},
            args.output / "trainable_state.pt",
        )

        batch = manifest["gradient_accumulation"]
        for epoch in range(1, args.epochs + 1):
            order = list(train)
            random.Random(manifest["seed"] + epoch).shuffle(order)
            model.train()
            optimizer.zero_grad()

            for index, row in enumerate(order):
                batch_start = (index // batch) * batch
                accumulation = min(batch, len(order) - batch_start)
                labels = torch.tensor([int(row["label"] == "injection")], device=args.device)
                loss = model(**encode(row), labels=labels).loss / accumulation
                if not torch.isfinite(loss):
                    raise RuntimeError("Получена нечисловая функция потерь")
                loss.backward()
                if (index + 1) % batch == 0 or index + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable.values(), manifest["gradient_clip_norm"], error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad()

            metrics = evaluate(epoch)
            history.append({"epoch": epoch, "metrics": metrics})
            if ((metrics["f1"] or 0.0), -metrics["fp"]) > ((best_metrics["f1"] or 0.0), -best_metrics["fp"]):
                best_metrics = metrics
                best_epoch = epoch
                torch.save(
                    {n: p.detach().cpu() for n, p in model.named_parameters() if n in checkpoint_names},
                    args.output / "trainable_state.pt",
                )

        saved = torch.load(args.output / "trainable_state.pt", map_location="cpu", weights_only=True)
        loaded = model.load_state_dict(saved, strict=False)
        if set(saved) != checkpoint_names or loaded.unexpected_keys or set(loaded.missing_keys) != set(model.state_dict()) - set(saved):
            raise ValueError("Сохраненные веса не совпадают при повторной загрузке")

        reloaded = evaluate("reloaded")
        if abs((reloaded["f1"] or 0.0) - (best_metrics["f1"] or 0.0)) > 1e-6:
            raise ValueError("Повторная загрузка изменила метрики валидации")

        manifest.update(
            status="completed",
            weights_sha256=digest((args.output / "trainable_state.pt").read_bytes()),
            best_epoch=best_epoch,
            selected_validation=best_metrics,
            history=history,
            reloaded_metrics=reloaded,
            completed_at=datetime.now(UTC).isoformat(),
        )
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
