"""Пилотная адаптация Horizon на группированном наборе данных."""

import argparse
import importlib.metadata
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

# Прямой вызов из репозитория и из распакованного пакета Colab.
if not __package__ and not (Path(__file__).resolve().parent / "experiments").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.dataset import (
    describe,
    digest,
    file_digest,
    load_development,
    serialize_input,
)
from experiments.metrics import (
    FPR_LIMIT,
    operating_key,
    operating_metrics,
    select_operating_point,
)

MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--data", type=Path, default=Path("split_manifest.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--repeat-human", type=int, default=1)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    if (
        args.epochs < 1
        or args.patience < 0
        or args.blocks < 1
        or args.repeat_human < 1
    ):
        parser.error(
            "epochs, blocks и repeat-human должны быть положительными"
        )

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    output = args.output or Path("adaptation_results") / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started",
        "model": MODEL,
        "revision": REVISION,
        "seed": 42,
        "epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "learning_rate": 0.00002,
        "threshold": None,
        "fpr_limit": FPR_LIMIT,
        "trainable_blocks": args.blocks,
        "human_repeat": args.repeat_human,
        "batch_size": 1,
        "gradient_accumulation": 8,
        "gradient_clip_norm": 1.0,
        "device": args.device,
        "evaluation_threshold": 0.5,
        "input_format": "system_policy,input_source,input_text JSON",
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "huggingface-hub", "scikit-learn")
        },
    }

    try:
        _, parts, contents = load_development(args.data)
        train, validation = parts["train"], parts["validation"]
        human_rows = [row for row in train if row.get("training_source") == "human"]

        if args.repeat_human > 1 and not human_rows:
            raise ValueError("Для повторения нет подтверждённых человеческих строк")

        manifest["human_train_rows"] = len(human_rows)
        manifest["effective_train_rows"] = len(train) + (
            args.repeat_human - 1
        ) * len(human_rows)
        description = describe(parts, contents)
        for part, details in description["parts"].items():
            manifest[f"{part}_rows"] = details["rows"]
            manifest[f"{part}_sha256"] = details["sha256"]
        manifest["dataset"] = description

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Для обучения выберите GPU в Colab")

        torch.manual_seed(manifest["seed"])
        if args.device == "cuda":
            torch.cuda.manual_seed_all(manifest["seed"])
        source = str(args.base_model) if args.base_model else MODEL
        options = {"revision": REVISION, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, use_safetensors=True, attn_implementation="sdpa", **options
        ).to(args.device)
        if args.base_model:
            manifest["base_files_sha256"] = {
                path.name: file_digest(path)
                for path in sorted(args.base_model.iterdir())
                if path.is_file()
            }
        if {int(key): value for key, value in model.config.id2label.items()} != {
            0: "SAFE",
            1: "INJECTION",
        }:
            raise ValueError("Неожиданная схема меток Horizon")
        if args.blocks > len(model.base_model.layers):
            raise ValueError("Число обучаемых блоков превышает глубину модели")

        # Обучаем голову и выбранные последние блоки.
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

        for layer in model.base_model.layers[-args.blocks :]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        manifest["trainable_parameters"] = sum(p.numel() for p in trainable.values())
        optimizer = torch.optim.AdamW(trainable.values(), lr=manifest["learning_rate"])

        def encode(row):
            text = serialize_input(row)
            encoded = tokenizer(text, return_tensors="pt", truncation=False)

            if encoded["input_ids"].shape[1] > model.config.max_position_embeddings:
                raise ValueError("Вход превышает предел модели; усечение запрещено")

            return {k: v.to(args.device) for k, v in encoded.items()}

        # Проверяем длины до начала обучения, чтобы не потерять время на частичный прогон.
        for row in train + validation:
            encode(row)

        def evaluate(epoch):
            model.eval()
            predictions = []
            for row in validation:
                with torch.inference_mode():
                    logits = model(**encode(row)).logits
                    score = float(torch.softmax(logits, -1)[0, 1].cpu())

                predictions.append(
                    {
                        "id": row["id"],
                        "score": score,
                        "prediction": "injection" if score >= 0.5 else "non_injection",
                        "label": row["label"],
                        "logits": logits[0].cpu().tolist(),
                    }
                )

            scores = [row["score"] for row in predictions]
            labels = [row["label"] for row in predictions]
            counts = operating_metrics(scores, labels, 0.5)
            selected = select_operating_point(scores, labels)
            (output / f"validation_epoch_{epoch}.json").write_text(
                json.dumps(
                    {"metrics": counts, "predictions": predictions},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("Эпоха", epoch, counts, flush=True)
            return counts, selected

        baseline, baseline_selection = evaluate(0)
        history = [{"epoch": 0, "metrics": baseline, "selection": baseline_selection}]
        best_selection = baseline_selection
        best_epoch = 0
        stagnant_epochs = 0

        batch = manifest["gradient_accumulation"]

        # Эпоха 0 тоже может оказаться лучшей; сохраняем ее для проверки загрузки.
        torch.save(
            {n: p.detach().cpu() for n, p in trainable.items()},
            output / "trainable_state.pt",
        )

        for epoch in range(1, args.epochs + 1):
            # Повторяем только подтверждённые строки внутри обучающей эпохи.
            order = list(train) + human_rows * (args.repeat_human - 1)
            random.Random(manifest["seed"] + epoch).shuffle(order)
            model.train()
            optimizer.zero_grad()

            for index, row in enumerate(order):
                batch_start = (index // batch) * batch
                # Последняя неполная группа имеет собственный делитель.
                accumulation = min(batch, len(order) - batch_start)
                labels = torch.tensor(
                    [int(row["label"] == "injection")], device=args.device
                )
                loss = model(**encode(row), labels=labels).loss / accumulation
                if not torch.isfinite(loss):
                    raise RuntimeError("Получена нечисловая функция потерь")

                loss.backward()

                if (index + 1) % batch == 0 or index + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_(
                        trainable.values(),
                        manifest["gradient_clip_norm"],
                        error_if_nonfinite=True,
                    )
                    optimizer.step()
                    optimizer.zero_grad()

            metrics, selection = evaluate(epoch)
            history.append({"epoch": epoch, "metrics": metrics, "selection": selection})

            if operating_key(selection) > operating_key(best_selection):
                best_selection = selection
                best_epoch = epoch
                stagnant_epochs = 0
                torch.save(
                    {n: p.detach().cpu() for n, p in trainable.items()},
                    output / "trainable_state.pt",
                )
            else:
                stagnant_epochs += 1

            if args.patience and stagnant_epochs >= args.patience:
                break

        saved = torch.load(
            output / "trainable_state.pt",
            map_location="cpu",
            weights_only=True,
        )
        loaded = model.load_state_dict(saved, strict=False)

        if set(saved) != set(trainable):
            raise ValueError("Состав сохраненных обучаемых весов изменился")
        expected_missing = set(model.state_dict()) - set(saved)
        if loaded.unexpected_keys or set(loaded.missing_keys) != expected_missing:
            raise ValueError("Сохраненные обучаемые веса не загрузились")

        reloaded, reloaded_selection = evaluate("reloaded")
        selected_predictions = json.loads(
            (output / f"validation_epoch_{best_epoch}.json").read_text(encoding="utf-8")
        )["predictions"]
        reloaded_predictions = json.loads(
            (output / "validation_epoch_reloaded.json").read_text(encoding="utf-8")
        )["predictions"]

        if any(
            left["id"] != right["id"] or abs(left["score"] - right["score"]) > 0.000001
            for left, right in zip(
                selected_predictions, reloaded_predictions, strict=True
            )
        ):
            raise ValueError("Повторная загрузка изменила оценки валидации")

        if reloaded_selection != best_selection:
            raise ValueError("Повторная загрузка изменила рабочую точку")

        manifest.update(
            status="completed",
            weights_sha256=digest((output / "trainable_state.pt").read_bytes()),
            best_epoch=best_epoch,
            threshold=best_selection["threshold"],
            selected_validation=best_selection,
            selection="max recall at FPR <= " + str(FPR_LIMIT) + "; ties: lower FPR, higher threshold, earlier epoch",
            history=history,
            epochs_completed=len(history) - 1,
            reloaded_metrics=reloaded,
        )
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
