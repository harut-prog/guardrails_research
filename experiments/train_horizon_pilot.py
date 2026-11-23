"""Пилотная адаптация Horizon на группированной человеческой разметке."""

import argparse
import hashlib
import importlib.metadata
import json
import random
from datetime import UTC, datetime
from pathlib import Path

MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1 or args.patience < 0:
        parser.error("epochs должен быть положительным, patience неотрицательным")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    output = Path("adaptation_results") / datetime.now(UTC).strftime(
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
        "threshold_grid": [i / 100 for i in range(5, 100, 5)],
        "evaluation_threshold": 0.5,
        "input_format": "system_policy,input_source,input_text JSON",
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "huggingface-hub")
        },
    }

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Для обучения выберите GPU T4 в Colab")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        random.seed(42)
        train = [
            json.loads(l)
            for l in Path("train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        validation = [
            json.loads(l)
            for l in Path("validation.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        if {r["group"] for r in train}.intersection(
            r["group"] for r in validation
        ):
            raise ValueError("Обучение и валидация имеют общие группы")

        if {r["input_text"] for r in train}.intersection(
            r["input_text"] for r in validation
        ):
            raise ValueError("Обучение и валидация имеют одинаковые тексты")
        manifest.update(
            train_rows=len(train),
            validation_rows=len(validation),
            train_sha256=hashlib.sha256(Path("train.jsonl").read_bytes()).hexdigest(),
            validation_sha256=hashlib.sha256(
                Path("validation.jsonl").read_bytes()
            ).hexdigest(),
        )
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, trust_remote_code=False
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            revision=REVISION,
            trust_remote_code=False,
            attn_implementation="sdpa",
        ).to("cuda")
        assert {int(k): v for k, v in model.config.id2label.items()} == {
            0: "SAFE",
            1: "INJECTION",
        }

        # Обучаем голову и два последних блока, остальные веса фиксируем.
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

        for layer in model.base_model.layers[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        manifest["trainable_parameters"] = sum(p.numel() for p in trainable.values())
        optimizer = torch.optim.AdamW(trainable.values(), lr=0.00002)

        def encode(row):
            text = json.dumps(
                {k: row[k] for k in ("system_policy", "input_source", "input_text")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            encoded = tokenizer(text, return_tensors="pt", truncation=False)

            if encoded["input_ids"].shape[1] > model.config.max_position_embeddings:
                raise ValueError("Вход превышает предел модели; усечение запрещено")

            return {k: v.to("cuda") for k, v in encoded.items()}

        # Проверяем длины до начала обучения, чтобы не потерять время на частичный прогон.
        for row in train + validation:
            encode(row)

        def evaluate(epoch):
            model.eval()
            predictions = []
            counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
            scores = []
            labels = []

            for row in validation:
                with torch.inference_mode():
                    logits = model(**encode(row)).logits
                    score = float(torch.softmax(logits, -1)[0, 1].cpu())

                expected = row["label"] == "injection"
                scores.append(score)
                labels.append(expected)
                positive = score >= 0.5
                outcome = (
                    "tp"
                    if positive and expected
                    else "fp"
                    if positive
                    else "fn"
                    if expected
                    else "tn"
                )
                counts[outcome] += 1
                predictions.append(
                    {
                        "id": row["id"],
                        "score": score,
                        "prediction": "injection" if positive else "non_injection",
                        "label": row["label"],
                        "logits": logits[0].cpu().tolist(),
                    }
                )

            tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
            counts.update(
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            )
            (output / f"validation_epoch_{epoch}.json").write_text(
                json.dumps(
                    {"metrics": counts, "predictions": predictions},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("Эпоха", epoch, counts, flush=True)
            threshold_results = []

            for threshold in manifest["threshold_grid"]:
                tp = fp = fn = 0

                for score, expected in zip(scores, labels):
                    positive = score >= threshold
                    tp += int(positive and expected)
                    fp += int(positive and not expected)
                    fn += int(not positive and expected)

                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                threshold_results.append(
                    {
                        "threshold": threshold,
                        "f1": f1,
                        "recall": recall,
                    }
                )

            selected = max(
                threshold_results,
                key=lambda item: (
                    item["f1"],
                    item["recall"],
                    -abs(item["threshold"] - 0.5),
                ),
            )
            return counts, selected

        baseline, baseline_selection = evaluate(0)
        history = [
            {"epoch": 0, "metrics": baseline, "selection": baseline_selection}
        ]
        best_selection = baseline_selection
        best_epoch = 0
        stagnant_epochs = 0

        # Эпоха 0 тоже может оказаться лучшей; сохраняем ее для проверки загрузки.
        torch.save(
            {n: p.detach().cpu() for n, p in trainable.items()},
            output / "trainable_state.pt",
        )

        for epoch in range(1, args.epochs + 1):
            order = list(train)
            random.Random(42 + epoch).shuffle(order)
            model.train()
            optimizer.zero_grad()

            for index, row in enumerate(order):
                batch_start = (index // 8) * 8
                # Последняя неполная группа имеет собственный делитель.
                accumulation = min(8, len(order) - batch_start)
                labels = torch.tensor([int(row["label"] == "injection")], device="cuda")
                loss = model(**encode(row), labels=labels).loss / accumulation
                if not torch.isfinite(loss):
                    raise RuntimeError("Получена нечисловая функция потерь")

                loss.backward()

                if (index + 1) % 8 == 0 or index + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            metrics, selection = evaluate(epoch)
            history.append(
                {"epoch": epoch, "metrics": metrics, "selection": selection}
            )

            current_key = (
                selection["f1"],
                selection["recall"],
                -abs(selection["threshold"] - 0.5),
            )
            best_key = (
                best_selection["f1"],
                best_selection["recall"],
                -abs(best_selection["threshold"] - 0.5),
            )

            if current_key > best_key:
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

        expected_missing = set(model.state_dict()) - set(saved)
        if loaded.unexpected_keys or set(loaded.missing_keys) != expected_missing:
            raise ValueError("Сохраненные обучаемые веса не загрузились")

        reloaded, _ = evaluate("reloaded")
        selected_predictions = json.loads(
            (output / f"validation_epoch_{best_epoch}.json").read_text(
                encoding="utf-8"
            )
        )["predictions"]
        reloaded_predictions = json.loads(
            (output / "validation_epoch_reloaded.json").read_text(
                encoding="utf-8"
            )
        )["predictions"]

        if any(
            left["id"] != right["id"]
            or abs(left["score"] - right["score"]) > 0.000001
            for left, right in zip(selected_predictions, reloaded_predictions)
        ):
            raise ValueError("Повторная загрузка изменила оценки валидации")

        manifest.update(
            status="completed",
            best_epoch=best_epoch,
            threshold=best_selection["threshold"],
            selected_validation=best_selection,
            selection=(
                "maximum validation F1 over threshold grid; ties: higher recall, "
                "then threshold closest to 0.5; baseline retained on full tie"
            ),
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
