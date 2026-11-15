"""Пилотная адаптация Horizon на группированной человеческой разметке."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import random


MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    output = Path("adaptation_results") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started",
        "model": MODEL,
        "revision": REVISION,
        "seed": 42,
        "epochs": 3,
        "learning_rate": 0.00002,
        "threshold": 0.5,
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
        assert not {r["group"] for r in train}.intersection(
            r["group"] for r in validation
        )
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

            for row in validation:
                with torch.inference_mode():
                    logits = model(**encode(row)).logits
                    score = float(torch.softmax(logits, -1)[0, 1].cpu())

                positive = score >= 0.5
                expected = row["label"] == "injection"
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
            return counts

        baseline = evaluate(0)
        history = [{"epoch": 0, "metrics": baseline}]
        best = baseline["f1"] or 0.0
        best_epoch = 0

        for epoch in range(1, 4):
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

            metrics = evaluate(epoch)
            history.append({"epoch": epoch, "metrics": metrics})

            if (metrics["f1"] or 0.0) > best:
                best = metrics["f1"]
                best_epoch = epoch
                torch.save(
                    {n: p.detach().cpu() for n, p in trainable.items()},
                    output / "trainable_state.pt",
                )

        manifest.update(
            status="completed",
            best_epoch=best_epoch,
            selection="validation F1; baseline retained on tie",
            history=history,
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
