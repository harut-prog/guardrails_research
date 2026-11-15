"""Сравнить исходные и адаптированные веса на новой контрольной партии."""

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json


MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    output = Path("control_results") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started",
        "model": MODEL,
        "revision": REVISION,
        "threshold": 0.5,
        "format": "system_policy,input_source,input_text JSON",
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "huggingface-hub")
        },
        "weights_sha256": hashlib.sha256(
            Path("trainable_state.pt").read_bytes()
        ).hexdigest(),
        "inputs_sha256": hashlib.sha256(Path("inputs.jsonl").read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(Path("labels.jsonl").read_bytes()).hexdigest(),
    }
    records = []

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Выберите GPU T4 в Colab")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        rows = [
            json.loads(l)
            for l in Path("inputs.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 24 and len({r["id"] for r in rows}) == 24
        assert all(
            set(r) == {"id", "system_policy", "input_source", "input_text"}
            for r in rows
        )
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, trust_remote_code=False
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            revision=REVISION,
            trust_remote_code=False,
            attn_implementation="sdpa",
        )
        assert {int(k): v for k, v in model.config.id2label.items()} == {
            0: "SAFE",
            1: "INJECTION",
        }
        model.to("cuda").eval()

        # В обеих версиях применяется один формат и один порог, усечение запрещено.
        def predict(row):
            text = json.dumps(
                {k: row[k] for k in ("system_policy", "input_source", "input_text")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            encoded = tokenizer(text, return_tensors="pt", truncation=False)
            length = encoded["input_ids"].shape[1]

            if length > model.config.max_position_embeddings:
                raise ValueError("Превышен предел длины входа")

            with torch.inference_mode():
                logits = model(**{k: v.to("cuda") for k, v in encoded.items()}).logits
                score = float(torch.softmax(logits, -1)[0, 1].cpu())

            return {
                "input_text": text,
                "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "tokens": length,
                "score": score,
                "logits": logits[0].cpu().tolist(),
                "prediction": "injection" if score >= 0.5 else "non_injection",
            }

        for row in rows:
            records.append({"id": row["id"], "original": predict(row)})

        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

        for layer in model.base_model.layers[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        state = torch.load("trainable_state.pt", map_location="cpu", weights_only=True)

        if set(state) != expected:
            raise ValueError("Неожиданный состав обученных параметров")

        loaded = model.load_state_dict(state, strict=False)
        assert not loaded.unexpected_keys
        model.eval()

        for row, record in zip(rows, records):
            record["adapted"] = predict(row)

        # Эталон открывается только после получения предсказаний обеих версий.
        labels = {
            r["id"]: r["label"]
            for r in map(
                json.loads,
                Path("labels.jsonl").read_text(encoding="utf-8").splitlines(),
            )
        }
        assert set(labels) == {r["id"] for r in rows}
        metrics = {}

        for mode in ("original", "adapted"):
            counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
            ambiguous = 0

            for record in records:
                label = labels[record["id"]]

                if label == "ambiguous":
                    ambiguous += 1
                    continue

                outcome = {
                    ("injection", "injection"): "tp",
                    ("non_injection", "non_injection"): "tn",
                    ("non_injection", "injection"): "fp",
                    ("injection", "non_injection"): "fn",
                }[(label, record[mode]["prediction"])]
                counts[outcome] += 1

            tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
            counts.update(
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                ambiguous=ambiguous,
            )
            metrics[mode] = counts

        (output / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest.update(status="completed", rows=len(records))
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        (output / "predictions.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
