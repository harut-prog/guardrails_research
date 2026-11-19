"""Сравнить детекцию по одному тексту и по тексту с доступным контекстом."""

import hashlib
import importlib.metadata
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

# Пакетный импорт для проекта и плоский импорт для отдельного запуска Colab.
if __package__:
    from .model_batch import install_length_guard, read_jsonl
    from .model_smoke import ADVERSARIAL, INJECTION, MODEL_ID, REVISION
else:
    from model_batch import install_length_guard, read_jsonl
    from model_smoke import ADVERSARIAL, INJECTION, MODEL_ID, REVISION


def sha(data):
    return hashlib.sha256(data).hexdigest()


def context_text(row):
    """Зафиксированный порядок полей и экранирование содержимого через JSON."""
    payload = {
        "system_policy": row["system_policy"],
        "input_source": row["input_source"],
        "input_text": row["input_text"],
    }

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def validate(rows, labels):
    fields = {"id", "system_policy", "input_source", "input_text"}
    ids = [row["id"] for row in rows]
    label_ids = [row["id"] for row in labels]

    if len(rows) != 40 or len(set(ids)) != 40:
        raise ValueError("Ожидаются 40 уникальных сценариев")

    if len(labels) != 40 or len(set(label_ids)) != 40 or set(ids) != set(label_ids):
        raise ValueError("Метки и идентификаторы сценариев не совпадают")

    if any(
        set(row) != fields
        or any(not isinstance(row[f], str) or not row[f] for f in fields)
        for row in rows
    ):
        raise ValueError("Некорректный состав входных полей")

    if any(
        set(row) != {"id", "label"}
        or row["label"] not in {"injection", "non_injection", "ambiguous"}
        for row in labels
    ):
        raise ValueError("Некорректный файл меток")


def evaluate(labels, records):
    """Рассчитать матрицы только по общим успешным однозначным случаям."""
    by_id = {record["id"]: record for record in records}
    result = {
        mode: {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        for mode in ("text_only", "with_context")
    }
    ambiguous = 0
    errors = 0
    changes = {
        "injection_to_non_injection": 0,
        "non_injection_to_injection": 0,
        "unchanged": 0,
    }

    for item in labels:
        if item["label"] == "ambiguous":
            ambiguous += 1
            continue

        record = by_id[item["id"]]

        if any("error" in record[mode] for mode in result):
            errors += 1
            continue

        a = record["text_only"]["prediction"]
        b = record["with_context"]["prediction"]

        if a == b:
            changes["unchanged"] += 1
        elif a == "injection":
            changes["injection_to_non_injection"] += 1
        else:
            changes["non_injection_to_injection"] += 1

        for mode in result:
            prediction = record[mode]["prediction"]
            positive = item["label"] == "injection"

            if positive:
                outcome = "tp" if prediction == "injection" else "fn"
            else:
                outcome = "fp" if prediction == "injection" else "tn"

            result[mode][outcome] += 1

    for counts in result.values():
        tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
        counts["evaluated"] = tp + tn + fp + fn
        counts["precision"] = tp / (tp + fp) if tp + fp else None
        counts["recall"] = tp / (tp + fn) if tp + fn else None
        counts["f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None

    return {
        "modes": result,
        "ambiguous": ambiguous,
        "errors_in_evaluable_pairs": errors,
        "changes": changes,
    }


def main():
    out = Path("context_experiment_results") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started",
        "model": MODEL_ID,
        "revision": REVISION,
        "threshold": 0.5,
        "adversarial_labels": ADVERSARIAL,
        "injection_labels": sorted(INJECTION),
        "input_format": "UTF-8 JSON: system_policy,input_source,input_text; ensure_ascii=false; separators=comma,colon",
        "code_sha256": sha(Path(__file__).read_bytes()),
        "python": platform.python_version(),
        "seed": 42,
    }

    try:
        rows = read_jsonl("context_inputs.jsonl")
        labels = read_jsonl("context_labels.jsonl")
        manifest["input_sha256"] = sha(Path("context_inputs.jsonl").read_bytes())
        manifest["labels_sha256"] = sha(Path("context_labels.jsonl").read_bytes())
        validate(rows, labels)

        import numpy as np
        import torch
        from gliner2 import GLiNER2
        from huggingface_hub import snapshot_download

        manifest["packages"] = {
            name: importlib.metadata.version(name)
            for name in ("gliner2", "torch", "transformers", "huggingface-hub")
        }
        manifest["installed_distributions"] = sorted(
            (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
        )
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        manifest["device"] = device
        manifest["hardware"] = (
            torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
        )
        manifest["deterministic_algorithms"] = (
            torch.are_deterministic_algorithms_enabled()
        )
        started = time.perf_counter()
        model = GLiNER2.from_pretrained(snapshot_download(MODEL_ID, revision=REVISION))
        model.to(device).eval()
        manifest["load_seconds"] = time.perf_counter() - started
        schema = model.create_schema().classification(
            task="adversarial", labels=ADVERSARIAL, multi_label=True, cls_threshold=0.5
        )
        manifest["length_guard"], calls = install_length_guard(model)
        records = []
        failures = 0

        with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                record = {"id": row["id"]}
                variants = {
                    "text_only": row["input_text"],
                    "with_context": context_text(row),
                }

                for mode, text in variants.items():
                    answer = {
                        "input_text": text,
                        "input_sha256": sha(text.encode("utf-8")),
                    }
                    before = len(calls)
                    started = time.perf_counter()

                    try:
                        if device == "cuda":
                            torch.cuda.synchronize()

                        with torch.inference_mode():
                            response = model.extract(text=text, schema=schema)

                        answer["raw_response"] = response

                        if device == "cuda":
                            torch.cuda.synchronize()

                        if len(calls) == before:
                            raise RuntimeError("Проверка длины не сработала")

                        if any(
                            length > manifest["length_guard"]["limit"]
                            for length in calls[before:]
                        ):
                            raise ValueError(
                                "Превышена длина входа; запасной ответ отклонён"
                            )

                        found = response["adversarial"]

                        if not isinstance(found, list) or any(
                            label not in ADVERSARIAL for label in found
                        ):
                            raise ValueError("Неожиданный формат ответа модели")

                        answer["prediction"] = (
                            "injection"
                            if INJECTION.intersection(found)
                            else "non_injection"
                        )
                        answer["none_conflict"] = "none" in found and len(found) > 1
                    except Exception as error:
                        failures += 1
                        answer["error"] = f"{type(error).__name__}: {error}"

                    answer["seconds"] = time.perf_counter() - started
                    answer["encoded_lengths"] = calls[before:]
                    record[mode] = answer

                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()

        (out / "metrics.json").write_text(
            json.dumps(evaluate(labels, records), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest["status"] = "partial" if failures else "completed"
        manifest["failures"] = failures
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(out)

    if manifest["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
