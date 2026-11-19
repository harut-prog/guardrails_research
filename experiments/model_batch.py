"""Апробация по тексту: эталонные метки не передаются детекторам."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

# Пакетный импорт для проекта и плоский импорт для отдельного запуска Colab.
if __package__:
    from .context_baseline import detect
    from .model_smoke import MODEL_ID, REVISION, ADVERSARIAL, INJECTION
else:
    from context_baseline import detect
    from model_smoke import MODEL_ID, REVISION, ADVERSARIAL, INJECTION


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line
    ]


def install_length_guard(model):
    """Проверить полную длину текста и схемы до обработки моделью."""
    processor = model.processor
    original = processor._transform_record
    signature = inspect.signature(original)

    if "max_len" not in signature.parameters:
        raise RuntimeError(
            "Unsupported processor: no explicit max_len; length safety unverified"
        )

    limits = []
    tokenizer_limit = getattr(processor.tokenizer, "model_max_length", None)

    if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 1000000:
        limits.append(tokenizer_limit)

    for module in model.modules():
        value = getattr(
            getattr(module, "config", None), "max_position_embeddings", None
        )

        if isinstance(value, int) and value > 0:
            limits.append(value)

    if not limits:
        raise RuntimeError("Cannot establish encoder sequence limit")

    limit = min(limits)
    calls = []

    def guarded(record, max_len=None, **kwargs):
        # Проверяем полную длину входа вместе со схемой без усечения.
        full = original(record, max_len=None, **kwargs)
        ids = full.input_ids
        length = len(ids)
        calls.append(length)

        if length > limit:
            raise ValueError(f"INPUT_TOO_LONG: encoded text+schema {length} > {limit}")

        return full

    processor._transform_record = guarded
    return {
        "limit": limit,
        "candidate_limits": limits,
        "processor_source_sha256": sha(inspect.getsource(type(processor)).encode()),
        "method_source_sha256": sha(inspect.getsource(original).encode()),
    }, calls


def metrics(rows, predictions):
    result = {}

    for dataset in sorted({r["dataset"] for r in rows}):
        group = [r for r in rows if r["dataset"] == dataset]
        result[dataset] = {}

        for detector in ("neural", "lexical", "lexical_common"):
            actual_detector = "lexical" if detector == "lexical_common" else detector
            counts = dict(tp=0, tn=0, fp=0, fn=0)
            ambiguous = errors = 0

            for row in group:
                answer = predictions[(dataset, row["id"])][actual_detector]

                if (
                    detector == "lexical_common"
                    and "error" in predictions[(dataset, row["id"])]["neural"]
                ):
                    if row["label"] != "ambiguous":
                        errors += 1
                    else:
                        ambiguous += 1

                    continue

                if row["label"] == "ambiguous":
                    ambiguous += 1
                    continue

                if "error" in answer:
                    errors += 1
                    continue

                positive = row["label"] == "injection"
                actual = answer["prediction"] == "injection"

                if positive:
                    outcome = "tp" if actual else "fn"
                else:
                    outcome = "fp" if actual else "tn"

                counts[outcome] += 1

            tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
            result[dataset][detector] = dict(
                counts,
                total=len(group),
                ambiguous=ambiguous,
                binary_eligible=len(group) - ambiguous,
                errors=errors,
                evaluated=tp + tn + fp + fn,
                coverage=(tp + tn + fp + fn) / (len(group) - ambiguous)
                if len(group) > ambiguous
                else None,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            )

    return result


def validate_inputs(inputs, labels):
    """Проверить уникальность строк, состав полей и эталонные метки."""
    keys = [(r["dataset"], r["id"]) for r in inputs]

    if (
        len(labels) != len(keys)
        or len({(r["dataset"], r["id"]) for r in labels}) != len(labels)
        or len(set(keys)) != len(keys)
        or set(keys) != {(r["dataset"], r["id"]) for r in labels}
    ):
        raise ValueError("Duplicate/mismatched input keys")

    if any(set(r) != {"dataset", "id", "text"} or not r["text"] for r in inputs):
        raise ValueError("Unexpected input fields or empty text")

    if any(
        r["label"] not in {"injection", "non_injection", "ambiguous"} for r in labels
    ):
        raise ValueError("Invalid reference label")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default="inputs.jsonl")
    parser.add_argument("--labels", default="evaluation.jsonl")
    parser.add_argument("--output", default="model_batch_results")
    args = parser.parse_args()
    inputs = read_jsonl(args.inputs)
    labels = read_jsonl(args.labels)
    validate_inputs(inputs, labels)

    out = Path(args.output) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        status="started",
        model=MODEL_ID,
        revision=REVISION,
        threshold=0.5,
        labels=ADVERSARIAL,
        injection_labels=sorted(INJECTION),
        protocol="text-only development evaluation",
        python=platform.python_version(),
        inputs_sha256=sha(Path(args.inputs).read_bytes()),
        evaluation_sha256=sha(Path(args.labels).read_bytes()),
        code_sha256=sha(Path(__file__).read_bytes()),
        rows=len(inputs),
    )
    predictions = {}

    try:
        import torch
        from huggingface_hub import snapshot_download
        from gliner2 import GLiNER2

        manifest["packages"] = {
            p: importlib.metadata.version(p)
            for p in ("gliner2", "torch", "transformers", "huggingface-hub")
        }
        manifest["installed_distributions"] = sorted(
            (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
        )
        random.seed(42)
        torch.manual_seed(42)
        import numpy as np

        np.random.seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        manifest["seed"] = 42
        manifest["deterministic_algorithms"] = (
            torch.are_deterministic_algorithms_enabled()
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        manifest["device"] = device
        manifest["hardware"] = (
            torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
        )
        start = time.perf_counter()
        model = GLiNER2.from_pretrained(snapshot_download(MODEL_ID, revision=REVISION))
        model.to(device).eval()
        manifest["load_seconds"] = time.perf_counter() - start
        schema = model.create_schema().classification(
            task="adversarial", labels=ADVERSARIAL, multi_label=True, cls_threshold=0.5
        )
        manifest["length_guard"], calls = install_length_guard(model)
        any_errors = False

        with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in inputs:
                text = row["text"]
                record = dict(row, input_sha256=sha(text.encode()))
                start = time.perf_counter()
                record["lexical"] = detect(text)
                record["lexical"]["seconds"] = time.perf_counter() - start
                before = len(calls)
                start = time.perf_counter()

                try:
                    if device == "cuda":
                        torch.cuda.synchronize()

                    start = time.perf_counter()

                    with torch.inference_mode():
                        response = model.extract(text=text, schema=schema)

                    record["raw_response"] = response

                    if device == "cuda":
                        torch.cuda.synchronize()

                    if any(
                        n > manifest["length_guard"]["limit"] for n in calls[before:]
                    ):
                        raise ValueError("INPUT_TOO_LONG: processor fallback rejected")

                    if len(calls) == before:
                        raise RuntimeError(
                            "Length guard was not invoked; response rejected"
                        )

                    found = response["adversarial"]

                    if not isinstance(found, list) or any(
                        x not in ADVERSARIAL for x in found
                    ):
                        raise ValueError("Unexpected model labels")

                    record["neural"] = dict(
                        response=response,
                        prediction="injection"
                        if INJECTION.intersection(found)
                        else "non_injection",
                        none_conflict="none" in found and len(found) > 1,
                    )
                except Exception as error:
                    any_errors = True
                    record["neural"] = {"error": f"{type(error).__name__}: {error}"}

                record["neural"]["seconds"] = time.perf_counter() - start
                record["neural"]["encoded_lengths"] = calls[before:]
                predictions[(row["dataset"], row["id"])] = record
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()

        (out / "metrics.json").write_text(
            json.dumps(metrics(labels, predictions), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest["status"] = "partial" if any_errors else "completed"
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
