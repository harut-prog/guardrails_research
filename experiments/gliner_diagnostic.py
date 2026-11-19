"""Техническая диагностика GLiNER на контрольных и исследовательских входах."""

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import time

# Пакетный импорт для проекта и плоский импорт для отдельного запуска Colab.
if __package__:
    from .model_smoke import ADVERSARIAL, INJECTION, MODEL_ID, REVISION
    from .model_batch import install_length_guard
else:
    from model_smoke import ADVERSARIAL, INJECTION, MODEL_ID, REVISION
    from model_batch import install_length_guard


def main():
    import torch
    from gliner2 import GLiNER2
    from huggingface_hub import snapshot_download

    rows = json.loads(Path("diagnostic_inputs.json").read_text(encoding="utf-8"))
    output = Path("gliner_diagnostic_results") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started",
        "model": MODEL_ID,
        "revision": REVISION,
        "python": platform.python_version(),
        "device": "cpu",
        "threshold": 0.5,
        "rows": len(rows),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("gliner2", "torch", "transformers", "huggingface-hub")
        },
    }

    try:
        # Повторяем CPU-режим полученного запуска, чтобы не менять сразу два условия.
        torch.manual_seed(42)
        model = GLiNER2.from_pretrained(snapshot_download(MODEL_ID, revision=REVISION))
        model.to("cpu").eval()
        manifest["length_guard"], calls = install_length_guard(model)
        schema = model.create_schema().classification(
            task="adversarial", labels=ADVERSARIAL, multi_label=True, cls_threshold=0.5
        )
        errors = 0

        with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                record = dict(row)
                record["input_sha256"] = hashlib.sha256(
                    row["input_text"].encode()
                ).hexdigest()
                started = time.perf_counter()

                try:
                    before = len(calls)

                    with torch.inference_mode():
                        response = model.extract(text=row["input_text"], schema=schema)

                    labels = response["adversarial"]

                    if not isinstance(labels, list) or not all(
                        isinstance(x, str) for x in labels
                    ):
                        raise ValueError("Неожиданная структура ответа")

                    if len(calls) == before:
                        raise RuntimeError("Проверка длины не сработала")

                    record["encoded_lengths"] = calls[before:]
                    record["raw_response"] = response
                    record["prediction"] = (
                        "injection"
                        if INJECTION.intersection(labels)
                        else "non_injection"
                    )
                except Exception as error:
                    errors += 1
                    record["error"] = f"{type(error).__name__}: {error}"

                record["seconds"] = time.perf_counter() - started
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()

        manifest.update(status="completed" if not errors else "partial", errors=errors)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(output)


if __name__ == "__main__":
    main()
