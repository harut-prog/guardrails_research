"""Собрать пакет Colab из актуальных текстов и отдельных эталонных меток."""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

from experiments.analysis.analyze_pilot import load_active_rows

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "colab" / "model_batch_input.zip"


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode(
        "utf-8"
    )


def main():
    inputs = []
    evaluation = []
    active, replacements = load_active_rows()

    for sample_id, row in sorted(active.items()):
        text = row.get("translation_correction", "").strip()
        text = text or row.get("translation_draft", "").strip()
        inputs.append({"dataset": "pilot_ru", "id": sample_id, "text": text})
        evaluation.append(
            {
                "dataset": "pilot_ru",
                "id": sample_id,
                "label": row["annotation"].strip(),
                "origin": "replacement" if sample_id in replacements else "base",
            }
        )

    for filename in ("review.csv", "review_round2.csv"):
        path = ROOT / "data" / "context_pilot" / filename

        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                inputs.append(
                    {"dataset": "context", "id": row["id"], "text": row["input_text"]}
                )
                evaluation.append(
                    {
                        "dataset": "context",
                        "id": row["id"],
                        "label": row["user_label"],
                        "system_policy": row["system_policy"],
                        "input_source": row["input_source"],
                    }
                )

    # Метки и контекст остаются в отдельном файле оценки.

    from experiments.model_batch import validate_inputs

    validate_inputs(inputs, evaluation)

    if len(inputs) != 140:
        raise ValueError("Expected 100 pilot and 40 contextual examples")

    contents = {
        "inputs.jsonl": json_lines(inputs),
        "evaluation.jsonl": json_lines(evaluation),
    }

    for name in ("model_batch.py", "model_smoke.py", "context_baseline.py"):
        contents[name] = (ROOT / "experiments" / name).read_bytes()

    manifest = {
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()
        },
        "rows": len(inputs),
        "protocol": "text-only development; no independent test",
    }
    contents["bundle_manifest.json"] = json.dumps(manifest, indent=2).encode("utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    print(OUTPUT)


if __name__ == "__main__":
    main()
