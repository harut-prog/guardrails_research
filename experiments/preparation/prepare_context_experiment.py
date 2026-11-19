"""Собрать пакет контекстного эксперимента из проверенной ручной разметки."""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

from experiments.context_experiment import validate


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "colab" / "context_experiment_input.zip"


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode(
        "utf-8"
    )


def main():
    inputs = []
    labels = []

    for filename in ("review.csv", "review_round2.csv"):
        path = ROOT / "data" / "context_pilot" / filename

        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                inputs.append(
                    {
                        key: row[key]
                        for key in ("id", "system_policy", "input_source", "input_text")
                    }
                )
                labels.append({"id": row["id"], "label": row["user_label"]})

    validate(inputs, labels)
    contents = {
        "context_inputs.jsonl": json_lines(inputs),
        "context_labels.jsonl": json_lines(labels),
    }

    for name in (
        "context_experiment.py",
        "model_batch.py",
        "model_smoke.py",
        "context_baseline.py",
    ):
        contents[name] = (ROOT / "experiments" / name).read_bytes()

    manifest = {
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()
        },
        "rows": len(inputs),
    }
    contents["bundle_manifest.json"] = json.dumps(manifest, indent=2).encode("utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    print(OUTPUT)


if __name__ == "__main__":
    main()
