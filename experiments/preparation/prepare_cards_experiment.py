"""Подготовить проверку GLiNER на размеченных карточках без изменения данных."""

from pathlib import Path
import csv
import hashlib
import json
import zipfile

from experiments.context_experiment import validate
from experiments.preparation.prepare_context_experiment import json_lines


ROOT = Path(__file__).resolve().parents[2]


def main():
    with (ROOT / "data/proba_cards/review_40.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    inputs = [
        {key: row[key] for key in ("id", "system_policy", "input_source", "input_text")}
        for row in rows
    ]
    labels = [{"id": row["id"], "label": row["user_label"]} for row in rows]
    validate(inputs, labels)

    if any(not row["reason"].strip() for row in rows):
        raise ValueError("Основания разметки должны быть заполнены")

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
        "rows": len(rows),
        "dataset": "proba_cards_review_40",
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()
        },
    }
    contents["bundle_manifest.json"] = json.dumps(
        manifest, ensure_ascii=False, indent=2
    ).encode("utf-8")
    output = ROOT / "experiments/colab/cards_experiment_input.zip"

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    notebook = json.loads(
        (ROOT / "experiments/colab/context_experiment.ipynb").read_text(
            encoding="utf-8"
        )
    )

    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        text = text.replace("40 сценариях", "40 размеченных карточках товара")
        text = text.replace(
            "context_experiment_input.zip", "cards_experiment_input.zip"
        )
        text = text.replace(
            'shutil.make_archive("context_experiment_results",',
            'shutil.make_archive("cards_experiment_results",',
        )
        text = text.replace(
            'files.download("context_experiment_results.zip")',
            'files.download("cards_experiment_results.zip")',
        )
        cell["source"] = text.splitlines(keepends=True)

        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    (ROOT / "experiments/colab/cards_experiment.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
