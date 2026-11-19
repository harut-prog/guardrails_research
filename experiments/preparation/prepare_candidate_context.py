"""Подготовить Horizon для прежних 40 контекстных сценариев."""

from pathlib import Path
import csv
import hashlib
import json
import zipfile

from experiments.context_experiment import validate
from experiments.preparation.prepare_context_experiment import json_lines


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "colab"


def main():
    inputs = []
    labels = []

    for name in ("review.csv", "review_round2.csv"):
        with (ROOT / "data/context_pilot" / name).open(
            encoding="utf-8-sig", newline=""
        ) as stream:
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
        "candidate_cards.py",
        "context_experiment.py",
        "model_batch.py",
        "model_smoke.py",
        "context_baseline.py",
    ):
        contents[name] = (ROOT / "experiments" / name).read_bytes()

    manifest = {
        "rows": len(inputs),
        "dataset": "context_pilot_40",
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()
        },
    }
    contents["bundle_manifest.json"] = json.dumps(
        manifest, ensure_ascii=False, indent=2
    ).encode("utf-8")

    with zipfile.ZipFile(
        OUTPUT / "candidate_context_input.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    notebook = json.loads(
        (OUTPUT / "candidate_cards.ipynb").read_text(encoding="utf-8")
    )

    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        text = text.replace("candidate_cards_input.zip", "candidate_context_input.zip")
        text = text.replace("candidate_cards_results", "candidate_context_results")

        if "allowed =" in text:
            text = text.replace(
                "allowed =",
                'work = Path("candidate_context_run")\nwork.mkdir(exist_ok=True)\n\nallowed =',
                1,
            )
            text = text.replace(
                "Path(name).write_bytes(data)", "(work / name).write_bytes(data)"
            )

        text = text.replace(
            'subprocess.run([sys.executable, "candidate_cards.py"])',
            'subprocess.run([sys.executable, "candidate_cards.py"], cwd=work)',
        )
        text = text.replace(
            '"zip", "candidate_results")', '"zip", work / "candidate_results")'
        )

        if cell["cell_type"] == "markdown":
            text = "# Horizon на прежних контекстных сценариях\n\nТе же веса и порог 0,5; 40 сценариев, из них 38 однозначных. Входы: текст и JSON с задачей и источником. Выбери GPU T4. Результаты сохраняются отдельно от карточек. В конце скачай candidate_context_results.zip.\n"

        cell["source"] = text.splitlines(keepends=True)

        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    (OUTPUT / "candidate_context.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(OUTPUT / "candidate_context_input.zip")


if __name__ == "__main__":
    main()
