"""Собрать Colab-пакет пилотного обучения без изменения разметки."""

from pathlib import Path
import hashlib
import json
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    contents = {
        "train_horizon_pilot.py": (
            ROOT / "experiments/train_horizon_pilot.py"
        ).read_bytes()
    }

    for name in ("train.jsonl", "validation.jsonl"):
        contents[name] = (ROOT / "data/adaptation_pilot" / name).read_bytes()

    contents["split_manifest.json"] = (
        ROOT / "data/adaptation_pilot/manifest.json"
    ).read_bytes()
    contents["bundle_manifest.json"] = json.dumps(
        {"files": {n: hashlib.sha256(b).hexdigest() for n, b in contents.items()}},
        indent=2,
    ).encode()
    output = ROOT / "experiments/colab"

    with zipfile.ZipFile(
        output / "horizon_training_input.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    cells = []

    def cell(kind, text):
        result = {
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }

        if kind == "code":
            result.update(outputs=[], execution_count=None)

        cells.append(result)

    cell(
        "markdown",
        "# Пилотная адаптация Horizon\n\nВыбери GPU T4. 57 обучающих и 18 валидационных примеров; связанные группы разнесены целиком. Это исследовательский опыт на ранее просмотренных данных. Три эпохи, обучение головы и последних двух блоков, порог0,5. Сравнение до/после на тех же18 строках. В конце скачай horizon_training_results.zip.\n",
    )
    cell("code", '%pip install "transformers==5.22.1" "huggingface-hub==1.33.0"\n')
    cell("code", "from google.colab import files\n\nuploaded = files.upload()\n")
    cell(
        "code",
        'import hashlib\nimport json\nimport zipfile\nfrom pathlib import Path\n\nwork = Path("horizon_training_run")\nwork.mkdir(exist_ok=True)\nallowed = '
        + repr(set(contents))
        + '\n\nwith zipfile.ZipFile("horizon_training_input.zip") as archive:\n    assert set(archive.namelist()) == allowed\n    contents = {name:archive.read(name) for name in allowed}\n\nmanifest = json.loads(contents["bundle_manifest.json"])\n\nfor name,expected in manifest["files"].items():\n    assert hashlib.sha256(contents[name]).hexdigest() == expected\n\nfor name,data in contents.items():\n    (work / name).write_bytes(data)\n',
    )
    cell(
        "code",
        'import subprocess\nimport sys\n\nresult = subprocess.run([sys.executable,"train_horizon_pilot.py"],cwd=work)\nprint("Код завершения:",result.returncode)\nprint("Скачай архив и при ошибке: в нем будет диагностика.")\n',
    )
    cell(
        "code",
        'import shutil\n\nshutil.make_archive("horizon_training_results","zip",work / "adaptation_results")\nfiles.download("horizon_training_results.zip")\n',
    )
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (output / "horizon_training.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(output / "horizon_training_input.zip")


if __name__ == "__main__":
    main()
