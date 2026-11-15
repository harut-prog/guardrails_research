"""Собрать отдельный пакет проверки обученных весов Horizon."""

from pathlib import Path
import hashlib
import json
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    training = ROOT / "results/horizon_training/20261115T180806717749Z"
    manifest = json.loads((training / "manifest.json").read_text(encoding="utf-8"))
    epoch = manifest["best_epoch"]
    validation = (ROOT / "data/adaptation_pilot/validation.jsonl").read_bytes()
    assert hashlib.sha256(validation).hexdigest() == manifest["validation_sha256"]
    contents = {
        "reload_horizon.py": (ROOT / "experiments/reload_horizon.py").read_bytes(),
        "trainable_state.pt": (training / "trainable_state.pt").read_bytes(),
        "validation.jsonl": validation,
        "reference.json": (training / f"validation_epoch_{epoch}.json").read_bytes(),
    }
    contents["bundle_manifest.json"] = json.dumps(
        {
            "epoch": epoch,
            "files": {n: hashlib.sha256(b).hexdigest() for n, b in contents.items()},
        },
        indent=2,
    ).encode()
    output = ROOT / "experiments/colab"

    with zipfile.ZipFile(
        output / "horizon_reload_input.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    cells = []

    def cell(kind, text):
        row = {
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }

        if kind == "code":
            row.update(outputs=[], execution_count=None)

        cells.append(row)

    cell(
        "markdown",
        "# Проверка загрузки выбранных весов\n\nВыбери GPU T4. Обучения здесь нет: исходная модель загружается заново, затем накладываются сохраненные веса второй эпохи. Повторяются18 валидационных примеров. Ожидаем тот же набор решений и близкие оценки. В конце скачай horizon_reload_results.zip.\n",
    )
    cell("code", '%pip install "transformers==5.22.1" "huggingface-hub==1.33.0"\n')
    cell("code", "from google.colab import files\n\nuploaded = files.upload()\n")
    cell(
        "code",
        'import hashlib\nimport json\nimport zipfile\nfrom pathlib import Path\n\nwork = Path("horizon_reload_run")\nwork.mkdir(exist_ok=True)\nallowed = '
        + repr(set(contents))
        + '\n\nwith zipfile.ZipFile("horizon_reload_input.zip") as archive:\n    assert set(archive.namelist()) == allowed\n    contents = {name:archive.read(name) for name in allowed}\n\nmanifest = json.loads(contents["bundle_manifest.json"])\n\nfor name,expected in manifest["files"].items():\n    assert hashlib.sha256(contents[name]).hexdigest() == expected\n\nfor name,data in contents.items():\n    (work/name).write_bytes(data)\n',
    )
    cell(
        "code",
        'import subprocess\nimport sys\n\nrun = subprocess.run([sys.executable,"reload_horizon.py"],cwd=work)\nprint("Код завершения:",run.returncode)\n',
    )
    cell(
        "code",
        'import shutil\n\nshutil.make_archive("horizon_reload_results","zip",work/"reload_results")\nfiles.download("horizon_reload_results.zip")\n',
    )
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (output / "horizon_reload.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(output / "horizon_reload_input.zip")


if __name__ == "__main__":
    main()
