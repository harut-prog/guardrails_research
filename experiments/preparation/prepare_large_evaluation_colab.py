"""Собрать GPU-проверку обученной модели на отдельных частях."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "colab"
DATA = ROOT / "data"
TRAINED = ROOT / "results" / "pipeline" / "large-training-horizon-20261130.zip"


def sha256(content):
    """Получить SHA-256 элемента или всего пакета."""

    return hashlib.sha256(content).hexdigest()


def cell(kind, source):
    """Записать ячейку Jupyter построчно."""

    result = {
        "cell_type": kind,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }

    if kind == "code":
        result.update(execution_count=None, outputs=[])

    return result


def notebook(package_hash):
    """Создать проверку на закреплённом пороге без повторного обучения."""

    return {
        "cells": [
            cell(
                "markdown",
                "# Проверка Horizon после обучения на большом пуле\n\n"
                "Измеряются исходно размеченная отложенная часть, прежняя ручная "
                "валидация и диагностика. Порог сохранён после обучения и здесь "
                "не подбирается. Новый закрытый контроль отсутствует.\n",
            ),
            cell(
                "code",
                '%pip install "transformers==5.22.1" '
                '"huggingface-hub==1.33.0" "scikit-learn==1.9.1" '
                '"safetensors"\n',
            ),
            cell(
                "code",
                """from google.colab import files
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import torch

if not torch.cuda.is_available():
    raise RuntimeError('Выберите GPU в настройках Colab')

uploaded = files.upload()
name = 'large_training_evaluation_input.zip'

if set(uploaded) != {name}:
    raise ValueError('Загрузите только large_training_evaluation_input.zip')

if hashlib.sha256(uploaded[name]).hexdigest() != '__PACKAGE_SHA__':
    raise ValueError('Контрольная сумма пакета не совпала')

work = Path('/content/large_training_evaluation')
work.mkdir(exist_ok=True)

with ZipFile(name) as archive:
    expected = {
        'experiments/evaluate_large_training.py',
        'experiments/dataset.py',
        'experiments/metrics.py',
        'gateway/horizon.py',
        'trained.zip',
        'source_holdout.jsonl',
        'human_validation.jsonl',
        'diagnostic.jsonl',
        'SOURCE-LICENSE.md',
        'bundle_manifest.json',
    }

    if set(archive.namelist()) != expected:
        raise ValueError('Неожиданный состав пакета')

    for item in archive.infolist():
        target = work / item.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(item))

bundle = json.loads((work / 'bundle_manifest.json').read_text(encoding='utf-8'))

for filename, expected_hash in bundle['files'].items():
    actual = hashlib.sha256((work / filename).read_bytes()).hexdigest()

    if actual != expected_hash:
        raise ValueError(f'Поврежден файл: {filename}')

print('GPU:', torch.cuda.get_device_name())
print('Порог:', bundle['fixed_threshold'])
""".replace("__PACKAGE_SHA__", package_hash),
            ),
            cell(
                "code",
                """import subprocess
import sys
import uuid

output = work / ('result_' + uuid.uuid4().hex)
command = [
    sys.executable,
    '-m', 'experiments.evaluate_large_training',
    '--model', str(work / 'trained.zip'),
    '--output', str(output),
    '--device', 'cuda',
]

with (work / 'evaluation.log').open('w', encoding='utf-8') as log:
    finished = subprocess.run(
        command,
        cwd=work,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=False,
    )

print('Код завершения:', finished.returncode)
print('\\n'.join((work / 'evaluation.log').read_text(encoding='utf-8').splitlines()[-20:]))
""",
            ),
            cell(
                "code",
                """from datetime import datetime, timezone
from zipfile import ZIP_DEFLATED, ZipFile

run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
manifest_path = output / 'manifest.json'
manifest = (
    json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest_path.is_file()
    else {}
)
status = (
    'completed'
    if finished.returncode == 0 and manifest.get('status') == 'completed'
    else 'failed'
)
archive_path = Path(f'/content/large_training_evaluation_{status}_{run_id}.zip')

with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
    archive.write(work / 'evaluation.log', 'evaluation.log')
    archive.write(work / 'bundle_manifest.json', 'bundle_manifest.json')

    if output.is_dir():
        for path in output.rglob('*'):
            if path.is_file():
                archive.write(path, 'result/' + path.relative_to(output).as_posix())

print('Статус:', status)
files.download(str(archive_path))
""",
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    """Зафиксировать данные, веса, лицензии и блокнот."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trained",
        type=Path,
        default=TRAINED,
        help="Архив завершённого обучения",
    )
    parser.add_argument(
        "--output-stem",
        default="large_training_evaluation",
        help="Имя входного пакета и блокнота без расширения",
    )
    args = parser.parse_args()

    if not args.trained.is_file():
        raise FileNotFoundError(args.trained)

    with ZipFile(args.trained) as archive:
        training = json.loads(archive.read("training/manifest.json"))

    if training.get("status") != "completed":
        raise ValueError("Нужен завершённый архив обучения")

    files = {
        "experiments/evaluate_large_training.py": (
            ROOT / "experiments/evaluate_large_training.py"
        ).read_bytes(),
        "experiments/dataset.py": (ROOT / "experiments/dataset.py").read_bytes(),
        "experiments/metrics.py": (ROOT / "experiments/metrics.py").read_bytes(),
        "gateway/horizon.py": (ROOT / "gateway/horizon.py").read_bytes(),
        "trained.zip": args.trained.read_bytes(),
        "source_holdout.jsonl": (
            DATA / "large_training/source_holdout.jsonl"
        ).read_bytes(),
        "human_validation.jsonl": (
            DATA / "adaptation_round2/validation.jsonl"
        ).read_bytes(),
        "diagnostic.jsonl": (DATA / "pipeline_control/diagnostic.jsonl").read_bytes(),
    }

    with ZipFile(ROOT / "results/pipeline/public-pool.zip") as source:
        files["SOURCE-LICENSE.md"] = source.read("SOURCE-LICENSE.md")

    if (
        sha256(files["source_holdout.jsonl"])
        != json.loads((DATA / "large_training/manifest.json").read_bytes())["parts"][
            "source_holdout"
        ]["sha256"]
        or sha256(files["human_validation.jsonl"])
        != json.loads((DATA / "adaptation_round2/manifest.json").read_bytes())[
            "validation_sha256"
        ]
    ):
        raise ValueError("Данные отличаются от закреплённых частей")

    files["bundle_manifest.json"] = json.dumps(
        {
            "fixed_threshold": training["threshold"],
            "training_archive_sha256": sha256(files["trained.zip"]),
            "files": {name: sha256(content) for name, content in files.items()},
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    OUTPUT.mkdir(exist_ok=True)
    archive_path = OUTPUT / f"{args.output_stem}_input.zip"

    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)

    package_hash = sha256(archive_path.read_bytes())
    notebook_path = OUTPUT / f"{args.output_stem}.ipynb"
    notebook_data = notebook(package_hash)

    if args.output_stem != "large_training_evaluation":
        source = json.dumps(notebook_data, ensure_ascii=False)
        source = source.replace(
            "large_training_evaluation",
            args.output_stem,
        ).replace(
            "после обучения на большом пуле",
            "после смешанного обучения",
        )
        notebook_data = json.loads(source)

    notebook_path.write_text(
        json.dumps(notebook_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(archive_path)
    print("SHA-256:", package_hash)
    print(notebook_path)


if __name__ == "__main__":
    main()
