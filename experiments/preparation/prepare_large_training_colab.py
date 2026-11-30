"""Собрать пакет пилотного обучения Horizon на большом пуле."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "large_training"
OUTPUT = ROOT / "experiments" / "colab"


def sha256(content):
    """Посчитать SHA-256 пакета или его элемента."""

    return hashlib.sha256(content).hexdigest()


def cell(kind, source):
    """Представить ячейку стандартного формата Jupyter."""

    result = {
        "cell_type": kind,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }

    if kind == "code":
        result.update(execution_count=None, outputs=[])

    return result


def notebook(package_hash):
    """Создать блокнот с проверкой пакета и сохранением любого исхода."""

    return {
        "cells": [
            cell(
                "markdown",
                "# Пилотное обучение Horizon на публичном пуле\n\n"
                "Обучение: 2 400 строк с исходными метками. Валидация: 1 436 строк "
                "с исходными метками. Отдельная часть source_holdout и закрытый "
                "контроль в пакет не включены. Выберите GPU в Colab.\n",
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
name = 'large_training_horizon_input.zip'

if set(uploaded) != {name}:
    raise ValueError('Загрузите только large_training_horizon_input.zip')

if hashlib.sha256(uploaded[name]).hexdigest() != '__PACKAGE_SHA__':
    raise ValueError('Контрольная сумма пакета не совпала')

work = Path('/content/large_training_horizon')
work.mkdir(exist_ok=True)

with ZipFile(name) as archive:
    names = set(archive.namelist())
    expected = {
        'train_horizon_pilot.py',
        'experiments/dataset.py',
        'experiments/metrics.py',
        'train.jsonl',
        'validation.jsonl',
        'split_manifest.json',
        'bundle_manifest.json',
        'SOURCE-LICENSE.md',
    }

    if names != expected:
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
print('Строки обучения:', bundle['train_rows'])
print('Строки валидации:', bundle['validation_rows'])
""".replace("__PACKAGE_SHA__", package_hash),
            ),
            cell(
                "code",
                """import subprocess
import sys

output = work / 'training_result'
command = [
    sys.executable,
    'train_horizon_pilot.py',
    '--data', str(work / 'split_manifest.json'),
    '--output', str(output),
    '--device', 'cuda',
    '--epochs', '2',
    '--blocks', '2',
]

with (work / 'training.log').open('w', encoding='utf-8') as log:
    finished = subprocess.run(
        command,
        cwd=work,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=False,
    )

print('Код завершения:', finished.returncode)
print('Последние строки журнала:')
print('\\n'.join((work / 'training.log').read_text(encoding='utf-8').splitlines()[-20:]))
""",
            ),
            cell(
                "code",
                """from datetime import datetime, timezone
from zipfile import ZIP_DEFLATED, ZipFile

run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
manifest_path = output / 'manifest.json'

training_manifest = (
    json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest_path.is_file()
    else {}
)
status = (
    'completed'
    if finished.returncode == 0 and training_manifest.get('status') == 'completed'
    else 'failed'
)
archive_path = Path(f'/content/large_training_horizon_{status}_{run_id}.zip')

with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
    archive.write(work / 'training.log', 'training.log')
    archive.write(work / 'bundle_manifest.json', 'bundle_manifest.json')

    for path in output.rglob('*'):
        if path.is_file():
            archive.write(path, 'training/' + path.relative_to(output).as_posix())

print('Статус:', status)
print('Архив:', archive_path.name)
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
    """Записать входной ZIP и связанный с ним блокнот."""

    source = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    files = {
        "train_horizon_pilot.py": (ROOT / "experiments/train_horizon_pilot.py").read_bytes(),
        "experiments/dataset.py": (ROOT / "experiments/dataset.py").read_bytes(),
        "experiments/metrics.py": (ROOT / "experiments/metrics.py").read_bytes(),
        "train.jsonl": (DATA / "pilot_train.jsonl").read_bytes(),
        "validation.jsonl": (DATA / "validation.jsonl").read_bytes(),
    }

    with ZipFile(ROOT / "results/pipeline/public-pool.zip") as source_archive:
        files["SOURCE-LICENSE.md"] = source_archive.read("SOURCE-LICENSE.md")

    if (
        sha256(files["train.jsonl"]) != source["parts"]["pilot_train"]["sha256"]
        or sha256(files["validation.jsonl"])
        != source["parts"]["validation"]["sha256"]
    ):
        raise ValueError("Данные не соответствуют закреплённому разделению")

    files["split_manifest.json"] = json.dumps(
        {
            "train_sha256": sha256(files["train.jsonl"]),
            "validation_sha256": sha256(files["validation.jsonl"]),
        },
        indent=2,
    ).encode("utf-8")
    files["bundle_manifest.json"] = json.dumps(
        {
            "source_split_sha256": sha256((DATA / "manifest.json").read_bytes()),
            "train_rows": source["parts"]["pilot_train"]["rows"],
            "validation_rows": source["parts"]["validation"]["rows"],
            "files": {name: sha256(content) for name, content in files.items()},
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    OUTPUT.mkdir(exist_ok=True)
    archive_path = OUTPUT / "large_training_horizon_input.zip"

    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)

    package_hash = sha256(archive_path.read_bytes())
    notebook_path = OUTPUT / "large_training_horizon.ipynb"
    notebook_path.write_text(
        json.dumps(notebook(package_hash), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(archive_path)
    print("SHA-256:", package_hash)
    print(notebook_path)


if __name__ == "__main__":
    main()
