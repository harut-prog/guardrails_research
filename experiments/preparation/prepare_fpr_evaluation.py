"""Собрать Colab-пакет оценки FPR на безопасном наборе."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "colab"
PACKAGE_NAME = "fpr_evaluation_input.zip"
NOTEBOOK_NAME = "fpr_evaluation.ipynb"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(package_hash, candidates):
    """Собрать блокнот из ячеек с зашитым хешем пакета."""

    upload = """from google.colab import files
from pathlib import Path
from zipfile import ZipFile
import hashlib
import sys
import torch

if not torch.cuda.is_available():
    raise RuntimeError('Выберите GPU в настройках Colab')

uploaded = files.upload()
name = '__PACKAGE__'
if set(uploaded) != {name}:
    raise ValueError('Загрузите только ' + name)

if hashlib.sha256(uploaded[name]).hexdigest() != '__HASH__':
    raise ValueError('Контрольная сумма пакета не совпала')

work = Path('/content/fpr_evaluation')
work.mkdir(exist_ok=True)

with ZipFile(name) as archive:
    archive.extractall(work)

sys.path.insert(0, str(work))
print('GPU:', torch.cuda.get_device_name())
""".replace("__PACKAGE__", PACKAGE_NAME).replace("__HASH__", package_hash)

    run_cell = """import subprocess
import sys
import uuid
from pathlib import Path

work = Path('/content/fpr_evaluation')
output = work / ('result_' + uuid.uuid4().hex)
candidates = __CANDIDATES__

command = [
    sys.executable, '-m', 'evaluate_fpr_run',
    '--cards', str(work / 'fpr_safe_200.csv'),
    '--hard-safe', str(work / 'hard_safe_12.csv'),
    '--large-zip', str(work / 'trained_large.zip'),
    '--mixed-zip', str(work / 'trained_mixed.zip'),
    '--dev15-zip', str(work / 'trained_dev15.zip'),
    '--output', str(output),
    '--candidates', *candidates,
    '--device', 'cuda',
]

with (work / 'evaluation.log').open('w', encoding='utf-8') as log:
    finished = subprocess.run(
        command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False,
    )

print('Код завершения:', finished.returncode)
print('\\n'.join((work / 'evaluation.log').read_text(encoding='utf-8').splitlines()[-20:]))
""".replace("__CANDIDATES__", repr(candidates))

    export = """import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from google.colab import files

work = Path('/content/fpr_evaluation')
run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
manifest_path = next(work.glob('result_*/manifest.json'))
output = manifest_path.parent
status = json.loads(manifest_path.read_text(encoding='utf-8')).get('status', 'failed')

archive_path = Path(f'/content/fpr_evaluation_{status}_{run_id}.zip')
with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
    archive.write(work / 'evaluation.log', 'evaluation.log')
    for path in sorted(output.rglob('*')):
        if path.is_file():
            archive.write(path, 'result/' + path.relative_to(output).as_posix())

print('Статус:', status)
files.download(str(archive_path))
"""

    return {
        "cells": [
            cell(
                "markdown",
                "# Оценка доли ложных срабатываний на безопасном наборе\n\n"
                "Кандидаты прогоняются на 200 размеченных карточках и 12 сложных "
                "безопасных строках. Для каждого считаются оценки и FPR по порогам "
                "с доверительными интервалами. Отдельно оценивается новая модель "
                "horizon_dev15 после дообучения с контекстными парами. ProtectAI "
                "оценивается на подмножестве в пределах 512 токенов.\n",
            ),
            cell(
                "code",
                '%pip install "transformers==5.22.1" "huggingface-hub==1.33.0" '
                '"scikit-learn==1.9.1" "safetensors"\n',
            ),
            cell("code", upload),
            cell("code", run_cell),
            cell("code", export),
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
    """Записать пакет и блокнот оценки FPR."""

    files = {
        "evaluate_fpr_run.py": (ROOT / "experiments/evaluate_fpr_run.py").read_bytes(),
        "experiments/dataset.py": (ROOT / "experiments/dataset.py").read_bytes(),
        "experiments/metrics.py": (ROOT / "experiments/metrics.py").read_bytes(),
        "experiments/context_baseline.py": (ROOT / "experiments/context_baseline.py").read_bytes(),
        "experiments/compare_detectors.py": (ROOT / "experiments/compare_detectors.py").read_bytes(),
        "experiments/analysis/evaluate_fpr.py": (
            ROOT / "experiments/analysis/evaluate_fpr.py"
        ).read_bytes(),
        "gateway/horizon.py": (ROOT / "gateway/horizon.py").read_bytes(),
        "fpr_safe_200.csv": (
            ROOT / "data/calibration_fpr_safe/fpr_safe_200.csv"
        ).read_bytes(),
        "hard_safe_12.csv": (
            ROOT / "data/calibration_fpr_safe/hard_safe_12.csv"
        ).read_bytes(),
        "trained_large.zip": (
            ROOT / "results/pipeline/large-training-horizon-20261130.zip"
        ).read_bytes(),
        "trained_mixed.zip": (
            ROOT / "results/pipeline/mixed-training-horizon-20261130.zip"
        ).read_bytes(),
        "trained_dev15.zip": (
            ROOT / "results/pipeline/mixed-training-dev15-20261130.zip"
        ).read_bytes(),
    }

    files["bundle_manifest.json"] = json.dumps(
        {
            "cards_sha256": sha256(files["fpr_safe_200.csv"]),
            "hard_safe_sha256": sha256(files["hard_safe_12.csv"]),
            "files": {name: sha256(content) for name, content in files.items()},
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    package = OUTPUT / PACKAGE_NAME
    with ZipFile(package, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)

    package_hash = sha256(package.read_bytes())
    candidates = [
        "horizon_base",
        "horizon_large",
        "horizon_mixed",
        "horizon_dev15",
        "lexical",
        "protectai",
    ]
    (OUTPUT / NOTEBOOK_NAME).write_text(
        json.dumps(notebook(package_hash, candidates), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    print(package)
    print("SHA-256:", package_hash)
    print(OUTPUT / NOTEBOOK_NAME)


if __name__ == "__main__":
    main()
