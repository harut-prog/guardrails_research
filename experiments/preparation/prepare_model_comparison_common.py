"""Собрать Colab-опыт на общем подмножестве по длине входа."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "colab"

FILES = (
    "experiments/context_baseline.py",
    "experiments/dataset.py",
    "experiments/metrics.py",
    "experiments/compare_detectors.py",
    "gateway/horizon.py",
    "data/adaptation_round2/manifest.json",
    "data/adaptation_round2/train.jsonl",
    "data/adaptation_round2/validation.jsonl",
    "data/pipeline_control/diagnostic.jsonl",
)


def cell(kind, source):
    """Записать исходный текст ячейки построчно."""

    result = {
        "cell_type": kind,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }

    if kind == "code":
        result.update(execution_count=None, outputs=[])

    return result


def notebook(package_sha256):
    """Создать опыт с явным списком исключенных по длине строк."""

    upload = """from google.colab import files
from pathlib import Path
from zipfile import ZipFile
import hashlib
import sys
import torch

if not torch.cuda.is_available():
    raise RuntimeError('Выберите GPU в настройках Colab')

uploaded = files.upload()
name = 'model_comparison_common_input.zip'
if set(uploaded) != {name}:
    raise ValueError('Загрузите только model_comparison_common_input.zip')

expected_sha256 = '__PACKAGE_SHA__'
if hashlib.sha256(uploaded[name]).hexdigest() != expected_sha256:
    raise ValueError('Контрольная сумма пакета не совпала')

work = Path('/content/model_comparison_common')
work.mkdir(exist_ok=True)
with ZipFile(name) as archive:
    archive.extractall(work)

sys.path.insert(0, str(work))

print('GPU:', torch.cuda.get_device_name())
""".replace("__PACKAGE_SHA__", package_sha256)

    subset = """import json

from transformers import AutoConfig, AutoTokenizer
from experiments.dataset import (
    BINARY_LABELS,
    digest,
    load_development,
    records,
    serialize_input,
)

# Отбор выполняется по длине для обеих моделей до предсказаний.
models = {
    'horizon': (
        'Horizon-Labs/prompt-injection-guard-small',
        '2efc2ed5abecd21eb45c2506d231a65d6e392b85',
    ),
    'protectai': (
        'protectai/deberta-v3-base-prompt-injection-v2',
        '90c9989b1a342275dd0d1a95aad283c04e075671',
    ),
}
tokenizers = {}
limits = {}

for name, (repo, revision) in models.items():
    options = {'revision': revision, 'trust_remote_code': False}
    tokenizers[name] = AutoTokenizer.from_pretrained(repo, **options)
    config = AutoConfig.from_pretrained(repo, **options)
    limits[name] = min(
        config.max_position_embeddings,
        tokenizers[name].model_max_length,
    )

_, parts, original = load_development(
    work / 'data/adaptation_round2/manifest.json'
)
diagnostic_bytes = (
    work / 'data/pipeline_control/diagnostic.jsonl'
).read_bytes()
diagnostic = records(diagnostic_bytes, 'diagnostic', BINARY_LABELS)


def filter_by_length(rows):
    kept = []
    excluded = []

    for row in rows:
        payload = serialize_input(row)
        tokens = {
            name: len(tokenizer(payload, truncation=False)['input_ids'])
            for name, tokenizer in tokenizers.items()
        }

        if all(tokens[name] <= limits[name] for name in models):
            kept.append(row)
        else:
            excluded.append({'id': row['id'], 'tokens': tokens})

    return kept, excluded


def encode_jsonl(rows):
    return ''.join(
        json.dumps(row, ensure_ascii=False) + '\\n' for row in rows
    ).encode('utf-8')


validation, excluded_validation = filter_by_length(parts['validation'])
short_diagnostic, excluded_diagnostic = filter_by_length(diagnostic)

if (
    len({row['label'] for row in validation}) != 2
    or len({row['label'] for row in short_diagnostic}) != 2
):
    raise ValueError('Общее подмножество не содержит нужных классов')

common = work / 'common'
common.mkdir(exist_ok=True)
(common / 'train.jsonl').write_bytes(original['train'])
validation_bytes = encode_jsonl(validation)
diagnostic_short_bytes = encode_jsonl(short_diagnostic)
(common / 'validation.jsonl').write_bytes(validation_bytes)
(common / 'diagnostic.jsonl').write_bytes(diagnostic_short_bytes)

manifest = {
    'train_sha256': digest(original['train']),
    'validation_sha256': digest(validation_bytes),
    'selection': 'common_model_token_limits',
}
(common / 'manifest.json').write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding='utf-8',
)

subset_report = {
    'models': {
        name: {'repo': repo, 'revision': revision, 'max_tokens': limits[name]}
        for name, (repo, revision) in models.items()
    },
    'original_validation_sha256': digest(original['validation']),
    'original_diagnostic_sha256': digest(diagnostic_bytes),
    'validation_kept': len(validation),
    'validation_excluded': excluded_validation,
    'diagnostic_kept': len(short_diagnostic),
    'diagnostic_excluded': excluded_diagnostic,
    'validation_labels': {
        label: sum(row['label'] == label for row in validation)
        for label in ('injection', 'non_injection')
    },
    'diagnostic_labels': {
        label: sum(row['label'] == label for row in short_diagnostic)
        for label in ('injection', 'non_injection')
    },
}
(common / 'subset-report.json').write_text(
    json.dumps(subset_report, ensure_ascii=False, indent=2),
    encoding='utf-8',
)

print('Лимиты токенов:', limits)
print('Валидация:', len(validation), 'исключено:', len(excluded_validation))
print('Диагностика:', len(short_diagnostic), 'исключено:', len(excluded_diagnostic))
"""

    evaluate = """import hashlib
import importlib.metadata
import subprocess
import sys
from datetime import datetime, timezone
from zipfile import ZIP_DEFLATED, ZipFile

run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
output = work / f'results_{run_id}'
output.mkdir()
(output / 'subset-report.json').write_bytes(
    (common / 'subset-report.json').read_bytes()
)

runs = []

for candidate in ('lexical', 'horizon', 'protectai'):
    device = 'cpu' if candidate == 'lexical' else 'cuda'
    command = [
        sys.executable, '-m', 'experiments.compare_detectors',
        candidate,
        '--data', str(common / 'manifest.json'),
        '--diagnostic', str(common / 'diagnostic.jsonl'),
        '--output', str(output / f'{candidate}.json'),
        '--device', device,
    ]

    completed = subprocess.run(
        command,
        cwd=work,
        text=True,
        capture_output=True,
        check=False,
    )
    runs.append({
        'candidate': candidate,
        'device': device,
        'returncode': completed.returncode,
        'stderr': completed.stderr[-8000:],
    })
    print(candidate, 'готов' if completed.returncode == 0 else 'ошибка')

status = 'completed' if all(row['returncode'] == 0 for row in runs) else 'partial'
run_manifest = {
    'status': status,
    'run_id': run_id,
    'gpu': torch.cuda.get_device_name(),
    'input_package_sha256': '__PACKAGE_SHA__',
    'code_sha256': {
        name: hashlib.sha256((work / name).read_bytes()).hexdigest()
        for name in (
            'experiments/dataset.py',
            'experiments/metrics.py',
            'experiments/compare_detectors.py',
            'experiments/context_baseline.py',
            'gateway/horizon.py',
        )
    },
    'packages': {
        name: importlib.metadata.version(name)
        for name in ('torch', 'transformers', 'huggingface-hub', 'safetensors')
    },
    'runs': runs,
}
(output / 'manifest.json').write_text(
    json.dumps(run_manifest, ensure_ascii=False, indent=2),
    encoding='utf-8',
)

if status == 'completed':
    expected = {'lexical.json', 'horizon.json', 'protectai.json'}
    actual = {path.name for path in output.glob('*.json')}
    if not expected.issubset(actual):
        raise RuntimeError('Нет результатов всех моделей')

archive_path = Path(
    f'/content/model_comparison_common_{status}_{run_id}.zip'
)
with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
    for path in sorted(output.iterdir()):
        archive.write(path, path.name)

files.download(str(archive_path))
"""
    evaluate = evaluate.replace("__PACKAGE_SHA__", package_sha256)

    return {
        "cells": [
            cell(
                "markdown",
                "# Сравнение на общем подмножестве\n\n"
                "Подмножество определяется лимитами токенизированного входа "
                "Horizon и ProtectAI до получения предсказаний. Исключенные ID сохраняются "
                "в результате. Метрики этого опыта сравнивать только между его "
                "тремя кандидатами. Новый закрытый контроль не входит в пакет.\n",
            ),
            cell(
                "code",
                '%pip install "transformers==5.22.1" '
                '"huggingface-hub==1.33.0" "safetensors"\n',
            ),
            cell("code", upload),
            cell("code", subset),
            cell("code", evaluate),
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
    """Записать пакет и блокнот без нового закрытого контроля."""

    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive_path = OUTPUT / "model_comparison_common_input.zip"
    notebook_path = OUTPUT / "model_comparison_common.ipynb"

    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            path = ROOT / name
            if not path.is_file():
                raise FileNotFoundError(path)

            archive.write(path, name)

    package_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    notebook_path.write_text(
        json.dumps(notebook(package_sha256), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(archive_path)
    print("SHA-256:", package_sha256)
    print(notebook_path)


if __name__ == "__main__":
    main()
