"""Package a Granite Guardian add-on run on the existing comparison panels."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.dataset import digest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/detector_comparison_20261206"
PACKAGE = ROOT / "experiments/colab/granite_guardian_input.zip"


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])

    return result


def main():
    files = {
        f"{part}.jsonl": (DATA / f"{part}.jsonl").read_bytes()
        for part in ("historical_test", "short_diagnostic", "long_stress")
    }
    files["evaluate_granite_guardian.py"] = (
        ROOT / "experiments/evaluate_granite_guardian.py"
    ).read_bytes()
    manifest = {
        "model": "ibm-granite/granite-guardian-4.1-8b",
        "purpose": "Add Granite Guardian to the existing comparison on the same inputs",
        "files": {name: digest(content) for name, content in files.items()},
    }
    files["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with ZipFile(PACKAGE, "w", ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content)

    package_hash = digest(PACKAGE.read_bytes())
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            cell("markdown", "# Granite Guardian 4.1 8B\n\nДополнительная проверка на тех же входах. Модель работает как оценщик с пользовательским критерием и возвращает yes/no; вероятности и порог 0,5 к ней не применяются. Основная проверка модели опубликована для английского языка. На GPU T4 используется загрузка весов в 4 битах. Сначала выполняются короткие и длинные диагностические строки, затем исторический тест.\n"),
            cell("code", '%pip install "transformers==5.22.1" "huggingface-hub==1.33.0" "scikit-learn==1.9.1" "safetensors" "accelerate" "bitsandbytes==0.50.2"\n'),
            cell("code", f'''from google.colab import files
from pathlib import Path
from zipfile import ZipFile
import hashlib, json, torch

if not torch.cuda.is_available():
    raise RuntimeError("Включите GPU в Colab")
uploaded = files.upload()
name = "granite_guardian_input.zip"
if set(uploaded) != {{name}} or hashlib.sha256(uploaded[name]).hexdigest() != "{package_hash}":
    raise ValueError("Неверный входной пакет")
work = Path("/content/granite_guardian")
work.mkdir(exist_ok=True)
with ZipFile(name) as archive:
    archive.extractall(work)
manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
for path, expected in manifest["files"].items():
    if hashlib.sha256((work / path).read_bytes()).hexdigest() != expected:
        raise ValueError("Хеш входного файла не совпал: " + path)
print("GPU:", torch.cuda.get_device_name(0))
'''),
            cell("code", '''import subprocess, sys

output = work / "granite_guardian.json"
log_path = work / "granite_guardian.log"
command = [sys.executable, str(work / "evaluate_granite_guardian.py"),
           "--data", str(work), "--output", str(output)]
with log_path.open("w", encoding="utf-8") as log:
    finished = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
print("Код завершения:", finished.returncode)
print("\\n".join(log_path.read_text(encoding="utf-8").splitlines()[-20:]))
if output.exists():
    result = json.loads(output.read_text(encoding="utf-8"))
    print({part: value["metrics"] for part, value in result["parts"].items()})
'''),
            cell("code", '''from datetime import datetime, timezone
from zipfile import ZIP_DEFLATED

run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
archive_path = Path("/content/granite_guardian_result_" + run_id + ".zip")
with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
    archive.write(work / "manifest.json", "manifest.json")
    for name in ("granite_guardian.log", "granite_guardian.json"):
        path = work / name
        if path.exists():
            archive.write(path, path.name)
print("Результат:", archive_path.name)
files.download(str(archive_path))
'''),
        ],
    }
    notebook_path = ROOT / "experiments/colab/granite_guardian.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("package_sha256", package_hash)


if __name__ == "__main__":
    main()
