"""Собрать смешанный опыт Horizon из закреплённых данных."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "mixed_training"
OUTPUT = ROOT / "experiments" / "colab"
PACKAGE_NAME = "mixed_training_horizon_input.zip"
NOTEBOOK_NAME = "mixed_training_horizon.ipynb"


def sha256(content):
    """Посчитать SHA-256 без изменения файла."""

    return hashlib.sha256(content).hexdigest()


def replace_once(source, old, new, count=1):
    """Проверить точность изменения готовой ячейки."""

    if source.count(old) != count:
        raise ValueError(f"Шаблон изменился: {old}")

    return source.replace(old, new)


def main():
    """Записать пакет и блокнот для повторяемого GPU-опыта."""

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    files = {
        "train_horizon_pilot.py": (ROOT / "experiments/train_horizon_pilot.py").read_bytes(),
        "experiments/dataset.py": (ROOT / "experiments/dataset.py").read_bytes(),
        "experiments/metrics.py": (ROOT / "experiments/metrics.py").read_bytes(),
        "train.jsonl": (DATA / "train.jsonl").read_bytes(),
        "validation.jsonl": (DATA / "validation.jsonl").read_bytes(),
    }

    with ZipFile(ROOT / "results/pipeline/public-pool.zip") as source:
        files["SOURCE-LICENSE.md"] = source.read("SOURCE-LICENSE.md")

    for name in ("train", "validation"):
        if sha256(files[f"{name}.jsonl"]) != manifest["parts"][name]["sha256"]:
            raise ValueError(f"Часть изменилась: {name}")

    files["split_manifest.json"] = json.dumps(
        {
            "train_sha256": sha256(files["train.jsonl"]),
            "validation_sha256": sha256(files["validation.jsonl"]),
        },
        indent=2,
    ).encode("utf-8")
    files["bundle_manifest.json"] = json.dumps(
        {
            "dataset_manifest_sha256": sha256((DATA / "manifest.json").read_bytes()),
            "train_rows": manifest["parts"]["train"]["rows"],
            "validation_rows": manifest["parts"]["validation"]["rows"],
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
    template = json.loads(
        (OUTPUT / "large_training_horizon.ipynb").read_text(encoding="utf-8")
    )
    cells = template["cells"]
    cells[0]["source"] = [
        "# Смешанное обучение Horizon\n",
        "\n",
        (
            "2 400 карточек с исходными метками и 81 подтверждённый контекстный "
            "пример. Человеческие строки повторяются восемь раз внутри эпохи. "
            "Эпоха и порог выбираются только на прежних 18 ручных примерах. "
            "Отложенная часть источника и новый закрытый контроль отсутствуют.\n"
        ),
    ]

    upload = "".join(cells[2]["source"])
    upload = replace_once(
        upload,
        "large_training_horizon_input.zip",
        PACKAGE_NAME,
        count=2,
    )
    upload = replace_once(
        upload,
        "'/content/large_training_horizon'",
        "'/content/mixed_training_horizon'",
    )
    old_hash = sha256((OUTPUT / "large_training_horizon_input.zip").read_bytes())
    upload = replace_once(upload, old_hash, package_hash)
    cells[2]["source"] = upload.splitlines(keepends=True)

    training = "".join(cells[3]["source"])
    training = replace_once(
        training,
        "    '--blocks', '2',\n",
        "    '--blocks', '2',\n    '--repeat-human', '8',\n",
    )
    cells[3]["source"] = training.splitlines(keepends=True)

    export = "".join(cells[4]["source"])
    export = replace_once(
        export,
        "large_training_horizon_{status}_{run_id}.zip",
        "mixed_training_horizon_{status}_{run_id}.zip",
    )
    cells[4]["source"] = export.splitlines(keepends=True)

    notebook = OUTPUT / NOTEBOOK_NAME
    notebook.write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(package)
    print("SHA-256:", package_hash)
    print(notebook)


if __name__ == "__main__":
    main()
