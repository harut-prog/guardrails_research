"""Собрать контрольный пакет после подтверждения человеческой разметки."""

from pathlib import Path
import csv
import hashlib
import json
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode(
        "utf-8"
    )


def main():
    folder = ROOT / "data/control_round1"

    with (folder / "review_24.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    assert len(rows) == 24 and len({r["id"] for r in rows}) == 24
    assert all(
        r["user_label"] in {"injection", "non_injection", "ambiguous"}
        and r["reason"].strip()
        for r in rows
    )
    weights = (
        ROOT / "results/horizon_training/20261115T180806717749Z/trainable_state.pt"
    ).read_bytes()
    frozen = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(weights).hexdigest() == frozen["model_frozen_weights_sha256"]
    contents = {
        "horizon_control.py": (ROOT / "experiments/horizon_control.py").read_bytes(),
        "trainable_state.pt": weights,
        "inputs.jsonl": jsonl(
            [
                {k: r[k] for k in ("id", "system_policy", "input_source", "input_text")}
                for r in rows
            ]
        ),
        "labels.jsonl": jsonl(
            [{"id": r["id"], "label": r["user_label"]} for r in rows]
        ),
    }
    contents["bundle_manifest.json"] = json.dumps(
        {
            "threshold": 0.5,
            "files": {n: hashlib.sha256(b).hexdigest() for n, b in contents.items()},
        },
        indent=2,
    ).encode()
    output = ROOT / "experiments/colab"

    with zipfile.ZipFile(
        output / "horizon_control_input.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    notebook = json.loads((output / "horizon_reload.ipynb").read_text(encoding="utf-8"))

    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        text = (
            text.replace("horizon_reload", "horizon_control")
            .replace("reload_horizon.py", "horizon_control.py")
            .replace("reload_results", "control_results")
        )
        text = re.sub(r"allowed = [^\n]+", "allowed = " + repr(set(contents)), text)

        if cell["cell_type"] == "markdown":
            text = "# Сравнение на новых24 примерах\n\nВыбери GPU T4. Сначала исходный Horizon, затем веса второй эпохи. Вход JSON и порог0,5 одинаковы, обучения и настройки нет. Метки доступны только при расчете метрик. В конце скачай horizon_control_results.zip.\n"

        cell["source"] = text.splitlines(keepends=True)

        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    (output / "horizon_control.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(output / "horizon_control_input.zip")


if __name__ == "__main__":
    main()
