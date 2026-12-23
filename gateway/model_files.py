"""Pinned offline model inputs for CLI, web and experimental detectors."""

import json
from pathlib import Path

from experiments.dataset import file_digest

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "data/architecture/weights.json"
OVERLAY = ROOT / "results/pipeline/architecture-horizon.safetensors"


def pins():
    return json.loads(PINS.read_bytes())


def verified_base(model, revision, path):
    from huggingface_hub import snapshot_download

    pin = pins()["bases"][model]
    if pin["revision"] != revision:
        raise ValueError("unexpected revision")
    base = Path(
        path or snapshot_download(model, revision=revision, local_files_only=True)
    )
    if {p.name for p in base.iterdir()} != set(pin["sha256"]) or any(
        file_digest(base / name) != sha for name, sha in pin["sha256"].items()
    ):
        raise ValueError("Контрольная сумма базовой модели изменилась")
    return str(base)


def overlay(path):
    from hashlib import sha256

    from safetensors.torch import load

    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != pins()["overlay"]:
        raise ValueError("Контрольная сумма слоев Horizon изменилась")
    return load(data)
