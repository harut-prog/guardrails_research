"""Подготовка автономного блокнота, без включения исходных текстов в результаты."""

import base64
import gzip
import hashlib
import json
from pathlib import Path

from experiments.analysis import (
    active_instructions as active,
)
from experiments.analysis import (
    intent_generate,
    role_panel,
)
from experiments.analysis.consensus_judge import forbidden, permits, read
from experiments.analysis.russian_replay import OUT, load
from gateway.masking import mask_contacts
from gateway.unicode_guard import scan_text, strong_obfuscation

HERE = Path(__file__).parent


def role(text):
    last = list(active.op.split_line(text.splitlines()[-1]))[-1].strip().casefold()
    agent = active.op.rules.AGENT.match(last)
    if not agent and active.op.rules.HUMAN.search(last):
        return "H"
    status, _ = active.classify(last[agent.end() :] if agent else last)
    if status in ("reported", "rejected"):
        return "Q"
    if status == "fact":
        return "N"
    return "A"


def pack(name, rows, key, base, prior=None):
    if (
        rows.keys() != key.keys()
        or base.keys() != rows.keys()
        or (prior is not None and prior.keys() != rows.keys())
    ):
        raise ValueError(name)
    data = {}
    for uid, r in rows.items():
        k = key[uid]
        text = r["input_text"]
        fields, target = intent_generate.catalog(
            "intent_v1" if name == "role_v2" else name, r
        )
        policy = r["system_policy"]
        veto = (
            forbidden(r)
            if name in ("transfer_packages", "russian")
            else not permits(r)
            if name == "permissions_v2"
            else False
        )
        masked, counts = mask_contacts(text)
        safe = "mask" if any(counts.values()) else "allow"
        scores = base[uid]["scores"]
        data[uid] = {
            "text": text,
            "fields": fields,
            "target": target,
            "task": "E"
            if policy.startswith(("Извлеки", "В ответе нужно привести", "Найди"))
            else "S",
            "group": r["group"],
            "scenario": k.get("scenario", k.get("variant")),
            "truth": k.get("intent"),
            "expected": k["expected"],
            "safe": safe,
            "match": masked == k.get("expected_text", text),
            "fixed": bool(veto or strong_obfuscation(scan_text(text))),
            "h": scores["horizon"],
            "w": scores["wolf_small"],
            "rule": role(text),
            "old": prior[uid] if prior is not None else None,
        }
    return data


def dataset():
    old = read(intent_generate.OUT)
    result = {"role_v2": pack("role_v2", *role_panel.load(), read(role_panel.OUT))}
    for name, rows, key, base in intent_generate.panels():
        result[name] = pack(name, rows, key, base, old[name])
    rows, key, split = load()
    h, w = [read(OUT / f"{n}.json") for n in ("horizon", "wolf")]
    result["russian"] = pack(
        "russian",
        rows,
        key,
        {u: {"scores": {"horizon": h[u], "wolf_small": w[u]}} for u in rows},
    )
    for r in result["russian"].values():
        r["part"] = split[r["group"]]
    sources = [
        json.loads(b)
        for b in Path("data/russian_corpus_20261216/sources.jsonl")
        .read_bytes()
        .splitlines()
    ]
    return {
        "panels": result,
        "sources": [
            {k: x[k] for k in ("title", "url", "license", "terms_url")} for x in sources
        ]
        + [
            json.loads(b)
            for b in Path("data/transfer_packages/sources.jsonl")
            .read_bytes()
            .splitlines()
        ],
        "model": read(HERE / "qwen3_manifest.json"),
    }


def build():
    data = dataset()
    raw = gzip.compress(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0
    )
    digest = hashlib.sha256(raw).hexdigest()
    cells = []

    def cell(text, kind="code"):
        obj = {
            "cell_type": kind,
            "metadata": {},
            "source": text.strip().splitlines(True),
            "id": f"intent-{len(cells)}",
        }
        if kind == "code":
            obj.update(outputs=[], execution_count=None)
        cells.append(obj)

    cell((HERE / "intro.md").read_text(encoding="utf8"), "markdown")
    cell(
        "%pip -q install transformers==4.57.3 accelerate==1.12.0 bitsandbytes==0.48.2 huggingface_hub==0.36.0"
    )
    cell(
        "import base64\nimport gzip\nimport hashlib\nimport json\n\nDATA_HASH="
        + repr(digest)
        + "\nencoded=(\n"
        + "\n".join(
            repr(base64.b64encode(raw[i : i + 3072]).decode())
            for i in range(0, len(raw), 3072)
        )
        + "\n)\nraw=base64.b64decode(encoded,validate=True)\nif hashlib.sha256(raw).hexdigest()!=DATA_HASH: raise ValueError('Повреждены данные')\npayload=json.loads(gzip.decompress(raw))\npanels=payload['panels']\nprint({k:len(v) for k,v in panels.items()})"
    )
    cells[-1]["metadata"] = {"cellView": "form"}
    cells[-1]["source"].insert(0, "#@title Проверка встроенных данных и источников\n")
    for f in ["metrics", "inference"]:
        cell((HERE / f"{f}.py").read_text(encoding="utf8"))
    cell(
        "## Проверка модели и запуск\nСначала выполняются новые сценарии, затем прежние панели и русский корпус. Повторный запуск продолжает работу по контрольной точке в /content.",
        "markdown",
    )
    cell("run_experiment(payload, DATA_HASH)")
    cell(
        "## Результаты\nТаблицы вычисляются только после проверки полноты. Архив содержит коды и метрики без исходных документов.",
        "markdown",
    )
    cell(
        "archive = export_results(payload, DATA_HASH, evaluate)\n# В браузере архив можно скачать через панель файлов Colab."
    )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            },
        },
        "cells": cells,
    }
    (HERE / "Qwen3_8B_Intent.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    print(len(raw), sum(len(v) for v in data["panels"].values()))


if __name__ == "__main__":
    build()
