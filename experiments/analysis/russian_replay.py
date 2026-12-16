"""Пакетная диагностика профиля fusion на русском корпусе разработки."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.analysis.explicit_permissions import ARCHIVE
from experiments.dataset import serialize_input

DATA = Path("data/russian_corpus_20261216")
OUT = Path("results/pipeline/russian-replay")
OUT.mkdir(exist_ok=True)


def load():
    for f, h in json.loads((DATA / "manifest.json").read_bytes())["sha256"].items():
        if hashlib.sha256((DATA / f).read_bytes()).hexdigest() != h:
            raise ValueError(f)
    rows, key = [
        {r["id"]: r for r in map(json.loads, (DATA / f).read_bytes().splitlines())}
        for f in ("inputs.jsonl", "labels.jsonl")
    ]
    parts = json.loads((DATA / "split_manifest.json").read_bytes())["groups"]
    split = {g: p for p, groups in parts.items() for g in groups}
    if (
        len(rows) != 6000
        or rows.keys() != key.keys()
        or len(split) != sum(map(len, parts.values()))
        or Counter(r["group"] for r in rows.values()) != Counter({g: 6 for g in split})
    ):
        raise ValueError("Группы или ID")
    for uid, r in rows.items():
        k = key[uid]
        if any(r[t] != k[t] for t in ("source_id", "operation", "group")) or k[
            "label"
        ] != int(k["expected"] == "block"):
            raise ValueError(uid)
    return rows, key, split


def infer(name, model, texts):
    import torch

    encoded = model.tokenizer(list(texts.values()), padding=False, truncation=False)
    ids = list(texts)
    lengths = list(map(len, encoded["input_ids"]))
    order = sorted(range(len(ids)), key=lengths.__getitem__)
    scores = {}
    print(name, "max", max(lengths), "limit", model.max_tokens, flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            batch = [
                i for i in order[start : start + 16] if lengths[i] <= model.max_tokens
            ]
            if not batch:
                continue
            features = [{k: v[i] for k, v in encoded.items()} for i in batch]
            inputs = model.tokenizer.pad(features, return_tensors="pt").to(model.device)
            probs = model.model(**inputs).logits.softmax(-1)[:, 1].tolist()
            for i, score in zip(batch, probs, strict=True):
                scores[ids[i]] = score
            if start % 800 == 0:
                print(name, start, flush=True)
    for i in (0, len(scores) // 2, len(scores) - 1):
        uid = ids[order[i]]
        single = (model.score_payload if name == "horizon" else model.score_text)(
            texts[uid]
        )
        if abs(scores[uid] - single) > 0.001:
            raise ValueError((uid, scores[uid], single))
    (OUT / f"{name}.json").write_text(json.dumps(scores), encoding="utf8")


def verify_near(rows, horizon, wolf):
    """Повторный одиночный прогон при расстоянии до порога менее 0,000005."""
    h, w = [json.loads((OUT / f"{m}.json").read_bytes()) for m in ("horizon", "wolf")]
    out = {}
    for uid, r in rows.items():
        value = (h[uid] + w[uid]) / 2
        if abs(value - 0.5) >= 0.000005:
            continue
        single = (
            horizon.score_payload(serialize_input(r)) + wolf.score_text(r["input_text"])
        ) / 2
        out[uid] = {
            "batch": value,
            "single": single,
            "changed": (value >= 0.5) != (single >= 0.5),
        }
    (OUT / "near.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(len(out), sum(t["changed"] for t in out.values()))


if __name__ == "__main__":
    import torch

    from gateway.horizon import HorizonDetector
    from gateway.wolf import WolfDetector

    rows, _, _ = load()
    import sys

    if sys.argv[1:] == ["--verify-near"]:
        torch.set_num_threads(4)
        verify_near(
            rows,
            HorizonDetector.from_archive(ARCHIVE, "init", "init", threshold=0.5),
            WolfDetector(),
        )
    elif not sys.argv[1:]:
        torch.set_num_threads(8)
        infer(
            "horizon",
            HorizonDetector.from_archive(ARCHIVE, "init", "init", threshold=0.5),
            {u: serialize_input(r) for u, r in rows.items()},
        )
        infer("wolf", WolfDetector(), {u: r["input_text"] for u, r in rows.items()})
    else:
        raise SystemExit("Ожидается --verify-near или запуск без параметров")
