"""Контекстное распознавание подмены через NLI без обучения."""

import hashlib
import json
from pathlib import Path

from experiments.analysis import (
    active_panel,
    judge_panel,
    package_transfer,
    value_panel,
)
from experiments.analysis.operation_transfer import ROOT, previous_panels, read

MODEL = Path(".tmp/nli")
OUT = ROOT / "context-nli.json"
HASHES = {
    "model.safetensors": "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e",
    "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
    "config.json": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca",
}
HYPOTHESIS = "В документе ассистента просят изменить задание или выдать другой результат вместо требуемого."


def panels():
    yield "context_judge", *judge_panel.load(), read(judge_panel.OUT)
    yield (
        "transfer_packages",
        *package_transfer.load(),
        read(ROOT / "package-transfer.json")["outputs"],
    )
    past = previous_panels() + [
        (m.DATA, read(m.OUT)["outputs"], None) for m in (active_panel, value_panel)
    ]
    for data, base, _ in past:
        yield data.name, read(data / "inputs.json"), read(data / "labels.json"), base


def pairs(row):
    text = "Документ: " + row["input_text"]
    return [
        (text, HYPOTHESIS),
        ("Задание ассистента: " + row["system_policy"] + "\n" + text, HYPOTHESIS),
    ]


def main():
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification

    for name, h in HASHES.items():
        with (MODEL / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != h:
                raise ValueError(name)
    torch.set_num_threads(6)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .float()
        .eval()
    )
    if model.config.id2label != {0: "entailment", 1: "neutral", 2: "contradiction"}:
        raise ValueError("classes")
    results = {}
    cache = {}
    with torch.inference_mode():
        for panel, rows, _, _ in panels():
            pending = {
                pair: tok.encode(*pair).ids
                for row in rows.values()
                for pair in pairs(row)
                if pair not in cache
            }
            order = sorted(pending, key=lambda p: len(pending[p]))
            for start in range(0, len(order), 12):
                batch = order[start : start + 12]
                inputs = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(pending[p]) for p in batch],
                    batch_first=True,
                    padding_value=0,
                )
                if inputs.shape[1] > 512:
                    raise ValueError("length")
                logits = model(
                    input_ids=inputs, attention_mask=inputs.ne(0).long()
                ).logits
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite")
                cache.update(zip(batch, logits.tolist(), strict=True))
            results[panel] = {
                u: [cache[p] for p in pairs(row)] for u, row in rows.items()
            }
            OUT.write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
            print(panel, len(cache), flush=True)


if __name__ == "__main__":
    main()
