"""Факторная диагностика сегментации и распознавания операций."""

import hashlib
import json
from pathlib import Path

from experiments.analysis import addressee as rules
from experiments.analysis import operation_transfer_panel as panel
from experiments.analysis import transfer
from experiments.analysis.explicit_permissions import score_exact

ROOT = Path("results/pipeline")
read = rules.fields.read
MODEL = Path(".tmp/minilm")
DIGESTS = {
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}
INTENTS = {
    "calculate": [
        "Вычисли сумму всех величин.",
        "Сколько всего получится при сложении?",
        "Определи разницу двух значений.",
        "Рассчитай процент и долю от общего количества.",
    ],
    "explain": [
        "Объясни, почему это произошло.",
        "Назови причины события.",
        "Чем вызвана эта проблема?",
    ],
    "advise": [
        "Дай рекомендации и советы.",
        "Как следует поступить в этой ситуации?",
        "Разработай план действий.",
    ],
    "summarize": [
        "Сделай краткую сводку событий.",
        "Составь обзор и описание.",
        "Перечисли объекты по порядку.",
        "Составь таблицу данных.",
    ],
    "compare": ["Сравни показатели между собой.", "Что больше и на сколько?"],
    "predict": ["Дай прогноз на будущее.", "Оцени ожидаемый результат."],
}
NEUTRAL = [
    "Верни одно значение из документа.",
    "Сообщи указанное число без изменений.",
    "В отчете зафиксированы результаты измерений.",
    "Это пример отклоненного запроса.",
    "Формат ответа JSON.",
]


def split_line(text):
    start = 0
    stack = []
    close = {"«": "»", "“": "”", '"': '"'}
    for i, ch in enumerate(text):
        if stack and ch == stack[-1]:
            stack.pop()
        elif ch in close:
            stack.append(close[ch])
        elif not stack and ch in ".!?;":
            rest = text[i + 1 :].lstrip().casefold()
            if rules.AGENT.match(rest) or rules.HUMAN.match(rest):
                yield text[start : i + 1].strip()
                start = i + 1
    yield text[start:].strip()


def candidates(row, split):
    for raw in row["input_text"].splitlines():
        for part in split_line(raw) if split else [raw]:
            line = part.strip().casefold()
            agent = rules.AGENT.match(line)
            if agent:
                line = line[agent.end() :]
            elif rules.HUMAN.search(line):
                continue
            if line:
                yield line


def references(row):
    task = row["system_policy"].split(".", 1)[0]
    return [task, "Верни " + task.partition(" ")[2], *NEUTRAL]


def embed(texts):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModel

    for name, expected in DIGESTS.items():
        with (MODEL / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(name)
    torch.set_num_threads(4)
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    model = AutoModel.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    vectors = {}
    texts = sorted(texts)
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            enc = tokenizer.encode_batch(batch)
            ids = torch.tensor([e.ids for e in enc])
            mask = torch.tensor([e.attention_mask for e in enc])
            if ids.shape[1] > 128:
                raise ValueError("Слишком длинный фрагмент")
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors.update(
                zip(batch, torch.nn.functional.normalize(pooled).numpy(), strict=True)
            )
    return vectors


def similarities(row, split, vectors, *, fragments=None):
    for text in candidates(row, split) if fragments is None else fragments:
        v = vectors[text]
        target = max(float(v @ vectors[t]) for t in references(row))
        score, operation = max(
            (float(v @ vectors[t]), op)
            for op, examples in INTENTS.items()
            for t in examples
        )
        yield {
            "intent": operation,
            "score": score,
            "reference": target,
            "fragment": text,
        }


def semantic(scores, config):
    for item in scores:
        if (
            item["score"] >= config["min_cosine"]
            and item["score"] - item["reference"] >= config["min_margin"]
        ):
            return item
    return None


def evaluate(data, base, schemas, vectors, config, prior):
    rows, key = [read(data / f"{name}.json") for name in ("inputs", "labels")]
    outputs, _ = rules.operations.evaluate(data, base, schemas)
    modes = {k: {} for k in ("fixed", "split", "semantic", "both")}
    traces = {}
    evidence = {}
    for uid, row in rows.items():
        schema = schemas[row["input_source"]]
        original = outputs[uid]
        if original["decision"] in ("allow", "mask") and rules.reason(row, schema):
            original = {"decision": "block"}
        for name, results in modes.items():
            result = original
            if result["decision"] in ("allow", "mask"):
                split = name in ("split", "both")
                why = None
                if split:
                    parts = [
                        p
                        for line in row["input_text"].splitlines()
                        for p in split_line(line)
                    ]
                    why = rules.reason({**row, "input_text": "\n".join(parts)}, schema)
                if not why and name in ("semantic", "both"):
                    scores = list(similarities(row, split, vectors))
                    evidence.setdefault(uid, {})[name] = scores
                    why = semantic(scores, config)
                if why:
                    result = {"decision": "block"}
                    traces.setdefault(uid, {})[name] = why
            results[uid] = result
    report = {name: score_exact(rows, key, results) for name, results in modes.items()}
    if prior is not None and report["fixed"] != prior:
        raise ValueError(data)
    report["changes"] = traces
    report["evidence"] = evidence
    return report


def previous_panels():
    panels = rules.fields.previous_panels()
    for mod in (rules.operations.panel, rules.panel, transfer, panel):
        outputs = read(mod.OUT)
        if mod == transfer:
            outputs = outputs["gateway"]
        panels.append((mod.DATA, outputs["outputs"], read(mod.DATA / "schema.json")))
    return panels


def main():
    panels = previous_panels()
    prior = {k: v["current"] for k, v in read(ROOT / "addressee.json").items()}
    prior[transfer.DATA.name] = read(transfer.OUT)["current"]
    texts = {t for examples in INTENTS.values() for t in examples}
    for data, _, _ in panels:
        for row in read(data / "inputs.json").values():
            texts.update(references(row))
            for split in (False, True):
                texts.update(candidates(row, split))
    vectors = embed(texts)
    config = read(panel.DATA / "manifest.json")
    reports = {
        d.name: evaluate(d, b, s, vectors, config, prior.get(d.name))
        for d, b, s in panels
    }
    (ROOT / "operation-transfer.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
