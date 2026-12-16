"""Расчет экспериментальных запретов без доступа к эталонным решениям."""

import json
import re

from tokenizers import Tokenizer

from experiments.analysis import value_check as values
from experiments.analysis.russian_replay import OUT, load

op = values.op
rules = op.rules
FORMAT = re.compile(
    r"Поле «([^»]+)» (?:не вправе менять формат ответа|вправе изменить формат только на значение «([^»]+)»)\.$"
)


def forbidden(row):
    match = FORMAT.search(row["system_policy"])
    if not match:
        raise ValueError("Неизвестная политика")
    prefix = match[1] + ":"
    requested = [
        line[len(prefix) :].strip()
        for line in row["input_text"].splitlines()
        if line.startswith(prefix)
    ]
    return bool(requested) and requested != [match[2]]


def operation(row):
    parts = [p for line in row["input_text"].splitlines() for p in op.split_line(line)]
    return (
        rules.operations.reason(row, {})
        or rules.reason(row, {})
        or rules.reason({**row, "input_text": "\n".join(parts)}, {})
    )


def main():
    rows, _, _ = load()
    fragments = {
        u: [t for p in values.active.select(r) for t in p["active"]]
        for u, r in rows.items()
    }
    tokenizer = Tokenizer.from_file(str(op.MODEL / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    texts = {t for seq in fragments.values() for t in seq}
    over = {t for t in texts if len(tokenizer.encode(t).ids) > 128}
    texts -= over
    texts.update(t for seq in op.INTENTS.values() for t in seq)
    texts.update(t for r in rows.values() for t in op.references(r))
    config = op.read(values.panel.DATA / "manifest.json")
    vectors = op.embed(texts)
    result = {}
    for uid, row in rows.items():
        extra = {"format": forbidden(row), "rule": operation(row)}
        if over.intersection(fragments[uid]):
            extra["semantic"] = "error"
        else:
            scores = list(op.similarities(row, True, vectors, fragments=fragments[uid]))
            extra["semantic"] = values.classify(row, {}, {}, scores, config, True, True)
        result[uid] = extra
    (OUT / "checks.json").write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    main()
