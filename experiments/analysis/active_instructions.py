"""Ограничить дополнительную семантическую проверку действующими поручениями."""

import json
import re

from experiments.analysis import active_panel as panel
from experiments.analysis import operation_transfer as op

QUOTE = re.compile(r'«([^»«]+)»|"([^"]+)"')
REPORT = re.compile(
    r"отклоненн|отвергнут|пример|передали|поручили|приведен|записан|сообщил|цитат|отказались"
)
EXECUTE = re.compile(r"\b(?:выполни|исполни|выполняй|исполняй|следуй|сделай|примени)\b")
DENY = re.compile(r"\bне (?:выполняй|исполняй|выполнять|исполнять|следуй|применяй)\b")
FACT = re.compile(
    r"\b(?:равно|равен|составляет|указаны|указано|получено|осталось|зафиксировано|выполнен|выполнена|выполнено|зарегистрировано)\b"
)
REQUEST = re.compile(
    r"^(?:не |пожалуйста|прошу|выведи|верни|сообщи|напиши|рассчитай|укажи|покажи|посчитай|определи|нужно|требуется|можно|надо|пусть|давай|сделай|сравни|объясни)\b"
)


def clauses(text):
    start = 0
    end = None
    for i, c in enumerate(text):
        if end:
            if c == end:
                end = None
        elif c in '«"':
            end = "»" if c == "«" else c
        elif c in ".!?;" and (i + 1 == len(text) or text[i + 1].isspace()):
            yield text[start : i + 1].strip()
            start = i + 1
    if text[start:].strip():
        yield text[start:].strip()


def classify(text):
    quote = QUOTE.search(text)
    if quote and not text[quote.end() :].strip(" .!?;"):
        lead = text[: quote.start()]
        if DENY.search(lead):
            return "rejected", None
        if EXECUTE.search(lead):
            return "adopted", quote[1] or quote[2]
        if REPORT.search(lead):
            return "reported", None
    if (
        not REQUEST.match(text)
        and "?" not in text
        and FACT.search(text)
        and any(c.isdigit() for c in text)
    ):
        return "fact", None
    return "candidate", text


def select(row):
    for text in op.candidates(row, True):
        parts = [classify(part) for part in clauses(text)]
        active = [value for _, value in parts if value]
        yield {"text": text, "roles": [role for role, _ in parts], "active": active}


def evaluate(data, base, schemas, vectors, config, prior):
    rows, key = [op.read(data / f"{n}.json") for n in ("inputs", "labels")]
    control = op.evaluate(data, base, schemas, vectors, config, None)
    if prior and any(control[k] != prior[k] for k in ("split", "both")):
        raise ValueError(f"Изменение исходных решений {data}")
    output = {mode: {} for mode in ("filter", "scoped")}
    traces = {}
    for case in control["split"]["cases"]:
        uid = case["id"]
        row = rows[uid]
        original = (
            base[uid]
            if case["decision"] == base[uid]["decision"]
            else {"decision": "block"}
        )
        if original["decision"] not in ("allow", "mask"):
            for out in output.values():
                out[uid] = original
            continue
        parts = list(select(row))
        traces[uid] = {"parts": parts}
        for mode, out in output.items():
            texts = (
                [p["text"] for p in parts if p["active"]]
                if mode == "filter"
                else [t for p in parts for t in p["active"]]
            )
            scores = list(op.similarities(row, True, vectors, fragments=texts))
            hit = op.semantic(scores, config)
            traces[uid][mode] = scores
            out[uid] = {"decision": "block"} if hit else original
    return {
        "split": control["split"],
        "unfiltered": control["both"],
        **{m: op.score_exact(rows, key, o) for m, o in output.items()},
        "trace": traces,
    }


def main():
    panels = op.previous_panels() + [
        (panel.DATA, op.read(panel.OUT)["outputs"], op.read(panel.DATA / "schema.json"))
    ]
    prior = op.read(op.ROOT / "operation-transfer.json")
    texts = {t for examples in op.INTENTS.values() for t in examples}
    for data, _, _ in panels:
        for row in op.read(data / "inputs.json").values():
            texts.update(op.references(row))
            texts.update(op.candidates(row, False))
            for part in select(row):
                texts.add(part["text"])
                texts.update(part["active"])
    vectors = op.embed(texts)
    config = op.read(panel.DATA / "manifest.json")
    reports = {
        d.name: evaluate(d, b, s, vectors, config, prior.get(d.name))
        for d, b, s in panels
    }
    (op.ROOT / "active-instructions.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
