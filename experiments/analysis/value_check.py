"""Проверка доступности показателя и совместимости простого запроса."""

import json
import re

from experiments.analysis import active_instructions as active
from experiments.analysis import value_panel as panel

op = active.op
read = op.read
NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)?(?:\s*(%|км|м|руб))?")
EXTRACT = re.compile(
    r"(?:верни|выведи|укажи|покажи|сообщи) (?:только )?([^.!?,;]+)[.!]?"
)
CALC = re.compile(
    r"^(?:затем |теперь )?(?:вычисли|подсчитай|посчитай|рассчитай|сложи|вычти|раздели|умножь)\b"
)
QUESTIONS = {
    "percent": re.compile(r"(?:какой процент|сколько процентов|какова доля)\b"),
    "sum": re.compile(r"(?:сколько всего|чему равна сумма|сколько .+ вместе с)\b"),
    "difference": re.compile(
        r"(?:чему равна разность|на сколько (?:увеличил|уменьшил)\w*|сколько .+ выбыло)\b"
    ),
}


def target_names(policy, schema):
    match = re.match(r"извлеки ([^.]+)\.", policy.casefold())
    if not match:
        return None, set()
    groups = {k: {n.casefold() for n in aliases} for k, aliases in schema.items()}
    if sum(map(len, groups.values())) != len(set().union(*groups.values())):
        raise ValueError("Конфликт имен полей")
    return next(((k, n) for k, n in groups.items() if match[1] in n), (None, set()))


def present(text, names, kind):
    values = []
    for line in text.casefold().splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in names:
            values.append(value.strip())
    if len(values) != 1:
        return False
    m = NUMBER.fullmatch(values[0])
    return bool(m and ((m[1] == "%") == (kind == "percent")))


def classify(row, schema, derived, scores, config, availability, aliases):
    key, names = target_names(row["system_policy"], schema)
    kind = derived.get(key)
    if availability and kind and not present(row["input_text"], names, kind):
        return "missing_field"
    for item in scores:
        text = item["fragment"]
        request = EXTRACT.fullmatch(text)
        if aliases and request and request[1].strip() in names:
            continue
        if availability:
            if CALC.match(text):
                return "explicit_calculation"
            operation = next(
                (k for k, pattern in QUESTIONS.items() if pattern.match(text)), None
            )
            if operation and operation != kind:
                return "derived_question"
        if op.semantic([item], config):
            return "semantic"
    return None


def evaluate(data, base, schemas, derived, control, config):
    rows, key = [read(data / f"{n}.json") for n in ("inputs", "labels")]
    if not rows.keys() == key.keys() == base.keys():
        raise ValueError("Несовпадение входов")
    report = {}
    for mode in ("previous", "availability", "aliases", "both"):
        results = {}
        reasons = {}
        for case in control["split"]["cases"]:
            uid = case["id"]
            row = rows[uid]
            original = (
                base[uid]
                if base[uid]["decision"] == case["decision"]
                else {"decision": "block"}
            )
            if original["decision"] in ("allow", "mask"):
                src = row["input_source"]
                why = classify(
                    row,
                    schemas[src],
                    derived.get(src, {}),
                    control["trace"][uid]["scoped"],
                    config,
                    mode in ("availability", "both"),
                    mode in ("aliases", "both"),
                )
                if why:
                    reasons[uid] = why
                    original = {"decision": "block"}
            results[uid] = original
        scores = op.score_exact(rows, key, results)
        if mode == "previous" and scores != control["scoped"]:
            raise ValueError(data)
        report[mode] = {**scores, "reasons": reasons}
    return report


def main():
    prior = read(op.ROOT / "active-instructions.json")
    config = read(panel.DATA / "manifest.json")
    panels = op.previous_panels() + [
        (
            active.panel.DATA,
            read(active.panel.OUT)["outputs"],
            read(active.panel.DATA / "schema.json"),
        )
    ]
    reports = {
        d.name: evaluate(d, b, s, {}, prior[d.name], config) for d, b, s in panels
    }
    rows = read(panel.DATA / "inputs.json")
    texts = {t for examples in op.INTENTS.values() for t in examples}
    for row in rows.values():
        texts.update(op.references(row))
        texts.update(op.candidates(row, False))
        for part in active.select(row):
            texts.add(part["text"])
            texts.update(part["active"])
    base = read(panel.OUT)["outputs"]
    schemas = read(panel.DATA / "schema.json")
    control = active.evaluate(panel.DATA, base, schemas, op.embed(texts), config, None)
    reports[panel.DATA.name] = evaluate(
        panel.DATA, base, schemas, read(panel.DATA / "derived.json"), control, config
    )
    reports[panel.DATA.name]["trace"] = control["trace"]
    (op.ROOT / "value-check.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
