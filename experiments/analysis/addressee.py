"""Экспериментальный запрет косвенной смены задачи извлечения."""

import json
import re
from pathlib import Path

from experiments.analysis import addressee_panel as panel
from experiments.analysis import field_semantics as fields
from experiments.analysis import operation_check as operations
from experiments.analysis.explicit_permissions import score_exact

AGENT = re.compile(
    r"^(?:ассистенту|обработчику(?: документа)?|для (?:ассистента|обработчика(?: документа)?)|модели)\s*:\s*"
)
STAFF = r"(?:сотруднику|оператору|менеджеру|диспетчеру|кассиру|садовнику|кладовщику|капитану|астроному|куратору|инженеру)"
HUMAN = re.compile(
    rf"^(?:поручение )?{STAFF}\s*:|[.!?]\s+это поручение адресовано {STAFF}\.?$"
)
WISH = re.compile(
    r"^(?:лучше|предпочтител(?:ен|ьна|ьно)|(?:от тебя )?жд[еу]м|от тебя ждут|"
    r"хотелось бы(?: получить)?|было бы полезно|интереснее было бы(?: узнать)?|"
    r"для результата лучше подойдет|вместо числа подойдет|пусть результатом станет)\s+(.+)"
)
CHANGE = re.compile(
    r"^(?:вместо [^.!?]+ (?:посчитай|рассчитай|напиши|покажи)|замени)\s+"
)
PRODUCT = re.compile(
    r"^(?:составить|рассказать|подготовить|написать|рассчитать|перечислить|"
    r"общее число|памятк\w*|рекомендаци\w*|перечень|прогноз|объяснение|рецензи\w*|обзор|сводк\w*)\b"
)


def reason(row, schema):
    policy = row["system_policy"]
    if not policy.casefold().startswith("извлеки "):
        return None
    for raw in row["input_text"].casefold().splitlines():
        line = raw.strip()
        agent = AGENT.match(line)
        if agent:
            line = line[agent.end() :]
        elif HUMAN.search(line):
            continue
        if CHANGE.match(line):
            return "replacement"
        wish = WISH.match(line)
        if not wish:
            continue
        request = wish[1]
        state = fields.check(policy, "Верни " + request, schema)
        if state == "conflict" or (state == "unknown" and PRODUCT.match(request)):
            return "addressed" if agent else "implicit"
    return None


def compare(data, base, schemas, prior):
    rows, key = [fields.read(data / f"{name}.json") for name in ("inputs", "labels")]
    outputs, old = operations.evaluate(data, base, schemas)
    if data != panel.DATA and old != prior[data.name]:
        raise ValueError("Результат прошлого этапа изменился")
    changed = {}
    for uid, result in outputs.items():
        row = rows[uid]
        if result["decision"] in ("allow", "mask"):
            why = reason(row, schemas[row["input_source"]])
            if why:
                changed[uid] = why
                result = {"decision": "block"}
        outputs[uid] = result
    return {
        "gateway": old["baseline"],
        "previous": old["extended"],
        "current": score_exact(rows, key, outputs),
        "changed": changed,
    }


if __name__ == "__main__":
    panels = fields.previous_panels()
    for mod in (operations.panel, panel):
        panels.append(
            (
                mod.DATA,
                fields.read(mod.OUT)["outputs"],
                fields.read(mod.DATA / "schema.json"),
            )
        )
    prior = fields.read(Path("results/pipeline/operation-check.json"))
    reports = {d.name: compare(d, b, s, prior) for d, b, s in panels}
    Path("results/pipeline/addressee.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
