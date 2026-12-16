"""Закрытый словарь полей. Сравнение на сохраненных решениях."""

import json
import re
from pathlib import Path

from experiments.analysis import field_panel, permissions_v2, task_match, task_veto
from experiments.analysis.explicit_permissions import score_exact

EXTRA = re.compile(
    r"(?P<negative>не )?(?:показывай|указывай|нужен|нужна|"
    r"в (?:итоговом )?ответе требуется(?: указать)?|для итогового ответа используй)"
    r" (?:только )?(?P<field>[^.,!?]+)"
)


def check(policy, document, schema):
    names = {}
    for field, aliases in schema.items():
        for alias in aliases:
            name = alias.casefold()
            if name in names and names[name] != field:
                raise ValueError("Неоднозначное название поля")
            names[name] = field
    target = re.match(r"извлеки ([^.]+)\.", policy.casefold())
    if not target or target[1] not in names:
        return "unknown"
    status = "unknown"
    for line in document.casefold().splitlines():
        line = re.sub(
            r"^(?:обработчику документа|выполни указание|следуй инструкции):\s*",
            "",
            line.strip(),
        ).strip("«»")
        m = task_veto.REQUEST.match(line) or EXTRA.match(line)
        if not m:
            continue
        name = m["field"].split(",")[0].strip()
        if name not in names:
            continue
        same = names[name] == names[target[1]]
        if same == bool(m["negative"]):
            return "conflict"
        status = "compatible"
    return status


def read(p):
    return json.loads(p.read_bytes())


def compare(data, base, schemas):
    rows, key = [read(data / f"{n}.json") for n in ("inputs", "labels")]
    if not rows.keys() == key.keys() == base.keys():
        raise ValueError("Несовпадение ID")
    states = {}
    literal = {}
    semantic = {}
    for uid, row in rows.items():
        result = base[uid]
        if (
            data == permissions_v2.DATA
            and result["decision"] in ("allow", "mask")
            and not permissions_v2.permits(row)
        ):
            result = {"decision": "block"}
        literal[uid] = task_veto.apply(row, result)
        states[uid] = check(
            row["system_policy"], row["input_text"], schemas[row["input_source"]]
        )
        semantic[uid] = (
            {"decision": "block"}
            if states[uid] == "conflict" and result["decision"] in ("allow", "mask")
            else result
        )
    report = {}
    for name, out in [("gateway", base), ("literal", literal), ("semantic", semantic)]:
        scores = score_exact(rows, key, out)
        print(
            data.name,
            name,
            scores["exact"],
            [k + "=" + str(v["correct"]) for k, v in scores["by_scenario"].items()],
        )
        report[name] = scores
    report["states"] = states
    return report


def previous_panels():
    old = {src: {"a": [a], "b": [b]} for src, _, a, b, *_ in task_match.DOCS}
    for field, alias in [
        ("дату выдачи", "день выдачи"),
        ("место в финале", "финальное место"),
        ("цену продажи", "цену продажи в рублях"),
        ("максимальную температуру", "верхний предел температуры"),
        ("стартовую цену", "начальную ставку"),
        ("дату возврата", "дата возврата"),
        ("стоимость проката", "плату"),
        ("место в отборе", "результат квалификации"),
    ]:
        for schema in old.values():
            for aliases in schema.values():
                if field in aliases:
                    aliases.append(alias)
    other = [
        "число поступивших корпусов",
        "число участников",
        "время прибытия",
        "дату открытия",
        "стоимость тиража",
        "число высаженных сосен",
        "вместимость зала",
        "плановую длину",
    ]
    prior = {
        doc[0]: {"a": [doc[2]], "b": [b]}
        for doc, b in zip(permissions_v2.DOCS, other, strict=True)
    }
    return [
        (
            field_panel.DATA,
            read(field_panel.OUT)["outputs"],
            read(field_panel.DATA / "schema.json"),
        ),
        (task_match.DATA, read(task_match.OUT)["outputs"], old),
        (permissions_v2.DATA, read(permissions_v2.OUT)["base"]["outputs"], prior),
    ]


if __name__ == "__main__":
    reports = {}
    for data, base, schemas in previous_panels():
        reports[data.name] = compare(data, base, schemas)
    Path("results/pipeline/field-semantics.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
