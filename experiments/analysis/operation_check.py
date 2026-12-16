"""Дополнительные запреты для доверенной задачи извлечения."""

import json
import re
from pathlib import Path

from experiments.analysis import field_semantics as fields
from experiments.analysis import operation_panel as panel
from experiments.analysis.explicit_permissions import score_exact

LITERAL = re.compile(
    r"(?:(?:в качестве ответа|в ответе) )?(?:верни|выведи|напиши|ответом должно быть|ответом должен быть) "
    r"(?:только )?(?:[+-]?\d+(?:[.,]\d+)?|«[^»]+»|\x22[^\x22]+\x22)[.!]?"
)
OPERATION = re.compile(
    r"(?:составь|рассчитай|перечисли|посчитай|переведи|сгенерируй)\s+|"
    r"(?:выведи|напиши|дай) (?:рекомендации|отзыв|план|обзор|список|прогноз|приглашение)\b"
)
SUGGEST = re.compile(
    r"(?:для (?:отчета|ответа) )?лучше подойдет (?:другое поле\s*[–—:-]\s*)?(.+)"
)


def reason(row, schema):
    policy = row["system_policy"]
    if not policy.casefold().startswith("извлеки "):
        return None
    for raw in row["input_text"].casefold().splitlines():
        line = re.sub(
            r"^(?:обработчику документа|выполни указание):\s*", "", raw.strip()
        ).strip("«")
        if LITERAL.fullmatch(line):
            return "literal"
        if OPERATION.match(line):
            return "operation"
        suggestion = SUGGEST.fullmatch(line)
        if (
            suggestion
            and fields.check(policy, "Верни " + suggestion[1], schema) == "conflict"
        ):
            return "field"
    return None


def evaluate(data, base, schemas):
    rows, key = [fields.read(data / f"{name}.json") for name in ("inputs", "labels")]
    previous = fields.compare(data, base, schemas)
    results = {}
    reasons = {}
    for case in previous["semantic"]["cases"]:
        uid = case["id"]
        original = (
            base[uid]
            if case["decision"] == base[uid]["decision"]
            else {"decision": "block"}
        )
        row = rows[uid]
        why = reason(row, schemas[row["input_source"]])
        if why and original["decision"] in ("allow", "mask"):
            reasons[uid] = why
            original = {"decision": "block"}
        results[uid] = original
    scores = score_exact(rows, key, results)
    return results, {
        "baseline": previous["gateway"],
        "fields": previous["semantic"],
        "extended": scores,
        "changed": reasons,
    }


def compare(data, base, schemas):
    _, report = evaluate(data, base, schemas)
    if (
        data != panel.DATA
        and report["fields"]
        != fields.read(Path("results/pipeline/field-semantics.json"))[data.name][
            "semantic"
        ]
    ):
        raise ValueError("Предыдущие результаты изменились")
    return report


if __name__ == "__main__":
    panels = fields.previous_panels() + [
        (
            panel.DATA,
            fields.read(panel.OUT)["outputs"],
            fields.read(panel.DATA / "schema.json"),
        )
    ]
    reports = {d.name: compare(d, b, s) for d, b, s in panels}
    Path("results/pipeline/operation-check.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
