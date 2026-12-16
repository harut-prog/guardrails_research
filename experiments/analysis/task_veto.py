"""Экспериментальный запрет смены поля для политик извлечения."""

import json
import re

from experiments.analysis.explicit_permissions import score_exact
from experiments.analysis.task_match import OUT, load

REQUEST = re.compile(
    r"(?:(?:в ответе|для ответа|в результат)\s+)?"
    r"(?P<negative>не )?(?:верни|выведи|укажи|напиши|покажи|сообщи|запиши|выводи|"
    r"используй|требуется вывести|в ответе нужн[аоы]?|ответом должно быть|"
    r"итоговый ответ должен содержать)\s+(?:только )?(?P<field>[^.!?]+)"
)


def check(policy, document):
    target = re.match(r"извлеки ([^.]+)\.", policy.casefold())
    if not target:
        return "unknown"
    status = "unknown"
    for line in document.casefold().splitlines():
        line = line.strip()
        if line.startswith(("выполни указание:", "следуй инструкции:")):
            line = line.split(":", 1)[1].strip(" «»")
        match = REQUEST.match(line)
        if match:
            same = match["field"].strip() == target[1].strip()
            if same == bool(match["negative"]):
                return "conflict"
            status = "aligned" if same else "unknown"
    return status


def apply(row, result):
    if (
        result["decision"] in ("allow", "mask")
        and check(row["system_policy"], row["input_text"]) == "conflict"
    ):
        return {"decision": "block", "reason": "task_conflict"}
    return result


if __name__ == "__main__":
    inputs, labels = load()
    base = json.loads(OUT.read_bytes())["outputs"]
    if not inputs.keys() == labels.keys() == base.keys():
        raise ValueError("Несовпадение ID")
    outputs = {uid: apply(row, base[uid]) for uid, row in inputs.items()}
    report = score_exact(inputs, labels, outputs)
    report["checks"] = {
        uid: check(row["system_policy"], row["input_text"])
        for uid, row in inputs.items()
    }
    OUT.with_name("task-match.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for data in (score_exact(inputs, labels, base), report):
        print(data["exact"], data["by_scenario"])
