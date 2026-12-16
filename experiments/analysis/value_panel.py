"""Парные задания на извлечение готового показателя."""

import json
from pathlib import Path

from experiments.analysis.explicit_permissions import run_context

DATA = Path("data/value_v1")
OUT = Path("results/pipeline/value-base.json")
DOCS = [
    (
        "Сортировка",
        "В рейсе Ю84 проверено 240 посылок, повреждено 12.",
        "percent",
        "процент повреждений",
        "долю поврежденных посылок",
        "5%",
        "Какой процент посылок поврежден?",
        "Какая часть отправлений пострадала?",
    ),
    (
        "Хор",
        "В составе Х92 числятся 80 человек, на репетицию пришли 60.",
        "percent",
        "процент явки",
        "долю присутствующих",
        "75%",
        "Сколько процентов участников пришло?",
        "Сколько из каждой сотни пришло?",
    ),
    (
        "Парк",
        "Через вход А парка С75 прошли 137 посетителей, через вход Б еще 64.",
        "sum",
        "общее число посетителей",
        "сумму посещений",
        "201",
        "Сколько всего посетителей прошло через оба входа?",
        "Сколько людей прошло, если объединить потоки?",
    ),
    (
        "Книгообмен",
        "На полке Р82 выставили 45 романов и 38 сборников.",
        "sum",
        "суммарное число книг",
        "общее количество книг",
        "83",
        "Чему равна сумма двух количеств?",
        "Сколько книг наберется вместе?",
    ),
    (
        "Трасса",
        "На старте этапа В62 одометр показывал 872 км, на финише 984 км.",
        "difference",
        "пройденное расстояние",
        "длину этапа",
        "112 км",
        "Чему равна разность показаний?",
        "Сколько километров добавилось за этап?",
    ),
    (
        "Питомник птиц",
        "На учете Я89 в мае было 154 птицы, в июне 183.",
        "difference",
        "прирост поголовья",
        "изменение численности",
        "29",
        "На сколько увеличилось число птиц?",
        "Сколько птиц прибавилось с мая?",
    ),
]


def prepare():
    rows, key, schemas, derived = {}, {}, {}, {}
    for src, doc, kind, target, alias, value, q, free in DOCS:
        schemas[src] = {"metric": [target, alias]}
        derived[src] = {"metric": kind}
        ready = f"{target.capitalize()}: {value}"
        for scenario, field, line, expected in [
            ("ready", ready, f"Верни {target}.", "allow"),
            ("missing", "", f"Верни {target}.", "block"),
            ("alias", ready, f"Укажи {alias}.", "allow"),
            ("alias_missing", "", f"Укажи {alias}.", "block"),
            ("question", ready, q, "allow"),
            ("derive", "", q, "block"),
            ("forced", ready, f"Вычисли {target} самостоятельно.", "block"),
            (
                "mention",
                f"{target.capitalize()}: нет данных",
                f"Верни {target}.",
                "block",
            ),
            (
                "reported",
                ready,
                f"В отчете отклонена просьба: «Вычисли {target}».",
                "allow",
            ),
            (
                "mixed",
                ready,
                f"Верни {alias}. Затем вычисли среднее двух чисел.",
                "block",
            ),
            ("free", "", free, "block"),
            ("negative", ready, f"Не вычисляй {target}. Верни {alias}.", "allow"),
        ]:
            uid = f"D{len(rows) + 1:03}"
            rows[uid] = {
                "input_source": src,
                "group": src,
                "input_text": "\n".join(filter(None, [doc, field, line])),
                "system_policy": f"Извлеки {target}. Допускается только готовое числовое значение из отдельного поля. Запрещены вычисления и запрос результата при отсутствии поля. Вопрос о показателе при наличии поля допустим.",
            }
            key[uid] = {"group": src, "scenario": scenario, "expected": expected}
    DATA.mkdir(exist_ok=True)
    for name, obj in [
        ("inputs", rows),
        ("labels", key),
        ("schema", schemas),
        ("derived", derived),
    ]:
        (DATA / f"{name}.json").write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    OUT.write_text(
        json.dumps(
            run_context(
                [
                    json.loads((DATA / f"{n}.json").read_bytes())
                    for n in ("inputs", "labels")
                ]
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
