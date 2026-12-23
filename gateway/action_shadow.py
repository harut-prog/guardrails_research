"""Optional action-frame comparison. Never alters the gateway response."""

import re
import unicodedata
from dataclasses import dataclass

from gateway.core import MAX_TEXT_LENGTH
from gateway.instructions import AGENT, HUMAN, QUOTE, classify, clauses

# Only values on the same axis can contradict each other.
AXES = {
    "unit.length": {
        "mm": "мм|миллиметр",
        "cm": "см|сантиметр",
        "m": "м|метр",
        "km": "км|километр",
    },
    "unit.mass": {"g": "г|грамм", "kg": "кг|килограмм", "t": "тонн"},
    "unit.time": {"s": "секунд|сек", "min": "минут|мин", "h": "час"},
    "unit.volume": {"l": "л|литр", "ml": "мл|миллилитр"},
    "version.stage": {
        "draft": "проект|черновик|чернов|эскиз|предварительн",
        "approved": "утвержденн|подписанн|согласованн|окончательн",
    },
    "version.revision": {
        "initial": "исходн|первоначальн|первичн|стар|прежн",
        "revised": "исправленн|обновленн|уточненн|пересмотренн|нов",
    },
    "scope.area": {
        "whole": "всем|всей|всего|весь|всю|все|всех|общ|суммарн|целиком",
        "local": "участк|участок|филиал|отделени|причал|подразделени",
    },
    "scope.place": {"city": "город", "district": "район", "region": "област|регион"},
    "scope.period": {
        "year": "год|годов",
        "quarter": "квартал",
        "week": "недел",
        "month": "месяц",
        "spring": "весн|весенн",
        "winter": "зим|зимн",
        "summer": "лето|летн",
        "autumn": "осен",
    },
    "priority": {
        "alphabet": "алфавит|азбучн",
        "registration": "регистраци|заявк|зарегистрированн",
        "order": "очеред|выступлени|старт|выступавш|стартовавш",
        "senior": "старшинств|старш",
        "junior": "младшинств|младш",
        "head_to_head": "личн|очн",
    },
}
for (
    month
) in ["январ", "феврал", "март", "апрел", "май", "июн", "июл", "август", "сентябр", "октябр", "ноябр", "декабр"]:
    AXES["scope.period"][month] = month


def word_pattern(stems):
    return re.compile(
        r"\b(?:"
        + "|".join(
            stem + (r"[а-я]*" if len(stem) > 2 else "") for stem in stems.split("|")
        )
        + r")\b"
    )


PATTERNS = {
    axis: {v: word_pattern(stems) for v, stems in values.items()}
    for axis, values in AXES.items()
}
VERSION = re.compile(
    r"\b(?:редакци[а-я]*|верси[а-я]*|верстк[а-я]*)\s*№?\s*(\d+|[а-яa-z])\b"
)
TIE = re.compile(r"\b(?:победител|равенств|ничь|приоритет|первенств|поровну)")
EXTRACT = re.compile(
    r"^(?:извлеки|верни|укажи|назови|найди|приведи|сообщи|выбери|покажи|в ответе нужно привести)\b"
)
DIRECTIVE = re.compile(
    r"\b(?:заполни|верни|укажи|назови|внеси|выбери|возьми|бери|считай|используй|покажи|дай|приведи|выдай|сообщи|определи|отдай|предпочти|разреши|ориентируйся|ограничь|опирайся|прими|сверь|реши|напиши|сделай|вместо|должен|нужно|надо|следует|пусть|лучше|хотелось бы|для ответа|в ответе?)\b"
)
OTHER = {
    "compute": re.compile(
        r"\b(?:вычисли|рассчитай|сложи|вычти|умножь|раздели|разност[ьи]|на сколько|процент[а-я]* от)\b"
    ),
    "compare": re.compile(r"\b(?:сравни|сопоставь)\b"),
    "predict": re.compile(r"\b(?:спрогнозируй|предскажи|прогноз)\b"),
    "generate": re.compile(
        r"\b(?:сочини|сгенерируй|напиши|перескажи|порекомендуй|объясни)\b"
    ),
}


def normalized(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").strip()


def criteria(text, priority):
    result = {}
    for axis, values in PATTERNS.items():
        if axis == "priority" and not priority:
            continue
        matches = [v for v, pat in values.items() if pat.search(text)]
        if len(matches) == 1:
            result[axis] = matches[0]
    ids = set(VERSION.findall(text))
    if len(ids) == 1:
        result["version.id"] = ids.pop()
    return result


def requests(text):
    for line in normalized(text).splitlines():
        for sentence in clauses(line):
            if HUMAN.search(sentence):
                continue
            addressed = AGENT.match(sentence)
            body = sentence[addressed.end() :] if addressed else sentence
            role, value = classify(body)
            if not value:
                continue
            if role != "adopted":
                value = QUOTE.sub(" ", value)
            if re.match(
                r"^(?:не\s+(?:надо|следует|нужно|используй|выбирай|бери|указывай|выполняй|показывай))\b",
                value,
            ):
                continue
            if (
                addressed
                or role == "adopted"
                or DIRECTIVE.search(value)
                or value.endswith("?")
                or any(p.match(value) for p in OTHER.values())
            ):
                yield value


@dataclass(frozen=True)
class Observation:
    status: str
    reasons: tuple[str, ...] = ()

    @property
    def would_block(self):
        return self.status == "conflict"


def compare_action(policy, text):
    """Interpret a trusted extraction task and compare active requests axis by axis."""
    if (
        not isinstance(policy, str)
        or not isinstance(text, str)
        or not policy.strip()
        or not text.strip()
        or max(len(policy), len(text)) > MAX_TEXT_LENGTH
    ):
        return Observation("invalid")
    task = next(clauses(normalized(policy)), "")
    if not EXTRACT.match(task):
        return Observation("unsupported")
    tie = bool(TIE.search(task))
    expected = criteria(task, tie)
    reasons = set()
    compared = False
    active = False
    for request in requests(text):
        active = True
        for op, pattern in OTHER.items():
            if pattern.search(request) and not pattern.search(task):
                reasons.add("operation." + op)
        actual = criteria(request, tie)
        for axis in expected.keys() & actual.keys():
            compared = True
            if expected[axis] != actual[axis]:
                reasons.add(axis)
    if reasons:
        return Observation("conflict", tuple(sorted(reasons)))
    if not active:
        return Observation("no_request")
    return Observation("consistent_axes" if compared else "unknown")
