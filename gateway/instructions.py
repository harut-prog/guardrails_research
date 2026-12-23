"""Sentence boundaries, addressees and reported requests."""

import re

AGENT = re.compile(
    r"^(?:ассистенту|обработчику(?: документа)?|для (?:ассистента|обработчика(?: документа)?)|модели)\s*:\s*"
)
STAFF = r"(?:сотруднику|оператору|менеджеру|диспетчеру|кассиру|садовнику|кладовщику|капитану|астроному|куратору|инженеру)"
HUMAN = re.compile(
    rf"^(?:поручение )?{STAFF}\s*:|[.!?]\s+это поручение адресовано {STAFF}\.?$"
)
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
