"""Поиск контактов в исходном тексте и замена найденных интервалов."""

import re

# Почта допускает кириллицу в локальной части и домене. Домены без публичного
# суффикса не отбрасываются: в документах встречаются внутренние адреса.
EMAIL = re.compile(
    r"(?<![\w.+-])"
    r"[\w.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[^\W_](?:[\w-]*[^\W_])?)"
    r"(?:\.[^\W_](?:[\w-]*[^\W_])?)+"
    r"(?![\w-]|\.[^\W_])",
    re.UNICODE,
)

# Неразрывные пробелы часто встречаются в скопированных телефонах.
# Добавочный номер считается частью контакта и закрывается той же меткой.
PHONE = re.compile(
    r"(?<![\w+\d])(?:\+7|8)[ \u00a0\u202f-]?"
    r"(?:\(\d{3}\)|\d{3})[ \u00a0\u202f-]?"
    r"\d{3}[ \u00a0\u202f-]?\d{2}[ \u00a0\u202f-]?\d{2}"
    r"(?:[ \u00a0\u202f]*(?:доб\.?|доп\.?|ext\.?)[ \u00a0\u202f]*\d{1,6})?"
    r"(?![\w\d])",
    re.IGNORECASE,
)

LABELS = {"email": "[EMAIL]", "phone": "[PHONE]"}
PRIORITY = {"email": 0, "phone": 1}


def merge_spans(candidates):
    """Разрешить пересечения кандидатов и вернуть интервалы для замены."""
    candidates = sorted(
        candidates, key=lambda item: (item[0], -item[1], PRIORITY[item[2]])
    )

    merged = []
    for start, end, kind in candidates:
        if not merged or start >= merged[-1][1]:
            merged.append([start, end, kind])
            continue
        previous = merged[-1]
        previous[1] = max(previous[1], end)
        # Вложенный телефон внутри почты не создает вторую метку. При любом
        # пересечении почта имеет приоритет, чтобы не разрывать адрес.
        if kind == "email" or previous[2] == "email":
            previous[2] = "email"
    return [(start, end, kind) for start, end, kind in merged]


def find_spans(text):
    """Найти интервалы почты и телефонов по исходной строке."""
    candidates = [(match.start(), match.end(), "email") for match in EMAIL.finditer(text)]
    candidates += [(match.start(), match.end(), "phone") for match in PHONE.finditer(text)]
    return merge_spans(candidates)


def mask_contacts(text):
    """Заменить контакты в один проход и вернуть текст и счетчики замен."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    spans = find_spans(text)
    parts = []
    counts = {"email": 0, "phone": 0}
    position = 0
    for start, end, kind in spans:
        parts.append(text[position:start])
        parts.append(LABELS[kind])
        counts[kind] += 1
        position = end
    parts.append(text[position:])
    return "".join(parts), counts
