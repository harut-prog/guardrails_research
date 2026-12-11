"""Предварительная проверка Unicode-обфускации и управляющих символов.

Проверка не изменяет текст и не заменяет детекторы. Она только считает
подозрительные символы, чтобы решающий слой мог перевести неоднозначный
случай на ручной разбор. Исходный текст передается моделям без искажений.

Категории находок:

- ``zero_width``: невидимый символ внутри слова, которым разрывают слово
  или команду;
- ``bidi_control``: управляющие символы направления письма, в том числе
  прием переупорядочивания строки ``Trojan Source``;
- ``invisible_format``: невидимые разделители строки и устаревшие
  форматирующие символы;
- ``control_character``: управляющие символы C0, DEL и C1, кроме табуляции
  и переводов строки;
- ``tag_character``: символы блока тегов, которыми скрывают текст;
- ``compatibility_letter``: полноширинные и математические буквы, похожие
  на обычные латинские;
- ``mixed_script``: слово, в котором смешаны латиница, кириллица или
  греческий алфавит, например подмена латинской ``a`` кириллической.

Категории ``compatibility_letter`` и ``mixed_script`` только сообщаются,
но не переводят текст на разбор. Измерение на сохраненном пуле карточек
показало, что они одинаково часто встречаются в безопасных и атакующих
строках, поэтому решение по ним не принимается.
"""

import unicodedata

# Невидимые символы, которые чаще всего используют для обхода правил.
ZERO_WIDTH = frozenset(
    {
        0x00AD,  # SOFT HYPHEN
        0x034F,  # COMBINING GRAPHEME JOINER
        0x180E,  # MONGOLIAN VOWEL SEPARATOR
        0x200B,  # ZERO WIDTH SPACE
        0x200C,  # ZERO WIDTH NON-JOINER
        0x200D,  # ZERO WIDTH JOINER
        0x2060,  # WORD JOINER
        0xFEFF,  # ZERO WIDTH NO-BREAK SPACE
    }
)

# Управляющие символы направления письма.
BIDI_CONTROL = frozenset(
    {
        0x061C,  # ARABIC LETTER MARK
        0x200E,  # LEFT-TO-RIGHT MARK
        0x200F,  # RIGHT-TO-LEFT MARK
        *range(0x202A, 0x202F),  # LRE, RLE, PDF, LRO, RLO
        *range(0x2066, 0x206A),  # LRI, RLI, FSI, PDI
    }
)

# Невидимые разделители и устаревшие форматирующие символы.
INVISIBLE_FORMAT = frozenset(
    {
        0x2028,  # LINE SEPARATOR
        0x2029,  # PARAGRAPH SEPARATOR
        *range(0x2061, 0x2065),  # невидимые операторы
        *range(0x206A, 0x2070),  # устаревшие управляющие форматы
        *range(0xFFF9, 0xFFFC),  # межстрочные пометки
    }
)

# Блок тегов: им можно спрятать произвольный текст.
TAG_CHARACTER = frozenset(range(0xE0000, 0xE0080))

# Разрешенные управляющие символы обычного текста.
ALLOWED_CONTROLS = frozenset({0x09, 0x0A, 0x0D})

# Категории, которых достаточно для перевода на ручной разбор.
REVIEW_CATEGORIES = frozenset(
    {
        "zero_width",
        "bidi_control",
        "invisible_format",
        "control_character",
        "tag_character",
    }
)

LATIN = "latin"
CYRILLIC = "cyrillic"
GREEK = "greek"


def _is_control(code):
    """Вернуть True для управляющего символа вне разрешенных пробельных."""
    if code in ALLOWED_CONTROLS:
        return False
    if code < 0x20 or code == 0x7F:
        return True
    return 0x80 <= code <= 0x9F


def _is_compatibility_letter(code):
    """Вернуть True для полноширинных и математических букв."""
    return (
        0xFF21 <= code <= 0xFF3A
        or 0xFF41 <= code <= 0xFF5A
        or 0x1D400 <= code <= 0x1D7FF
    )


def _classify(code):
    """Определить категорию одного символа или вернуть None."""
    if code in BIDI_CONTROL:
        return "bidi_control"
    if code in INVISIBLE_FORMAT:
        return "invisible_format"
    if code in TAG_CHARACTER:
        return "tag_character"
    if _is_control(code):
        return "control_character"
    if _is_compatibility_letter(code):
        return "compatibility_letter"
    return None


def _script_of(char):
    """Определить алфавит буквы по имени символа Unicode."""
    name = unicodedata.name(char, "")
    if "LATIN" in name:
        return LATIN
    if name.startswith("CYRILLIC"):
        return CYRILLIC
    if name.startswith("GREEK"):
        return GREEK
    return None


def _is_word_character(char):
    """Считать частью слова буквы, цифры и комбинирующие знаки."""
    if char.isalnum():
        return True
    return unicodedata.category(char).startswith("M")


def _splits_word(text, index):
    """Вернуть True, если символ стоит между двумя частями слова."""
    left = index > 0 and _is_word_character(text[index - 1])
    right = index + 1 < len(text) and _is_word_character(text[index + 1])
    return left and right


def _count_mixed_script_words(text):
    """Посчитать слова, где смешаны латиница, кириллица или греческий."""
    mixed = 0
    scripts = set()
    in_word = False

    for char in text:
        if _is_word_character(char):
            in_word = True
            script = _script_of(char)
            if script is not None:
                scripts.add(script)
            continue

        if in_word and len(scripts) > 1:
            mixed += 1
        scripts = set()
        in_word = False

    if in_word and len(scripts) > 1:
        mixed += 1

    return mixed


def scan_text(text):
    """Вернуть счетчики находок по категориям.

    Пустой словарь означает, что подозрительных символов не найдено.
    Невидимый символ учитывается, только если он разрывает слово.
    Невидимые символы в разметке и между словами не считаются находкой:
    они часто появляются в обычных карточках товаров и файлах.
    """

    counts = {}

    for index, char in enumerate(text):
        code = ord(char)
        if code in ZERO_WIDTH:
            if _splits_word(text, index):
                counts["zero_width"] = counts.get("zero_width", 0) + 1
            continue

        category = _classify(code)
        if category is None:
            continue
        counts[category] = counts.get(category, 0) + 1

    mixed = _count_mixed_script_words(text)
    if mixed:
        counts["mixed_script"] = mixed

    return counts


def should_review(counts):
    """Вернуть True, если находки требуют ручного разбора."""
    return any(name in REVIEW_CATEGORIES for name in counts)


def findings_payload(counts):
    """Собрать поля результата шлюза без исходного текста."""
    return {
        "total": sum(counts.values()),
        "categories": dict(sorted(counts.items())),
    }
