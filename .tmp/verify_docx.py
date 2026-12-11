"""Проверка оформления DOCX по ключевым требованиям ГОСТ 7.32-2017."""

import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


def main(path):
    doc = Document(path)
    problems = []

    # Поля и основной стиль.
    for section in doc.sections:
        margins = (
            round(section.left_margin.cm, 1),
            round(section.right_margin.cm, 1),
            round(section.top_margin.cm, 1),
            round(section.bottom_margin.cm, 1),
        )
        if margins != (3.0, 1.5, 2.0, 2.0):
            problems.append(f"поля {margins} != (3.0, 1.5, 2.0, 2.0)")

    normal = doc.styles["Normal"]
    if normal.font.name != "Times New Roman":
        problems.append(f"Normal font {normal.font.name}")
    if not normal.font.size or round(normal.font.size.pt, 1) != 14.0:
        problems.append(f"Normal size {normal.font.size}")
    if normal.paragraph_format.line_spacing != 1.5:
        problems.append(f"Normal line spacing {normal.paragraph_format.line_spacing}")

    # Титул: текст может быть в таблице.
    title_parts = [p.text for p in doc.paragraphs[:20]]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                title_parts.append(cell.text)
    joined = " | ".join(title_parts)
    for required in ("МИНИСТЕРСТВО НАУКИ", "МИФИ", "ИНСТИТУТ ФИНАНСОВЫХ",
                     "КАФЕДРА ФИНАНСОВОГО МОНИТОРИНГА", "Гаранян", "С22-712",
                     "Домашова", "Москва, 2026"):
        if required not in joined:
            problems.append(f"титул: нет {required!r}")

    # Подписи таблиц.
    body = list(doc.element.body.iterchildren())
    for index, element in enumerate(body):
        if element.tag != qn("w:p"):
            continue
        from docx.text.paragraph import Paragraph
        p = Paragraph(element, doc)
        text = p.text.strip()
        if not text.startswith("Таблица "):
            continue
        first = p.paragraph_format.first_line_indent
        left = p.paragraph_format.left_indent
        if first is None or first.cm > 0.01:
            problems.append(f"подпись {text[:30]!r}: нет явного нулевого first_line_indent")
        if left is not None and left.cm > 0.01:
            problems.append(f"подпись {text[:30]!r}: left_indent {left.cm:.2f} см")
        if p.alignment not in (None, WD_ALIGN_PARAGRAPH.LEFT):
            problems.append(f"подпись {text[:30]!r}: выравнивание {p.alignment}")
        for run in p.runs:
            if run.font.size and round(run.font.size.pt, 1) != 14.0:
                problems.append(f"подпись {text[:30]!r}: кегль {run.font.size.pt}")
        nxt = body[index + 1] if index + 1 < len(body) else None
        if nxt is None or nxt.tag != qn("w:tbl"):
            problems.append(f"подпись {text[:30]!r}: следующая таблица не найдена")

    # Таблицы: первая таблица титула не проверяется.
    for ti, table in enumerate(doc.tables, 1):
        if ti == 1:
            continue
        for ri, row in enumerate(table.rows):
            for ci, cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    for run in p.runs:
                        if run.font.size and run.font.size.pt < 12:
                            problems.append(f"таблица {ti} r{ri}c{ci}: кегль {run.font.size.pt} < 12")
                    if ri > 0 and ci == 0 and p.alignment not in (None, WD_ALIGN_PARAGRAPH.LEFT):
                        problems.append(f"таблица {ti} r{ri}c{ci}: первый столбец не слева")
                    if ri == 0 and p.alignment not in (None, WD_ALIGN_PARAGRAPH.CENTER):
                        problems.append(f"таблица {ti} r{ri}c{ci}: заголовок не по центру")

    # Список источников.
    source_start = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip() == "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ":
            source_start = i + 1
            break
    if source_start is None:
        problems.append("нет заголовка списка источников")
    else:
        for p in doc.paragraphs[source_start:]:
            text = p.text.strip()
            if not text:
                continue
            first = text.split("\t", 1)[0].split(" ", 1)[0]
            if not first.rstrip(".").isdigit():
                problems.append(f"источник без номера: {text[:40]!r}")
            elif not first.endswith("."):
                problems.append(f"источник без точки после номера: {text[:40]!r}")

    full = "\n".join(p.text for p in doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                full += "\n" + cell.text
    for ch, name in (("\u0451", "ё"), ("\u2014", "длинное тире")):
        if ch in full:
            problems.append(f"найден символ {name}: {full.count(ch)}")

    print(f"файл: {path}")
    print(f"абзацев: {len(doc.paragraphs)}, таблиц: {len(doc.tables)}")
    print("проблем:", len(problems))
    for item in problems:
        print(" -", item)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
