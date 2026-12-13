"""Проверка оформления итогового DOCX по ГОСТ 7.32-2017.

Запуск:
    python report/validate_nir_gost.py "report/НИР_промпт_инъекции_черновик.docx"
"""

import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

STRUCTURAL = {
    'СОДЕРЖАНИЕ',
    'ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ',
    'ВВЕДЕНИЕ',
    'ЗАКЛЮЧЕНИЕ',
    'СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ',
}
CAPTIONS = {
    'Таблица 1 - Решения Horizon на тестовой части',
    (
        'Таблица 2 - Число обнаруженных атак и ложных блокировок (ЛБ): '
        'исторический тест (слева), короткая панель (справа)'
    ),
    'Таблица 3 - Исходы правила согласия на историческом тесте',
    'Таблица 4 - Исходы правила на внешней партии BIPIA',
}


def collect_text(doc):
    """Собирает весь текст документа, включая таблицы и колонтитулы."""
    parts = [par.text for par in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    for section in doc.sections:
        parts.append(section.header.paragraphs[0].text)
        parts.append(section.footer.paragraphs[0].text)
    return '\n'.join(parts)


def approx(value, expected, tolerance=0.05):
    return value is not None and abs(value.cm - expected) < tolerance


def main(path):
    doc = Document(path)
    errors = []

    section = doc.sections[0]
    if not (approx(section.page_width, 21.0, 0.02)
            and approx(section.page_height, 29.7, 0.02)):
        errors.append('формат страницы не A4')
    margins = {
        'top': (section.top_margin, 2.0),
        'bottom': (section.bottom_margin, 2.0),
        'left': (section.left_margin, 3.0),
        'right': (section.right_margin, 1.5),
    }
    for name, (value, expected) in margins.items():
        if not approx(value, expected):
            errors.append(f'поле {name}: {value.cm:.2f} см вместо {expected}')

    normal = doc.styles['Normal']
    if normal.font.name != 'Times New Roman' or normal.font.size != Pt(14):
        errors.append('основной шрифт не Times New Roman 14')
    if normal.paragraph_format.line_spacing != 1.5:
        errors.append('основной интервал не 1,5')
    if not approx(normal.paragraph_format.first_line_indent, 1.25):
        errors.append('абзацный отступ не 1,25 см')
    if normal.paragraph_format.alignment != WD_ALIGN_PARAGRAPH.JUSTIFY:
        errors.append('основной текст не по ширине')

    headings = [par for par in doc.paragraphs if par.style.name == 'Heading 1']
    structural = [par for par in headings if par.text in STRUCTURAL]
    if {par.text for par in structural} != STRUCTURAL:
        errors.append('не все структурные элементы найдены')
    for par in structural:
        if par.alignment != WD_ALIGN_PARAGRAPH.CENTER:
            errors.append(f'заголовок не по центру: {par.text!r}')
        if par.text != par.text.upper():
            errors.append(f'заголовок не прописными: {par.text!r}')
        if not par.style.font.bold:
            errors.append(f'заголовок не полужирный: {par.text!r}')
        if par.text.endswith('.'):
            errors.append(f'точка в заголовке: {par.text!r}')

    numbered = [par for par in headings if re.match(r'^[1-7] ', par.text)]
    if len(numbered) != 7:
        errors.append(f'найдено разделов: {len(numbered)} вместо 7')
    for par in numbered:
        if par.alignment not in (WD_ALIGN_PARAGRAPH.LEFT, None):
            errors.append(f'раздел не выровнен влево: {par.text!r}')
        if not approx(par.paragraph_format.first_line_indent, 1.25):
            errors.append(f'раздел без абзацного отступа: {par.text!r}')
        if par.text.endswith('.'):
            errors.append(f'точка в заголовке раздела: {par.text!r}')

    captions = [par for par in doc.paragraphs
                if par.text.startswith('Таблица ')]
    if {par.text for par in captions} != CAPTIONS:
        errors.append('состав или текст подписей таблиц не совпадает')
    for par in captions:
        if not approx(par.paragraph_format.first_line_indent, 0.0):
            errors.append(f'подпись с отступом: {par.text!r}')
        if not approx(par.paragraph_format.left_indent, 0.0):
            errors.append(f'подпись с левым отступом: {par.text!r}')
        if par.paragraph_format.line_spacing != 1.0:
            errors.append(f'подпись не с одинарным интервалом: {par.text!r}')
        sizes = [run.font.size.pt for run in par.runs if run.font.size]
        if sizes != [14.0]:
            errors.append(f'кегль подписи: {sizes} в {par.text!r}')

    content_tables = doc.tables[1:]
    if len(content_tables) != 4:
        errors.append(f'таблиц в тексте: {len(content_tables)} вместо 4')
    for table_index, table in enumerate(content_tables):
        header_rows = 2 if table_index == 1 else 1
        for row_index, row in enumerate(table.rows):
            for col_index, cell in enumerate(row.cells):
                for par in cell.paragraphs:
                    if par.paragraph_format.line_spacing != 1.0:
                        errors.append('в ячейке не одинарный интервал')
                    if not approx(par.paragraph_format.first_line_indent, 0.0):
                        errors.append('в ячейке не нулевой абзацный отступ')
                    for run in par.runs:
                        if run.font.size and run.font.size.pt < 12:
                            errors.append('в таблице кегль меньше 12')
                    if row_index < header_rows and par.alignment != WD_ALIGN_PARAGRAPH.CENTER:
                        errors.append('заголовок графы не по центру')
                    elif (
                        row_index >= header_rows
                        and col_index == 0
                        and par.alignment != WD_ALIGN_PARAGRAPH.LEFT
                    ):
                        errors.append('заголовок строки не слева')

    table_two = content_tables[1]
    if len(table_two.rows) != 6:
        errors.append('в таблице 2 не шесть строк')
    if len(table_two.columns) != 5:
        errors.append('в таблице 2 не пять граф')

    sources = doc.paragraphs[
        next(i for i, par in enumerate(doc.paragraphs)
             if par.text == 'СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ') + 1:][:10]
    for number, par in enumerate(sources, start=1):
        if not par.text.startswith(f'{number}.\t'):
            errors.append(f'источник {number} без нумерации с точкой')
        if '[Электронный ресурс]' not in par.text:
            errors.append(f'источник {number} без вида ресурса')
        if 'URL: https://' not in par.text:
            errors.append(f'источник {number} без URL')
        if '(дата обращения: 11.12.2026)' not in par.text:
            errors.append(f'источник {number} без даты обращения')
        if not approx(par.paragraph_format.left_indent, 1.25):
            errors.append(f'источник {number} без левого отступа')
        if not approx(par.paragraph_format.first_line_indent, -1.25):
            errors.append(f'источник {number} без висячего отступа')

    text = collect_text(doc)
    if 'ё' in text or 'Ё' in text:
        errors.append('найдена буква ё')
    if '\u2014' in text:
        errors.append('найдено длинное тире')

    if errors:
        print('ОШИБКИ:')
        for error in errors:
            print(' -', error)
        return 1
    print('OK: оформление соответствует проверяемым требованиям')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
