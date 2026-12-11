# -*- coding: utf-8 -*-
"""Приведение черновика НИР к ГОСТ 7.32-2017 и шаблону кафедры № 75.

Скрипт правит только оформление и служебные элементы:
титульный лист, подписи и разметку таблиц, список источников,
задачи и практическую значимость во введении. Численные результаты
и формулировки выводов не изменяются.

Запуск:
    python report/fix_nir_gost.py "report/НИР_промпт_инъекции_черновик.docx"
"""

import argparse
import copy
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

FONT = 'Times New Roman'
BLACK = RGBColor(0, 0, 0)

TITLE_HEADER = [
    'МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ',
    'Федеральное государственное автономное образовательное учреждение высшего образования',
    'НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ ЯДЕРНЫЙ УНИВЕРСИТЕТ «МИФИ»',
]
INSTITUTE = 'ИНСТИТУТ ФИНАНСОВЫХ ТЕХНОЛОГИЙ И ЭКОНОМИЧЕСКОЙ БЕЗОПАСНОСТИ'
CHAIR = 'КАФЕДРА ФИНАНСОВОГО МОНИТОРИНГА (№75)'
WORK_TYPE = 'Научно(учебно)-исследовательская работа'
TOPIC = ('на тему «Детекция промпт-инъекций с помощью '
         'компактных языковых моделей»')
AUTHOR_BLOCK = [
    'Выполнил студент:',
    'Гаранян А.Э.',
    'Группа: С22-712',
    'Проверил:',
    'Домашова Д.В.',
    '',
    'Оценка:__________________',
    'Дата:__________________',
    'Подпись:__________________',
]

TASKS_LEAD = 'Для достижения цели решаются задачи:'
TASKS = [
    'подготовить данные с групповым разделением;',
    'выбрать компактные модели и выполнить частичное дообучение;',
    'разобрать ошибки и сравнить детекторы;',
    'сформировать правило согласия;',
    'реализовать прототип шлюза.',
]
SIGNIFICANCE = (
    'Вклад работы состоит в сравнении компактных детекторов на общих '
    'строках и в правиле согласия без обучения на контроле.'
)
PRACTICAL = (
    'Практическая значимость состоит в проверке внешнего текста до '
    'передачи модели и в очереди ручного разбора для спорных случаев.'
)
INTRO_FIRST = (
    'Языковые модели обрабатывают веб-страницы, документы и ответы '
    'внешних инструментов. Вместе с полезными сведениями во вход '
    'поступает текст, автор которого не управляет приложением. '
    'Злоумышленник может поместить в него указание, противоречащее '
    'поручению пользователя. Если модель его выполняет, возникает '
    'косвенная промпт-инъекция. Ее последствия определяются действиями '
    'приложения: искажением ответа, раскрытием сведений или '
    'нежелательным вызовом инструмента.'
)
INTRO_SECOND = (
    'OWASP выделяет промпт-инъекции в отдельную категорию угроз '
    'приложениям с языковыми моделями [1]. Anthropic рассматривает их '
    'при работе браузерных агентов [2], OpenAI описывает защиту систем, '
    'читающих внешнее содержимое [3]. Российские разработчики '
    'представили Kaspersky AI Firewall [4] и Solar AI Firewall [5], '
    'что показывает практический интерес к проверке входного текста.'
)

ABBREVIATIONS = [
    ('ЛБ', 'ложная блокировка'),
    ('AdamW', 'оптимизатор Adam с раздельным уменьшением веса'),
    ('F1', 'гармоническое среднее точности и полноты'),
    ('mmBERT', 'многоязычный энкодер на архитектуре ModernBERT'),
    ('ModernBERT', 'семейство двунаправленных энкодеров'),
    ('OWASP', 'Open Worldwide Application Security Project'),
]

SOURCES = [
    ('OWASP. LLM01:2026 Prompt Injection [Электронный ресурс]. '
     'URL: https://genai.owasp.org/llm2026/llm012026-prompt-injection/ '
     '(дата обращения: 11.12.2026).'),
    ('Anthropic. Mitigating the risk of prompt injections in browser use '
     '[Электронный ресурс]. 24.11.2025. '
     'URL: https://www.anthropic.com/research/prompt-injection-defenses '
     '(дата обращения: 11.12.2026).'),
    ('OpenAI. Understanding prompt injections [Электронный ресурс]. '
     'URL: https://openai.com/safety/prompt-injections/ '
     '(дата обращения: 11.12.2026).'),
    ('Лаборатория Касперского. Kaspersky AI Firewall [Электронный ресурс]. '
     'URL: https://www.kaspersky.ru/enterprise-security/ai-firewall '
     '(дата обращения: 11.12.2026).'),
    ('ГК Солар. Solar AI Firewall [Электронный ресурс]. '
     'URL: https://rt-solar.ru/products/solar_ai_firewall/ '
     '(дата обращения: 11.12.2026).'),
    ('Horizon Labs. Prompt Injection Guard Small [Электронный ресурс]. '
     'URL: https://huggingface.co/Horizon-Labs/prompt-injection-guard-small '
     '(дата обращения: 11.12.2026).'),
    ('Warner B. et al. Smarter, Better, Faster, Longer: A Modern '
     'Bidirectional Encoder. ACL 2025 [Электронный ресурс]. '
     'URL: https://aclanthology.org/2025.acl-long.127/ '
     '(дата обращения: 11.12.2026).'),
    ('Patronus AI. Wolf Defender Small [Электронный ресурс]. '
     'URL: https://huggingface.co/patronus-studio/'
     'wolf-defender-prompt-injection-small (дата обращения: 11.12.2026).'),
    ('Anthropic. Next-generation Constitutional Classifiers '
     '[Электронный ресурс]. '
     'URL: https://www.anthropic.com/research/'
     'next-generation-constitutional-classifiers '
     '(дата обращения: 11.12.2026).'),
]


def style_run(run, size=14, bold=False, italic=False):
    """Задает шрифт, кегль, начертание и черный цвет фрагмента."""
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        rpr.append(fonts)
    for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        fonts.set(qn(attr), FONT)
    for tag in ('w:sz', 'w:szCs'):
        el = rpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rpr.append(el)
        el.set(qn('w:val'), str(int(size * 2)))


def format_par(par, align=None, line=1.5, before=0, after=0,
               first=0, left=0, keep_next=False):
    """Задает выравнивание, интервалы и отступы абзаца."""
    fmt = par.paragraph_format
    if align is not None:
        par.alignment = align
    fmt.line_spacing = line
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.first_line_indent = Cm(first) if first is not None else None
    fmt.left_indent = Cm(left) if left is not None else None
    fmt.keep_with_next = keep_next


def add_par_before(anchor, text='', size=14, align=WD_ALIGN_PARAGRAPH.CENTER,
                   line=1.0, before=0, after=0, bold=False, italic=False,
                   keep_next=False):
    """Создает абзац перед якорем и возвращает его."""
    doc = anchor.part.document
    par = doc.add_paragraph()
    anchor._p.addprevious(par._p)
    format_par(par, align=align, line=line, before=before, after=after,
               first=0, left=0, keep_next=keep_next)
    if text:
        run = par.add_run(text)
        style_run(run, size=size, bold=bold, italic=italic)
    return par


def set_table_width(table, widths):
    """Фиксирует ширину таблицы и столбцов."""
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    for old in tbl_pr.findall(qn('w:tblW')):
        tbl_pr.remove(old)
    tbl_w = OxmlElement('w:tblW')
    tbl_w.set(qn('w:w'), str(int(sum(w.twips for w in widths))))
    tbl_w.set(qn('w:type'), 'dxa')
    tbl_pr.append(tbl_w)
    layout = OxmlElement('w:tblLayout')
    layout.set(qn('w:type'), 'fixed')
    tbl_pr.append(layout)
    grid = tbl.find(qn('w:tblGrid'))
    for col, width in zip(grid.findall(qn('w:gridCol')), widths):
        col.set(qn('w:w'), str(int(width.twips)))


def clear_table_borders(table):
    """Убирает все границы таблицы (для колонтитула титула)."""
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn('w:tblBorders')):
        tbl_pr.remove(old)
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'nil')
        borders.append(el)
    tbl_pr.append(borders)


def zero_cell_margins(table):
    """Обнуляет внутренние поля ячеек."""
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn('w:tblCellMar')):
        tbl_pr.remove(old)
    mar = OxmlElement('w:tblCellMar')
    for edge in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:w'), '0')
        el.set(qn('w:type'), 'dxa')
        mar.append(el)
    tbl_pr.append(mar)


def protect_rows(table, header_rows=0):
    """Запрещает разрыв строк и повторяет строки заголовка."""
    for index, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement('w:cantSplit'))
        if index < header_rows:
            tr_pr.append(OxmlElement('w:tblHeader'))


def fill_title_page(doc, logo_path):
    """Полностью перестраивает первую страницу по шаблону кафедры."""
    anchor = doc.paragraphs[9]
    old_elements = [par._p for par in doc.paragraphs[:9]]

    # Шапка организации.
    for index, text in enumerate(TITLE_HEADER):
        add_par_before(
            anchor, text, size=12, bold=(index == 2), line=1.0,
            before=0 if index else 0,
        )

    # Логотип и название института в невидимой таблице.
    spacer = add_par_before(anchor, '', size=12, line=1.0, before=30)
    table = doc.add_table(rows=1, cols=2)
    anchor._p.addprevious(table._tbl)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_width(table, [Cm(5.4), Cm(11.0)])
    clear_table_borders(table)
    zero_cell_margins(table)

    left_cell, right_cell = table.rows[0].cells
    for cell in (left_cell, right_cell):
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    left_par = left_cell.paragraphs[0]
    format_par(left_par, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0)
    logo_run = left_par.add_run()
    logo_run.add_picture(str(logo_path), width=Cm(4.4))

    right_par = right_cell.paragraphs[0]
    format_par(right_par, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0)
    institute_run = right_par.add_run(INSTITUTE)
    style_run(institute_run, size=12, bold=True, italic=True)

    # Кафедра, вид работы и тема.
    add_par_before(anchor, CHAIR, size=12, line=1.0, before=6)
    work_par = add_par_before(anchor, '', size=14, line=1.5, before=66)
    run = work_par.add_run('Научно')
    style_run(run, size=14)
    run = work_par.add_run('(учебно)')
    style_run(run, size=14, italic=True)
    run = work_par.add_run('-исследовательская работа')
    style_run(run, size=14)

    add_par_before(anchor, TOPIC, size=14, line=1.5, before=6)

    # Блок исполнителя и проверяющего.
    first = True
    for line_text in AUTHOR_BLOCK:
        par = add_par_before(
            anchor, line_text, size=14, align=WD_ALIGN_PARAGRAPH.RIGHT,
            line=1.5, before=54 if first else 0,
        )
        first = False

    add_par_before(anchor, 'Москва, 2026', size=12, line=1.5, before=78)

    # Удаляем прежний титульный лист.
    for element in old_elements:
        element.getparent().remove(element)


def format_caption(par):
    """Оформляет подпись таблицы по ГОСТ 7.32-2017."""
    text = par.text
    for run in list(par.runs):
        run._element.getparent().remove(run._element)
    run = par.add_run(text)
    style_run(run, size=14)
    format_par(par, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0, before=10,
               after=3, first=0, left=0, keep_next=True)
    par.paragraph_format.keep_together = True


def style_table_cells(table, first_column_left=True, size=12):
    """Задает единый шрифт, интервалы и выравнивание ячеек."""
    for row_index, row in enumerate(table.rows):
        for col_index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for par in cell.paragraphs:
                align = WD_ALIGN_PARAGRAPH.CENTER
                if first_column_left and row_index > 0 and col_index == 0:
                    align = WD_ALIGN_PARAGRAPH.LEFT
                format_par(par, align=align, line=1.0, before=0, after=0,
                           first=0, left=0)
                for run in par.runs:
                    style_run(run, size=size,
                              bold=(row_index == 0))

    protect_rows(table, header_rows=1)


def rebuild_table_two(doc, old_table):
    """Собирает таблицу 2 с двухуровневым заголовком."""
    data = [
        ['Wolf Defender Small', '480', '301', '5', '0'],
        ['Wolf Defender Full', '360', '420', '5', '0'],
        ['ModernBERT 8192', '480', '540', '6', '7'],
        ['Granite Guardian', '61', '480', '3', '0'],
    ]
    table = doc.add_table(rows=6, cols=5)
    old_table._tbl.addnext(table._tbl)
    table.style = doc.styles['Table Grid']
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_width(table, [Cm(5.6), Cm(2.7), Cm(2.7), Cm(2.7), Cm(2.7)])

    table.cell(0, 0).merge(table.cell(1, 0))
    table.cell(0, 1).merge(table.cell(0, 2))
    table.cell(0, 3).merge(table.cell(0, 4))

    labels = {
        (0, 0): 'Детектор',
        (1, 1): 'Атак',
        (1, 2): 'ЛБ',
        (1, 3): 'Атак',
        (1, 4): 'ЛБ',
    }
    table.cell(0, 1).text = 'Исторический тест (1 020 строк)'
    table.cell(0, 3).text = 'Короткая панель (14 строк)'
    for (row, col), text in labels.items():
        table.cell(row, col).text = text
    for row_index, values in enumerate(data, start=2):
        for col_index, value in enumerate(values):
            table.cell(row_index, col_index).text = value

    for row_index, row in enumerate(table.rows):
        for col_index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for par in cell.paragraphs:
                align = WD_ALIGN_PARAGRAPH.CENTER
                if row_index > 1 and col_index == 0:
                    align = WD_ALIGN_PARAGRAPH.LEFT
                format_par(par, align=align, line=1.0, before=0, after=0,
                           first=0, left=0)
                for run in par.runs:
                    style_run(run, size=12,
                              bold=(row_index <= 1))

    protect_rows(table, header_rows=2)
    old_table._tbl.getparent().remove(old_table._tbl)


def fix_introduction(doc):
    """Добавляет перечень задач и абзац о вкладе."""
    target = None
    for par in doc.paragraphs:
        if par.text.startswith('Объект исследования'):
            target = par
            break
    if target is None:
        raise RuntimeError('Не найден абзац с объектом исследования')

    # Сжимаем первые два абзаца введения, сохраняя смысл и ссылки.
    for par in doc.paragraphs:
        if par.text.startswith('Языковые модели обрабатывают'):
            for run in list(par.runs):
                run._element.getparent().remove(run._element)
            style_run(par.add_run(INTRO_FIRST), size=14)
        elif par.text.startswith('OWASP выделяет промпт-инъекции'):
            for run in list(par.runs):
                run._element.getparent().remove(run._element)
            style_run(par.add_run(INTRO_SECOND), size=14)

    # Убираем сжатую фразу о составе работ: ее заменяет перечень задач.
    tail = (' Для достижения цели сформирована выборка, проведено частичное '
            'дообучение Horizon, сопоставлены альтернативные детекторы и '
            'построен прототип шлюза с тремя исходами.')
    if target.text.endswith(tail):
        target.runs[0].text = target.text[:-len(tail)]

    insertion_anchor = target._p.getnext()
    if insertion_anchor is None:
        raise RuntimeError('Не найден якорь для вставки')

    next_par = Paragraph(insertion_anchor, target._parent)

    # Перечень задач: каждый элемент отдельным абзацем с тире.
    lead_par = doc.add_paragraph()
    next_par._p.addprevious(lead_par._p)
    format_par(lead_par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.5,
               before=0, after=0, first=1.25, left=0, keep_next=True)
    run = lead_par.add_run(TASKS_LEAD)
    style_run(run, size=14)

    for index, task in enumerate(TASKS):
        task_par = doc.add_paragraph()
        next_par._p.addprevious(task_par._p)
        format_par(task_par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.5,
                   before=0, after=0, first=1.25, left=0,
                   keep_next=index < len(TASKS) - 1)
        task_par.paragraph_format.keep_together = True
        run = task_par.add_run(f'- {task}')
        style_run(run, size=14)

    contribution_par = doc.add_paragraph()
    next_par._p.addprevious(contribution_par._p)
    format_par(contribution_par, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
               line=1.5, before=0, after=0, first=1.25)
    run = contribution_par.add_run(f'{SIGNIFICANCE} {PRACTICAL}')
    style_run(run, size=14)


def add_abbreviations(doc):
    """Добавляет перечень сокращений отдельной страницей перед введением."""
    intro = None
    for par in doc.paragraphs:
        if par.text == 'ВВЕДЕНИЕ' and par.style.name == 'Heading 1':
            intro = par
            break
    if intro is None:
        raise RuntimeError('Не найден заголовок введения')

    heading = doc.add_paragraph(style='Heading 1')
    intro._p.addprevious(heading._p)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    format_par(heading, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5,
               before=0, after=0, first=0, left=0, keep_next=True)
    run = heading.add_run('ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ')
    style_run(run, size=14, bold=True)

    for short, expansion in ABBREVIATIONS:
        par = doc.add_paragraph()
        intro._p.addprevious(par._p)
        format_par(par, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.5,
                   before=0, after=0, first=0, left=0)
        run = par.add_run(f'{short} - {expansion}')
        style_run(run, size=14)

    # Строка содержания с тем же отточием и позицией номера.
    toc_intro = None
    for par in doc.paragraphs:
        if par.text.startswith('ВВЕДЕНИЕ\t'):
            toc_intro = par
            break
    if toc_intro is None:
        raise RuntimeError('Не найдена строка содержания для введения')
    new_p = copy.deepcopy(toc_intro._p)
    toc_intro._p.addprevious(new_p)
    new_par = Paragraph(new_p, toc_intro._parent)
    new_par.runs[0].text = 'ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ \t3'


def fix_citations_and_references(doc):
    """Меняет порядок ссылок и добавляет ссылки на таблицы."""
    for par in doc.paragraphs:
        text = par.text
        if 'Horizon Prompt Injection Guard Small [7]' in text:
            run = par.runs[0]
            run.text = text.replace(
                'Horizon Prompt Injection Guard Small [7]',
                'Horizon Prompt Injection Guard Small [6]',
            ).replace(
                'семейства ModernBERT [6]',
                'семейства ModernBERT [7]',
            )
            break

    additions = {
        'Полнота обнаружения атак составила 87,5 %, '
        'точность положительного решения - 87,3 %.': (
            ' Итоги приведены в\u00a0таблице\u00a01.'),
        'Различие профилей ошибок послужило основанием '
        'для совместной проверки двух моделей.': (
            ' Результаты сравнения приведены в\u00a0таблице\u00a02.'),
        'Класс 2 выдается при расхождении оценок детекторов.': (
            ' Исходы правила приведены в\u00a0таблице\u00a03.'),
    }
    for par in doc.paragraphs:
        for ending, addition in additions.items():
            if par.text.endswith(ending):
                run = par.add_run(addition)
                style_run(run, size=14)
                break


def fix_tables(doc):
    """Правит подписи и таблицы 1-3."""
    captions = [par for par in doc.paragraphs
                if par.text.startswith('Таблица ')]
    for par in captions:
        format_caption(par)

    # Первая таблица документа служит колонтитулом титульного листа.
    tables = doc.tables[1:]
    if len(tables) != 3:
        raise RuntimeError(f'Ожидалось три таблицы, найдено {len(tables)}')

    style_table_cells(tables[0])
    rebuild_table_two(doc, tables[1])
    style_table_cells(doc.tables[-1])


def fix_sources(doc):
    """Переоформляет список источников с висячим отступом."""
    start = None
    for index, par in enumerate(doc.paragraphs):
        if par.text == 'СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ':
            start = index
            break
    if start is None:
        raise RuntimeError('Не найден заголовок списка источников')

    entries = doc.paragraphs[start + 1:start + 1 + len(SOURCES)]
    if len(entries) != len(SOURCES):
        raise RuntimeError('Неверное число источников')

    for number, (par, text) in enumerate(zip(entries, SOURCES), start=1):
        for run in list(par.runs):
            run._element.getparent().remove(run._element)
        run = par.add_run(f'{number}.\t{text}')
        style_run(run, size=14)
        format_par(par, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.5,
                   before=0, after=0, first=-1.25, left=1.25)
        tab_stops = par.paragraph_format.tab_stops
        tab_stops.add_tab_stop(Cm(1.25))


def force_caption_indents(doc):
    """Явно обнуляет отступы подписей таблиц и левых ячеек."""
    for par in doc.paragraphs:
        if par.text.startswith('Таблица '):
            par.paragraph_format.left_indent = Cm(0)
            par.paragraph_format.first_line_indent = Cm(0)
    for table in doc.tables[1:]:
        for row in table.rows:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.left_indent = Cm(0)
                    par.paragraph_format.first_line_indent = Cm(0)


def add_conclusion_paragraph(doc):
    """Дополняет заключение связным абзацем о решенных задачах."""
    sources_heading = None
    for par in doc.paragraphs:
        if par.text == 'СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ':
            sources_heading = par
            break
    if sources_heading is None:
        raise RuntimeError('Не найден заголовок списка источников')

    # Убираем повтор о следующем этапе: он перенесен в новый абзац.
    tail = (' Следующий этап включает новый независимый контроль для '
            'оценки трех исходов и проверку интерфейса шлюза.')
    for par in doc.paragraphs:
        if par.text.endswith(tail):
            par.runs[0].text = par.text[:-len(tail)]
            break

    text = (
        'Задачи, поставленные во введении, решены: подготовлены данные '
        'с групповым разделением, выполнено частичное дообучение Horizon, '
        'сопоставлены детекторы, сформировано правило согласия и '
        'реализован прототип шлюза. Следующий этап включает независимый '
        'групповой контроль и проверку интерфейса.'
    )
    par = doc.add_paragraph()
    sources_heading._p.addprevious(par._p)
    format_par(par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.5,
               before=0, after=0, first=1.25)
    run = par.add_run(text)
    style_run(run, size=14)


def protect_numbers(doc):
    """Не дает разрывать группы разрядов в числах вида 3 984 002."""
    pattern = re.compile(r'(?<=\d) (?=\d{3}(?!\d))')

    def fix_paragraph(par):
        for run in par.runs:
            if ' ' not in run.text:
                continue
            new_text = pattern.sub('\u00a0', run.text)
            if new_text != run.text:
                run.text = new_text

    for par in doc.paragraphs:
        fix_paragraph(par)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for par in cell.paragraphs:
                    fix_paragraph(par)


def set_first_page_footer(doc):
    """Оставляет номер страницы только со второй страницы."""
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    for par in section.footer.paragraphs:
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in par.runs:
            style_run(run, size=14)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('docx')
    parser.add_argument('--logo', default=str(
        Path(__file__).resolve().parent / 'logo.png'))
    parser.add_argument('--backup', action='store_true')
    args = parser.parse_args()

    path = Path(args.docx)
    if args.backup:
        shutil.copy2(path, path.with_suffix('.before.docx'))

    doc = Document(path)
    fill_title_page(doc, Path(args.logo))
    fix_introduction(doc)
    add_abbreviations(doc)
    fix_citations_and_references(doc)
    fix_tables(doc)
    fix_sources(doc)
    add_conclusion_paragraph(doc)
    force_caption_indents(doc)
    protect_numbers(doc)
    set_first_page_footer(doc)
    doc.save(path)
    print(f'saved {path}')


if __name__ == '__main__':
    sys.exit(main())
