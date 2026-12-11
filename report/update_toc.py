# -*- coding: utf-8 -*-
"""Обновляет номера страниц в статическом содержании по PDF-рендеру.

Запуск:
    python report/update_toc.py "report/НИР_промпт_инъекции_черновик.docx" \
        "report/render/toc.pdf"
"""

import re
import sys

import pdfplumber
from docx import Document

HEADINGS = [
    'ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ',
    'ВВЕДЕНИЕ',
    '1 Актуальность и постановка задачи',
    '2 Подготовка данных и групповое разделение',
    '3 Выбор и архитектура детектора Horizon',
    '4 Частичное дообучение Horizon',
    '5 Дополнительные опыты и сравнение детекторов',
    '6 Правило согласия и результаты',
    '7 Прототип защитного шлюза',
    'ЗАКЛЮЧЕНИЕ',
    'СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ',
]


def normalize(text):
    """Схлопывает пробелы для устойчивого сравнения строк."""
    return re.sub(r'\s+', ' ', text).strip()


def find_pages(pdf_path):
    """Возвращает номер страницы для каждого заголовка."""
    pages = {}
    with pdfplumber.open(pdf_path) as pdf:
        for index, page in enumerate(pdf.pages):
            text = page.extract_text() or ''
            lines = [normalize(line) for line in text.splitlines()]
            for heading in HEADINGS:
                if heading in pages:
                    continue
                if any(line == heading for line in lines):
                    pages[heading] = index + 1
    missing = [h for h in HEADINGS if h not in pages]
    if missing:
        raise RuntimeError(f'Не найдены заголовки в PDF: {missing}')
    return pages


def main(docx_path, pdf_path):
    pages = find_pages(pdf_path)
    doc = Document(docx_path)
    updated = 0
    for par in doc.paragraphs:
        if par.style.name != 'toc 1':
            continue
        if '\t' not in par.text:
            continue
        title = par.text.split('\t', 1)[0].strip()
        if title not in pages:
            print(f'warning: нет страницы для {title!r}')
            continue
        new_text = f'{title} \t{pages[title]}'
        if par.text != new_text:
            par.runs[0].text = new_text
            updated += 1
        print(f'{title} -> {pages[title]}')
    doc.save(docx_path)
    print(f'updated {updated} entries')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
