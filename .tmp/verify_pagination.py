"""Сверка содержания DOCX с фактическими страницами PDF."""

import re
import subprocess
import sys
from pathlib import Path

import pdfplumber
from docx import Document

WORDCRAFT = Path(r"C:\Users\arutg\.local\bin\wordcraft-cli.exe")


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def main(docx_path):
    docx_path = Path(docx_path)
    pdf_path = docx_path.with_suffix(".check.pdf")
    subprocess.run(
        [str(WORDCRAFT), "convert", str(docx_path), str(pdf_path), "--update-fields"],
        check=False,
    )

    doc = Document(docx_path)
    toc = []
    in_toc = False
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text == "СОДЕРЖАНИЕ":
            in_toc = True
            continue
        if in_toc:
            if text.startswith("ВВЕДЕНИЕ") or re.match(r"^\d+ ", text) or text in (
                "ЗАКЛЮЧЕНИЕ", "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ",
                "ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ",
            ):
                match = re.match(r"^(.*?)\t(\d+)$", paragraph.text.strip())
                if match:
                    toc.append((match.group(1).strip(), int(match.group(2))))
            elif toc and not text:
                break

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")

    print(f"страниц в PDF: {len(pages)}")
    print("короткие страницы:")
    for number, text in enumerate(pages, 1):
        if len(text.strip()) < 300:
            print(f"  стр. {number}: {len(text.strip())} знаков")

    print("сверка содержания:")
    problems = 0
    for title, claimed in toc:
        wanted = normalize(title)
        found = None
        # Страница 2 содержит само содержание; ищем заголовки после нее.
        for number, text in enumerate(pages[2:], 3):
            if wanted and wanted in normalize(text):
                found = number
                break
        status = "OK" if found == claimed else "ОШИБКА"
        if found != claimed:
            problems += 1
        print(f"  {status}: {title!r} в содержании {claimed}, найдено {found}")

    print("расхождений:", problems)


if __name__ == "__main__":
    main(sys.argv[1])
