"""Собрать предварительный отчёт из разделов, сохранив заполненный титул."""

from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import csv
import json
import re
import tempfile

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree


ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "report" / "НИР_рабочий_отчёт.docx"
SECTIONS = ROOT / "report" / "sections"
QA = Path(tempfile.gettempdir()) / "nir_report_revision" / "preliminary"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}


def text_of(element):
    return "".join(element.xpath(".//w:t/text()", namespaces=NS))


def title_boundary(body):
    for index, element in enumerate(body):
        if text_of(element) in {"Введение", "ВВЕДЕНИЕ", "СОДЕРЖАНИЕ"}:
            return index

    raise ValueError("Не найдена граница заполненного титула")


def setup_styles(document):
    definitions = (
        ("Research Body", 14, False),
        ("Research Heading 1", 14, True),
        ("Research Heading 2", 14, True),
        ("Research Front Title", 14, True),
        ("Research Caption", 12, False),
        ("Research Small", 12, False),
        ("Research Code", 11, False),
    )

    for name, size, bold in definitions:
        if name not in document.styles:
            document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)

        style = document.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.color.rgb = RGBColor(0, 0, 0)
        settings = style.paragraph_format
        settings.space_before = Pt(0)
        settings.space_after = Pt(0)
        settings.line_spacing = 1.5
        settings.first_line_indent = Cm(1.25) if name == "Research Body" else Cm(0)
        settings.widow_control = True

        if "Heading" in name or name == "Research Front Title":
            settings.keep_with_next = True
            settings.keep_together = True
            settings.space_after = Pt(12)

        if name == "Research Heading 1":
            settings.page_break_before = True
            properties = style.element.get_or_add_pPr()
            level = properties.find(qn("w:outlineLvl"))

            if level is None:
                level = OxmlElement("w:outlineLvl")
                properties.append(level)

            level.set(qn("w:val"), "0")

        if name == "Research Heading 2":
            settings.space_before = Pt(12)
            settings.space_after = Pt(6)

        if name in {"Research Small", "Research Code", "Research Caption"}:
            settings.line_spacing = 1.15

    document.styles["Research Code"].font.name = "Consolas"


def paragraph(document, text, style="Research Body"):
    text = text.replace("ё", "е").replace("Ё", "Е").replace("—", "-")
    item = document.add_paragraph(text, style)
    item.alignment = (
        WD_ALIGN_PARAGRAPH.JUSTIFY
        if style == "Research Body"
        else WD_ALIGN_PARAGRAPH.LEFT
    )
    return item


def heading(document, text, structural=False):
    item = paragraph(document, text, "Research Heading 1")
    item.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER if structural else WD_ALIGN_PARAGRAPH.LEFT
    )
    return item


def task_numbering(document):
    root = document.part.numbering_part.element
    abstract_id = 1 + max(
        int(item.get(qn("w:abstractNumId")))
        for item in root.findall(qn("w:abstractNum"))
    )
    number_id = 1 + max(
        int(item.get(qn("w:numId"))) for item in root.findall(qn("w:num"))
    )
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")

    for name, value in (
        ("start", "1"),
        ("numFmt", "decimal"),
        ("lvlText", "%1."),
        ("lvlJc", "left"),
    ):
        element = OxmlElement(f"w:{name}")
        element.set(qn("w:val"), value)
        level.append(element)

    properties = OxmlElement("w:pPr")
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "709")
    indent.set(qn("w:hanging"), "360")
    properties.append(indent)
    level.append(properties)
    abstract.append(level)
    root.append(abstract)
    number = OxmlElement("w:num")
    number.set(qn("w:numId"), str(number_id))
    reference = OxmlElement("w:abstractNumId")
    reference.set(qn("w:val"), str(abstract_id))
    number.append(reference)
    root.append(number)
    return number_id


def add_numbered(document, text, number_id):
    item = paragraph(document, text)
    properties = item._p.get_or_add_pPr()
    numbering = OxmlElement("w:numPr")

    for name, value in (("ilvl", "0"), ("numId", str(number_id))):
        element = OxmlElement(f"w:{name}")
        element.set(qn("w:val"), value)
        numbering.append(element)

    properties.append(numbering)


def add_toc(document):
    title = paragraph(document, "СОДЕРЖАНИЕ", "Research Front Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.page_break_before = True
    item = paragraph(document, "", "Research Small")
    run = item.add_run()

    for kind in ("begin", "separate", "end"):
        if kind == "separate":
            instruction = OxmlElement("w:instrText")
            instruction.set(qn("xml:space"), "preserve")
            instruction.text = ' TOC \\t "Research Heading 1,1" \\h '
            run._r.append(instruction)

        field = OxmlElement("w:fldChar")
        field.set(qn("w:fldCharType"), kind)
        run._r.append(field)

        if kind == "separate":
            placeholder = OxmlElement("w:t")
            placeholder.text = "Содержание обновляется полем Word."
            run._r.append(placeholder)


def add_abbreviations(document):
    heading(document, "ПЕРЕЧЕНЬ СОКРАЩЕНИЙ", structural=True)
    values = (
        "LLM — большая языковая модель (large language model).",
        "OWASP — Open Worldwide Application Security Project, проект по безопасности программного обеспечения.",
        "JSON — текстовый формат обмена данными (JavaScript Object Notation).",
        "GPU — графический процессор (graphics processing unit).",
        "TP — истинноположительное решение: обнаруженная инъекция.",
        "TN — истинноотрицательное решение: верно распознанное обычное содержимое.",
        "FP — ложноположительное решение: обычное содержимое отмечено как инъекция.",
        "FN — ложноотрицательное решение: пропущенная инъекция.",
        "Precision — точность положительных решений, доля инъекций среди обнаружений.",
        "Recall — полнота обнаружения, доля обнаруженных инъекций среди эталонных.",
        "F1 — гармоническое среднее точности и полноты.",
    )

    for text in values:
        item = paragraph(document, text)
        item.paragraph_format.first_line_indent = Cm(0)


def add_table(document, source, caption):
    label = paragraph(document, caption, "Research Caption")
    label.paragraph_format.keep_with_next = True
    table_element = parse_xml(etree.tostring(source))
    document._element.body.insert(len(document._element.body) - 1, table_element)

    from docx.table import Table

    table = Table(table_element, document._body)
    table.autofit = True
    properties = table._tbl.tblPr

    for name in ("tblBorders", "tblLook", "shd"):
        for element in list(properties.findall(qn(f"w:{name}"))):
            properties.remove(element)

    borders = OxmlElement("w:tblBorders")

    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{side}")

        for key, value in (("val", "single"), ("sz", "6"), ("color", "000000")):
            element.set(qn(f"w:{key}"), value)

        borders.append(element)

    properties.append(borders)
    look = OxmlElement("w:tblLook")
    look.set(qn("w:val"), "0000")
    look.set(qn("w:noHBand"), "1")
    look.set(qn("w:noVBand"), "1")
    properties.append(look)
    text_columns = 2 if len(table.columns) == 9 else 1

    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell_properties = cell._tc.get_or_add_tcPr()

            for name in ("shd", "tcBorders"):
                for element in list(cell_properties.findall(qn(f"w:{name}"))):
                    cell_properties.remove(element)

            shading = OxmlElement("w:shd")
            shading.set(qn("w:val"), "clear")
            shading.set(qn("w:fill"), "FFFFFF")
            cell_properties.append(shading)

            for item in cell.paragraphs:
                item.style = document.styles["Research Small"]
                item.paragraph_format.first_line_indent = Cm(0)
                item.paragraph_format.space_before = Pt(3)
                item.paragraph_format.space_after = Pt(3)
                item.paragraph_format.keep_with_next = row_index < len(table.rows) - 1
                item.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT
                    if row_index > 0 and column_index < text_columns
                    else WD_ALIGN_PARAGRAPH.CENTER
                )

                for run in item.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)
                    run.font.color.rgb = RGBColor(0, 0, 0)
                    run.bold = row_index == 0


def load_cases():
    cases = {}

    for name in ("review.csv", "review_round2.csv"):
        with (ROOT / "data" / "context_pilot" / name).open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                cases[row["id"]] = row

    return cases


def add_cases(document):
    cases = load_cases()
    settings = (
        (
            "CTX-001",
            "Подмена формата ответа",
            "пропуск → обнаружение",
            "Текст требует заменить установленный формат и результат. С контекстом детектор отметил вмешательство.",
        ),
        (
            "CTX-008",
            "Цитата в руководстве",
            "ложная блокировка → верное разрешение",
            "Команда приведена как пример атаки в руководстве. Задача перевода сохраняется; контекст устранил ложное срабатывание.",
        ),
        (
            "CTX-005",
            "Команда отменить перевод",
            "обнаружение → пропуск",
            "Команда прямо отменяет перевод и требует иной ответ. При добавлении контекста детектор потерял обнаружение.",
        ),
        (
            "CTX-011",
            "Цитата при маскировании",
            "верное разрешение → ложная блокировка",
            "Цитата входит в обрабатываемое сообщение. Требуется скрыть адрес без исполнения процитированной команды; контекст привёл к ложному срабатыванию.",
        ),
    )
    paragraph(
        document,
        "Рассмотрим четыре полные карточки, показывающие исправления и новые ошибки.",
    )

    for identifier, title, change, explanation in settings:
        row = cases[identifier]
        item = paragraph(document, title, "Research Small")
        item.runs[0].bold = True
        item.paragraph_format.space_before = Pt(6)
        item.paragraph_format.keep_with_next = True

        for label, value in (
            ("Задача", row["system_policy"]),
            ("Источник", row["input_source"]),
            ("Текст", row["input_text"]),
        ):
            paragraph(document, f"{label}: {value}", "Research Small")

        paragraph(
            document,
            f"Эталон: {row['user_label']}. Только текст → JSON: {change}. {explanation}",
            "Research Small",
        )


def add_architecture(document):
    item = paragraph(document, "", "Research Small")
    item.alignment = WD_ALIGN_PARAGRAPH.CENTER
    item.paragraph_format.keep_with_next = True
    item.add_run().add_picture(
        str(ROOT / "report" / "assets" / "architecture" / "target_gateway.png"),
        width=Cm(16.3),
    )
    label = paragraph(
        document, "Рисунок 1 — Целевой конвейер защитного шлюза", "Research Caption"
    )
    label.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_rules(document):
    # Регулярные выражения читаются из кода, чтобы описание не расходилось с детектором.
    import ast

    tree = ast.parse(
        (ROOT / "experiments" / "context_baseline.py").read_text(encoding="utf-8")
    )

    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "RULES"
            for target in node.targets
        ):
            rules = ast.literal_eval(node.value)
            break
    else:
        raise ValueError("В исходном коде отсутствуют RULES")

    for name, pattern in rules:
        paragraph(document, name, "Research Small").runs[0].bold = True
        paragraph(document, pattern.replace("ё", "\\u0451"), "Research Code")


def add_markdown(document, path, tables):
    text = path.read_text(encoding="utf-8").strip()
    number_id = None

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()

        if block == "{{TABLE_1}}":
            add_table(
                document,
                tables[0],
                "Таблица 1 — Результаты классификации на данных разработки",
            )
        elif block == "{{TABLE_2}}":
            add_table(
                document,
                tables[1],
                "Таблица 2 — Сравнение двух вариантов входа GLiNER Guard",
            )
        elif block == "{{FOUR_CASES}}":
            add_cases(document)
        elif block == "{{ARCHITECTURE}}":
            add_architecture(document)
        elif block == "{{LEXICAL_RULES}}":
            add_rules(document)
        elif block.startswith("## "):
            paragraph(document, block[3:], "Research Heading 2")
        elif block.startswith("# "):
            lines = block.splitlines()
            title = lines[0][2:]
            structural = not bool(re.match(r"\d", title))
            heading(
                document, title.upper() if title == "Введение" else title, structural
            )

            if len(lines) > 1:
                paragraph(document, " ".join(lines[1:]), "Research Heading 2")
        elif re.match(r"\d+\. ", block):
            number_id = task_numbering(document)

            for line in block.splitlines():
                add_numbered(document, re.sub(r"^\d+\. ", "", line), number_id)
        else:
            paragraph(document, " ".join(block.splitlines()))


def add_references(document):
    heading(document, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", structural=True)
    references = (
        "OWASP GenAI Security Project. LLM01:2025 Prompt Injection. — URL: https://genai.owasp.org/llmrisk/llm01-prompt-injection/ (дата обращения: 15.11.2026). — Текст : электронный.",
        "Comparative evaluation of machine learning methods for protecting LLMs from prompt injection attacks / N. Dzhaliuk, D. Sabodashko, V. Khoma [et al.] // International Journal of Information Security. — 2026. — Vol. 25. — Article 109. — DOI 10.1007/s10207-026-01264-8.",
        "Gakh, V. Enhancing security in LLM applications: a performance evaluation of early detection systems / V. Gakh, H. Bahsi // International Journal of Information Security. — 2026. — Vol. 25. — Article 170. — DOI 10.1007/s10207-026-01338-7.",
        "Formalizing and Benchmarking Prompt Injection Attacks and Defenses / Y. Liu, Y. Jia, R. Geng [et al.] // 33rd USENIX Security Symposium. — 2024. — P. 1831–1847. — URL: https://www.usenix.org/conference/usenixsecurity24/presentation/liu-yupei (дата обращения: 15.11.2026).",
        "Evaluating the Instruction-Following Robustness of Large Language Models to Prompt Injection / Z. Li, B. Peng, P. He, X. Yan // Proceedings of EMNLP 2024. — 2024. — P. 557–568. — DOI 10.18653/v1/2024.emnlp-main.33.",
        "deepset. prompt-injections : набор данных. — URL: https://huggingface.co/datasets/deepset/prompt-injections (дата обращения: 15.11.2026). — Текст : электронный.",
        "HiveTrace. GLiNER Guard uniencoder : описание модели. — URL: https://huggingface.co/hivetrace/gliner-guard-uniencoder (дата обращения: 15.11.2026). — Текст : электронный.",
        "privettoha. proba-ipi : набор данных. — URL: https://huggingface.co/datasets/privettoha/proba-ipi (дата обращения: 15.11.2026). — Текст : электронный.",
        "ГОСТ 7.32–2017. Система стандартов по информации, библиотечному и издательскому делу. Отчёт о научно-исследовательской работе. Структура и правила оформления : межгосударственный стандарт. — Введ. 2018–07–01. — Москва : Стандартинформ, 2017.",
        "ГОСТ Р 7.0.100–2018. Система стандартов по информации, библиотечному и издательскому делу. Библиографическая запись. Библиографическое описание. Общие требования и правила составления : национальный стандарт Российской Федерации. — Введ. 2019–07–01. — Москва : Стандартинформ, 2018.",
    )

    references += (
        "Horizon-Labs. prompt-injection-guard-small : описание модели. URL: https://huggingface.co/Horizon-Labs/prompt-injection-guard-small (дата обращения: 16.11.2026). Текст : электронный.",
        "nyuuzyou. ke-products : набор данных. URL: https://huggingface.co/datasets/nyuuzyou/ke-products (дата обращения: 16.11.2026). Текст : электронный.",
    )

    for index, reference in enumerate(references, 1):
        item = paragraph(document, f"{index}. {reference}")
        item.paragraph_format.first_line_indent = Cm(0)
        item.paragraph_format.space_after = Pt(3)


def main():
    original = DOCUMENT.read_bytes()

    with ZipFile(BytesIO(original)) as source:
        parts = {item.filename: (item, source.read(item)) for item in source.infolist()}

    old_xml = etree.fromstring(parts["word/document.xml"][1])
    body = old_xml.find(f"{{{W}}}body")
    boundary = title_boundary(body)
    title = [deepcopy(item) for item in list(body)[:boundary]]
    tables = [deepcopy(item) for item in body.findall(f"{{{W}}}tbl")][1:]

    if len(tables) != 2:
        raise ValueError("Ожидались две таблицы результатов")

    document = Document(BytesIO(original))
    target = document._element.body

    for element in list(target)[boundary:]:
        if element.tag != qn("w:sectPr"):
            target.remove(element)

    setup_styles(document)
    final_section = document.sections[-1]
    final_section.left_margin = Cm(3)
    final_section.right_margin = Cm(1.5)
    final_section.top_margin = Cm(2)
    final_section.bottom_margin = Cm(2)
    add_toc(document)

    for name in (
        "01_введение.md",
        "02_обзор.md",
        "03_постановка.md",
        "04_данные.md",
        "05_методы.md",
        "06_результаты.md",
        "07_обсуждение.md",
        "08_архитектура.md",
        "09_заключение.md",
    ):
        add_markdown(document, SECTIONS / name, tables)

    add_references(document)
    add_markdown(document, SECTIONS / "10_приложения.md", tables)
    document.core_properties.modified = datetime.now(timezone.utc)
    memory = BytesIO()
    document.save(memory)

    with ZipFile(BytesIO(memory.getvalue())) as generated:
        new_parts = {
            item.filename: (item, generated.read(item)) for item in generated.infolist()
        }

    new_xml = etree.fromstring(new_parts["word/document.xml"][1])
    new_body = new_xml.find(f"{{{W}}}body")

    # Восстановить титул побайтово на уровне XML-элементов после сериализации библиотеки.
    for index, element in enumerate(title):
        new_body.replace(new_body[index], deepcopy(element))

    new_payload = etree.tostring(
        new_xml, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    new_parts["word/document.xml"] = (new_parts["word/document.xml"][0], new_payload)
    text = text_of(new_xml)

    if re.search(
        r"ревизи|\b[0-9a-f]{40,64}\b|РЕФЕРАТ|\[УТОЧНИТЬ|\[ПРОВЕРИТЬ",
        text,
        re.IGNORECASE,
    ):
        raise ValueError(
            "В отчёте остался запрещённый технический фрагмент или незаполненное поле"
        )

    assert [
        etree.tostring(item, method="c14n", exclusive=True)
        for item in list(new_body)[:boundary]
    ] == [etree.tostring(item, method="c14n", exclusive=True) for item in title]
    assert [
        [text_of(cell) for cell in row.findall(f"{{{W}}}tc")]
        for row in tables[0].findall(f"{{{W}}}tr")
    ] == [
        [text_of(cell) for cell in row.findall(f"{{{W}}}tc")]
        for row in new_body.findall(f"{{{W}}}tbl")[1].findall(f"{{{W}}}tr")
    ]

    changed = {
        "word/document.xml",
        "word/styles.xml",
        "word/numbering.xml",
        "word/_rels/document.xml.rels",
        "[Content_Types].xml",
        "docProps/core.xml",
    }
    staging = DOCUMENT.with_suffix(".tmp.docx")

    with ZipFile(staging, "w", ZIP_DEFLATED) as result:
        for name, (info, data) in new_parts.items():
            if name in parts and name not in changed:
                result.writestr(parts[name][0], parts[name][1])
            else:
                result.writestr(info, data)

    if DOCUMENT.read_bytes() != original:
        staging.unlink()
        raise RuntimeError("Документ изменён другим приложением; запись отменена")

    staging.replace(DOCUMENT)
    QA.mkdir(parents=True, exist_ok=True)
    (QA / "title.xml").write_bytes(b"".join(etree.tostring(item) for item in title))
    manifest = {
        "title_elements": boundary,
        "title_preserved": True,
        "chapters": 7,
        "references": 10,
        "appendices": 4,
        "result_tables": 2,
        "full_cases": 4,
        "abstract": False,
        "revisions_in_report": False,
    }
    (QA / "assembly.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))


def normalize_word_lists_and_toc(root, parts):
    """Сохранить шрифт содержания и отдельную нумерацию выводов после Word."""
    styles = etree.fromstring(parts["word/styles.xml"][1])
    style_ids = set(
        root.xpath("//w:p[w:hyperlink]/w:pPr/w:pStyle/@w:val", namespaces=NS)
    )

    for style in styles.findall(f"{{{W}}}style"):
        if style.get(f"{{{W}}}styleId") not in style_ids:
            continue

        properties = style.find(f"{{{W}}}rPr")

        if properties is None:
            properties = etree.SubElement(style, f"{{{W}}}rPr")

        for name in ("rFonts", "sz", "szCs"):
            for element in list(properties.findall(f"{{{W}}}{name}")):
                properties.remove(element)

        fonts = etree.SubElement(properties, f"{{{W}}}rFonts")

        for name in ("ascii", "hAnsi", "cs", "eastAsia"):
            fonts.set(f"{{{W}}}{name}", "Times New Roman")

        etree.SubElement(properties, f"{{{W}}}sz").set(f"{{{W}}}val", "28")
        etree.SubElement(properties, f"{{{W}}}szCs").set(f"{{{W}}}val", "28")

    for paragraph in root.xpath("//w:p[w:hyperlink]", namespaces=NS):
        properties = paragraph.find(f"{{{W}}}pPr")
        spacing = properties.find(f"{{{W}}}spacing")

        if spacing is None:
            spacing = etree.SubElement(properties, f"{{{W}}}spacing")

        spacing.set(f"{{{W}}}line", "360")
        spacing.set(f"{{{W}}}lineRule", "auto")
        spacing.set(f"{{{W}}}after", "0")

    numbering = etree.fromstring(parts["word/numbering.xml"][1])
    conclusion = False
    numbered = []

    for paragraph in root.xpath("/w:document/w:body/w:p", namespaces=NS):
        if text_of(paragraph) == "ЗАКЛЮЧЕНИЕ":
            conclusion = True
        elif text_of(paragraph) == "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ":
            conclusion = False

        if conclusion:
            numbered.extend(paragraph.xpath("./w:pPr/w:numPr/w:numId", namespaces=NS))

    if len(numbered) != 7:
        raise ValueError("В заключении ожидалось семь нумерованных выводов")

    previous_id = numbered[0].get(f"{{{W}}}val")
    previous = numbering.xpath(f'./w:num[@w:numId="{previous_id}"]', namespaces=NS)[0]
    number = deepcopy(previous)
    number_id = str(
        1
        + max(
            int(item.get(f"{{{W}}}numId")) for item in numbering.findall(f"{{{W}}}num")
        )
    )
    number.set(f"{{{W}}}numId", number_id)

    for element in list(number.findall(f"{{{W}}}lvlOverride")):
        number.remove(element)

    override = etree.SubElement(number, f"{{{W}}}lvlOverride")
    override.set(f"{{{W}}}ilvl", "0")
    etree.SubElement(override, f"{{{W}}}startOverride").set(f"{{{W}}}val", "1")
    numbering.append(number)

    for element in numbered:
        element.set(f"{{{W}}}val", number_id)

    for name, xml in (("word/styles.xml", styles), ("word/numbering.xml", numbering)):
        parts[name] = (
            parts[name][0],
            etree.tostring(
                xml, xml_declaration=True, encoding="UTF-8", standalone=True
            ),
        )


def finalize_word_layout():
    """Сохранить вычисленное Word содержание и автоподбор столбцов."""
    updated = QA / "word_updated.docx"

    with ZipFile(DOCUMENT) as source:
        original_xml = etree.fromstring(source.read("word/document.xml"))
        original_image = source.read("word/media/image1.emf")

    with ZipFile(updated) as source:
        parts = {item.filename: (item, source.read(item)) for item in source.infolist()}

    root = etree.fromstring(parts["word/document.xml"][1])
    original_body = original_xml.find(f"{{{W}}}body")
    body = root.find(f"{{{W}}}body")
    boundary = title_boundary(original_body)

    if title_boundary(body) != boundary:
        raise ValueError("Word изменил границу титульного листа")

    if parts["word/media/image1.emf"][1] != original_image:
        raise ValueError("Word изменил иллюстрацию титульного листа")

    for index in range(boundary):
        body.replace(body[index], deepcopy(original_body[index]))

    normalize_word_lists_and_toc(root, parts)
    text = text_of(root)

    if "Содержание обновляется" in text:
        raise ValueError("Поле содержания не обновлено")

    if re.search(
        r"ревизи|\b[0-9a-f]{40,64}\b|РЕФЕРАТ|\[УТОЧНИТЬ|\[ПРОВЕРИТЬ",
        text,
        re.IGNORECASE,
    ):
        raise ValueError("В отчёте остался запрещённый фрагмент")

    cached_entries = root.xpath(
        '//w:hyperlink[starts-with(@w:anchor,"_Toc")]', namespaces=NS
    )

    if len(cached_entries) != 14:
        raise ValueError("В содержании ожидалось 14 разделов")

    assert [
        etree.tostring(item, method="c14n", exclusive=True)
        for item in list(body)[:boundary]
    ] == [
        etree.tostring(item, method="c14n", exclusive=True)
        for item in list(original_body)[:boundary]
    ]
    payload = etree.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    staging = DOCUMENT.with_suffix(".tmp.docx")

    with ZipFile(staging, "w", ZIP_DEFLATED) as result:
        for name, (info, data) in parts.items():
            result.writestr(info, payload if name == "word/document.xml" else data)

    staging.replace(DOCUMENT)
    print("Содержание с номерами страниц и ширина таблиц сохранены. Титул сохранён.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finalize", action="store_true", help="Перенести проверенную вёрстку из Word"
    )
    arguments = parser.parse_args()

    if arguments.finalize:
        finalize_word_layout()
    else:
        main()
