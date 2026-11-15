"""Точечно обновить существующий отчёт, сохранив пользовательские правки."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import re

from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "report" / "НИР_рабочий_отчёт.docx"
QA = Path(r"C:\Users\arutg\AppData\Local\Temp\nir_report_revision")
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}
DATASET_HASHES = (
    "4f61ecb038e9c3fb77e21034b22511b523772cdd",
    "586dd332600a6be947c0f9e502689da8c806ab8e",
)


def text_of(element):
    return "".join(element.xpath(".//w:t/text()", namespaces=NS))


def set_paragraph_text(paragraph, value):
    """Изменить текст, сохранив оформление существующего абзаца."""
    nodes = paragraph.findall(f".//{{{W}}}t")

    if not nodes:
        raise ValueError("В изменяемом абзаце отсутствует текст")

    nodes[0].text = value

    for node in nodes[1:]:
        node.text = ""


def paragraph_like(template, value):
    paragraph = etree.Element(f"{{{W}}}p")
    properties = deepcopy(template.find(f"{{{W}}}pPr"))

    if properties is not None:
        for name in ("sectPr", "pageBreakBefore", "numPr"):
            item = properties.find(f"{{{W}}}{name}")

            if item is not None:
                properties.remove(item)

        paragraph.append(properties)

    run = etree.SubElement(paragraph, f"{{{W}}}r")
    etree.SubElement(run, f"{{{W}}}t").text = value

    return paragraph


def task_numbering(numbering):
    """Использовать отдельный нумерованный список задач без изменения списков шаблона."""
    for abstract in numbering.findall(f"{{{W}}}abstractNum"):
        name = abstract.find(f"{{{W}}}name")

        if name is not None and name.get(f"{{{W}}}val") == "ResearchTasks":
            abstract_id = abstract.get(f"{{{W}}}abstractNumId")

            for item in numbering.findall(f"{{{W}}}num"):
                reference = item.find(f"{{{W}}}abstractNumId")

                if reference.get(f"{{{W}}}val") == abstract_id:
                    return item.get(f"{{{W}}}numId")

    abstracts = numbering.findall(f"{{{W}}}abstractNum")
    numbers = numbering.findall(f"{{{W}}}num")
    abstract_id = str(
        1 + max((int(x.get(f"{{{W}}}abstractNumId")) for x in abstracts), default=-1)
    )
    number_id = str(1 + max((int(x.get(f"{{{W}}}numId")) for x in numbers), default=0))
    abstract = etree.Element(f"{{{W}}}abstractNum")
    abstract.set(f"{{{W}}}abstractNumId", abstract_id)

    for name, value in (("multiLevelType", "singleLevel"), ("name", "ResearchTasks")):
        etree.SubElement(abstract, f"{{{W}}}{name}").set(f"{{{W}}}val", value)

    level = etree.SubElement(abstract, f"{{{W}}}lvl")
    level.set(f"{{{W}}}ilvl", "0")

    for name, value in (
        ("start", "1"),
        ("numFmt", "decimal"),
        ("lvlText", "%1."),
        ("lvlJc", "left"),
    ):
        etree.SubElement(level, f"{{{W}}}{name}").set(f"{{{W}}}val", value)

    properties = etree.SubElement(level, f"{{{W}}}pPr")
    indent = etree.SubElement(properties, f"{{{W}}}ind")
    indent.set(f"{{{W}}}left", "709")
    indent.set(f"{{{W}}}hanging", "354")
    position = numbering.index(numbers[0]) if numbers else len(numbering)
    numbering.insert(position, abstract)
    number = etree.SubElement(numbering, f"{{{W}}}num")
    number.set(f"{{{W}}}numId", number_id)
    etree.SubElement(number, f"{{{W}}}abstractNumId").set(f"{{{W}}}val", abstract_id)

    return number_id


def ensure_owasp_reference(body):
    """Добавить разрешённый пользователем первоисточник и согласовать номера ссылок."""
    url = "https://genai.owasp.org/llmrisk/llm01-prompt-injection/"

    if any(url in text_of(item) for item in body):
        return False

    references = [item for item in body if text_of(item).startswith("1. Dzhaliuk")]

    if len(references) != 1:
        raise ValueError("Не удалось проверить текущую нумерацию источников")

    first_reference = references[0]
    bibliography = False

    for item in body:
        value = text_of(item)

        if value == "Список использованных источников":
            bibliography = True
            continue

        if bibliography:
            match = re.match(r"([1-5])\. ", value)

            if match:
                value = str(int(match.group(1)) + 1) + value[match.end(1) :]
        else:
            value = re.sub(
                r"\[([1-5](?:,\s*[1-5])*)\]",
                lambda match: (
                    "["
                    + ", ".join(
                        str(int(x.strip()) + 1) for x in match.group(1).split(",")
                    )
                    + "]"
                ),
                value,
            )

        if value != text_of(item):
            set_paragraph_text(item, value)

    entry = paragraph_like(
        first_reference,
        "1. OWASP GenAI Security Project. LLM01:2025 Prompt Injection. URL: "
        + url
        + " (дата обращения: 15.11.2026). Текст: электронный.",
    )
    body.insert(body.index(first_reference), entry)

    return True


def update_introduction(body, numbering):
    source = ROOT / "report" / "sections" / "01_введение.md"
    headings = [item for item in body if text_of(item) == "Введение"]

    if len(headings) != 1:
        raise ValueError("Не удалось определить введение")

    heading = headings[0]
    start = body.index(heading) + 1
    candidates = [
        item for item in list(body)[start:] if re.match(r"^1\s+", text_of(item))
    ]

    if not candidates:
        raise ValueError("Не удалось определить границу первой главы")

    following = candidates[0]
    end = body.index(following)
    template = deepcopy(body[start])
    title_before = [etree.tostring(item) for item in list(body)[:start]]

    for item in list(body)[start:end]:
        body.remove(item)

    added_source = ensure_owasp_reference(body)
    number_id = task_numbering(numbering)
    blocks = [
        x.strip() for x in source.read_text(encoding="utf-8").split("\n\n") if x.strip()
    ]

    if blocks[0] != "# Введение":
        raise ValueError("Неожиданная структура источника введения")

    tasks = 0

    for block in blocks[1:]:
        lines = block.splitlines() if re.match(r"^\d\. ", block) else [block]

        for line in lines:
            match = re.match(r"^([1-7])\. (.+)", line)
            item = paragraph_like(template, match.group(2) if match else line)

            if match:
                tasks += 1
                properties = item.find(f"{{{W}}}pPr")

                if properties is None:
                    properties = etree.SubElement(item, f"{{{W}}}pPr")

                number = etree.Element(f"{{{W}}}numPr")
                etree.SubElement(number, f"{{{W}}}ilvl").set(f"{{{W}}}val", "0")
                etree.SubElement(number, f"{{{W}}}numId").set(f"{{{W}}}val", number_id)
                properties.insert(1, number)
                indent = properties.find(f"{{{W}}}ind")

                if indent is None:
                    indent = etree.SubElement(properties, f"{{{W}}}ind")

                indent.attrib.pop(f"{{{W}}}firstLine", None)
                indent.set(f"{{{W}}}left", "709")
                indent.set(f"{{{W}}}hanging", "354")

            body.insert(body.index(following), item)

    if tasks != 7:
        raise ValueError("Во введении должно быть ровно семь задач")

    # Отделяем введение от основной части, сохраняя её существующий текст.
    properties = following.find(f"{{{W}}}pPr")

    if properties is None:
        properties = etree.SubElement(following, f"{{{W}}}pPr")

    page_break = properties.find(f"{{{W}}}pageBreakBefore")

    if page_break is None:
        page_break = etree.Element(f"{{{W}}}pageBreakBefore")
        properties.insert(1, page_break)

    page_break.set(f"{{{W}}}val", "true")
    assert [etree.tostring(item) for item in list(body)[:start]] == title_before

    return {
        "tasks": tasks,
        "owasp_added": added_source,
        "source": str(source.relative_to(ROOT)),
    }


def update():
    source_bytes = DOCUMENT.read_bytes()

    with ZipFile(DOCUMENT) as archive:
        parts = {
            entry.filename: (entry, archive.read(entry)) for entry in archive.infolist()
        }

    xml = etree.fromstring(parts["word/document.xml"][1])
    body = xml.find(f"{{{W}}}body")
    abstracts = [item for item in body if text_of(item) == "РЕФЕРАТ"]
    introductions = [item for item in body if text_of(item) == "Введение"]

    if len(abstracts) > 1 or len(introductions) != 1:
        raise ValueError("Неоднозначные границы структурных частей отчёта")

    removed = 0

    if abstracts:
        start = body.index(abstracts[0])
        end = body.index(introductions[0])

        if start >= end:
            raise ValueError("Неожиданный порядок разделов")

        prefix = [etree.tostring(item) for item in list(body)[:start]]
        suffix = [etree.tostring(item) for item in list(body)[end:]]
        targets = list(body)[start:end]

        # Другие структурные элементы нельзя удалять вместе с рефератом.
        for item in targets[1:]:
            if text_of(item) in {"Содержание", "СОДЕРЖАНИЕ", "Перечень сокращений"}:
                raise ValueError("Между рефератом и введением найдены другие разделы")

        for item in targets:
            body.remove(item)

        removed = len(targets)
        assert [etree.tostring(item) for item in list(body)[:start]] == prefix
        assert [etree.tostring(item) for item in list(body)[start:]] == suffix

    original_tables = [etree.tostring(item) for item in body.findall(f"{{{W}}}tbl")]
    numbering = etree.fromstring(parts["word/numbering.xml"][1])
    introduction_summary = update_introduction(body, numbering)

    replacements = 0

    for paragraph in body.findall(f".//{{{W}}}p"):
        original = text_of(paragraph)
        changed = original

        for revision in DATASET_HASHES:
            changed = re.sub(
                rf",\s*ревизия\s+{revision}", "", changed, flags=re.IGNORECASE
            )
            changed = re.sub(
                rf"Ревизия источника зафиксирована:\s*{revision}\.\s*", "", changed
            )
            changed = re.sub(rf"\s*Ревизия:\s*{revision}\.", "", changed)

        if changed != original:
            nodes = paragraph.findall(f".//{{{W}}}t")
            nodes[0].text = changed

            for node in nodes[1:]:
                node.text = ""

            replacements += 1

    assert [
        etree.tostring(item) for item in body.findall(f"{{{W}}}tbl")
    ] == original_tables

    payload = etree.tostring(
        xml, xml_declaration=True, encoding="UTF-8", standalone=True
    )

    if any(revision.encode() in payload for revision in DATASET_HASHES):
        raise ValueError("В отчёте осталось упоминание ревизии датасета")

    if DOCUMENT.read_bytes() != source_bytes:
        raise RuntimeError("Документ изменился во время обработки; запись отменена")

    numbering_payload = etree.tostring(
        numbering, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    changed_parts = {
        "word/document.xml": payload,
        "word/numbering.xml": numbering_payload,
    }
    staging = DOCUMENT.with_suffix(".tmp.docx")

    with ZipFile(staging, "w", ZIP_DEFLATED) as result:
        for name, (entry, data) in parts.items():
            result.writestr(entry, changed_parts.get(name, data))

    with ZipFile(staging) as result:
        for name, (_, data) in parts.items():
            if name not in changed_parts:
                assert result.read(name) == data

    staging.replace(DOCUMENT)
    QA.mkdir(parents=True, exist_ok=True)
    manifest = {
        "before_sha256": sha256(source_bytes).hexdigest(),
        "after_sha256": sha256(DOCUMENT.read_bytes()).hexdigest(),
        "changed_parts": list(changed_parts),
        "introduction": introduction_summary,
        "removed_abstract_elements": removed,
        "paragraphs_without_dataset_revision": replacements,
        "unchanged_package_parts_preserved": True,
        "tables_preserved": True,
    }
    (QA / "edit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    update()
