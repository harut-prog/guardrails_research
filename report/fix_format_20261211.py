"""Apply the approved presentation typography and NIR report layout."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches


ROOT = Path(__file__).parent
DECK = ROOT / "НИР_презентация_переработанная.pptx"
REPORT = ROOT / "НИР_промпт_инъекции_черновик.docx"


def fix_deck():
    deck = Presentation(DECK)
    for slide in deck.slides:
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    if run.font.name == "Inter":
                        run.font.name = "Arial"

    slide = deck.slides[15]
    for shape in list(slide.shapes):
        if shape.name == "Формула LaTeX gate" or shape.name.startswith("Правило согласия —"):
            slide.shapes._spTree.remove(shape._element)
    for index, (top, line) in enumerate((
        (2.53, "H ≥ 0,5  и  W ≥ 0,5"),
        (3.53, "H < 0,5  и  W < 0,5"),
        (4.53, "Оценки расходятся"),
    )):
        box = slide.shapes.add_textbox(Inches(3.2), Inches(top), Inches(5.2), Inches(0.55))
        box.name = f"Правило согласия — условие {index + 1}"
        frame = box.text_frame
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame.word_wrap = False
        paragraph = frame.paragraphs[0]
        paragraph.alignment = PP_ALIGN.LEFT
        run = paragraph.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(21)
        run.font.color.rgb = PptRGBColor(19, 39, 68)

    deck.save(DECK)

    # python-pptx does not expose fonts stored in empty paragraphs or the
    # embedded-font list. Remove those references from the OOXML package too.
    with NamedTemporaryFile(dir=ROOT, suffix=".pptx", delete=False) as tmp:
        temp_path = Path(tmp.name)
    with ZipFile(DECK) as source, ZipFile(temp_path, "w") as target:
        for item in source.infolist():
            if item.filename == "ppt/fonts/font5.fntdata":
                continue
            content = source.read(item.filename)
            if item.filename == "ppt/presentation.xml":
                root = etree.fromstring(content)
                ns = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
                for font in root.xpath(".//p:embeddedFont[p:font[@typeface='Inter']]", namespaces=ns):
                    font.getparent().remove(font)
                content = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
            elif item.filename == "ppt/_rels/presentation.xml.rels":
                root = etree.fromstring(content)
                for relation in root:
                    if relation.get("Id") == "rId33" and relation.get("Target") == "fonts/font5.fntdata":
                        root.remove(relation)
                content = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
            elif item.filename.startswith("ppt/") and item.filename.endswith(".xml"):
                content = content.replace(b'typeface="Inter"', b'typeface="Arial"')
            target.writestr(item, content)
    temp_path.replace(DECK)


def fix_report():
    document = Document(REPORT)
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.first_line_indent = Cm(1.25)

    heading = document.styles["Heading 1"]
    heading.font.name = "Times New Roman"
    heading.font.size = Pt(14)
    heading.font.bold = True
    heading.font.color.rgb = RGBColor(0, 0, 0)
    heading.paragraph_format.line_spacing = 1.5

    for section in document.sections:
        section.left_margin = Cm(3)
        section.right_margin = Cm(1.5)
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)

    for paragraph in document.paragraphs:
        if paragraph.style.name != "Heading 1":
            continue
        if paragraph.text[:1].isdigit():
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.first_line_indent = Cm(1.25)
        else:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Cm(0)
    document.save(REPORT)


if __name__ == "__main__":
    fix_deck()
    fix_report()
