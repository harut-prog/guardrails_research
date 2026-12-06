from pathlib import Path
from datetime import date
from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

root = Path(__file__).resolve().parent
template = root / 'requirements/title.docx'
if not template.exists():
    title = Document(root / 'НИР_Гаранян.docx')
    marker = next(p._p for p in title.paragraphs if p.text == 'РЕФЕРАТ')
    for node in [marker, *marker.itersiblings()]:
        if node.tag != qn('w:sectPr'):
            title.element.body.remove(node)
    title.save(template)

doc = Document(template)
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(14)
fmt = normal.paragraph_format
fmt.first_line_indent, fmt.line_spacing = Mm(12.5), 1.5
fmt.space_before = fmt.space_after = Pt(0)
fmt.alignment = Align.JUSTIFY
for i in range(1, 5):
    style = doc.styles[f'Heading {i}']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(14)
    style.font.bold = i < 4
    style.font.italic = i > 2
    fmt = style.paragraph_format
    fmt.first_line_indent = Mm(0)
    fmt.alignment = Align.LEFT
    fmt.space_before = fmt.space_after = Pt(0)
    fmt.line_spacing = 1.5
    fmt.keep_with_next = True
    fmt.page_break_before = i == 1
sec = doc.sections[-1]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.left_margin, sec.right_margin = Mm(30), Mm(15)
sec.top_margin = sec.bottom_margin = Mm(20)
sec.different_first_page_header_footer = True
doc.styles['Footer'].font.name = 'Times New Roman'
doc.styles['Footer'].font.size = Pt(10)
for p in sec.footer.paragraphs:
    p.alignment = Align.CENTER
    for run in p.runs:
        run.font.size = Pt(10)

head = doc.add_paragraph('СОДЕРЖАНИЕ')
head.paragraph_format.page_break_before = True
head.paragraph_format.first_line_indent = Mm(0)
head.paragraph_format.keep_with_next = True
head.runs[0].bold = True
p = doc.add_paragraph()
p.paragraph_format.first_line_indent = Mm(0)
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), r'TOC \o "1-2" \h \z')
p._p.append(field)

def caption(text, centered=False):
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Mm(0)
    p.paragraph_format.line_spacing = 1
    p.alignment = Align.CENTER if centered else Align.LEFT
    p.runs[0].font.size = Pt(12)
    p.paragraph_format.keep_with_next = not centered

is_table = False
bibliography = False
for line in (root / 'coursework.txt').read_text(encoding='utf-8').splitlines():
    if line.startswith('!table|'):
        _, number, title = line.split('|')
        caption(f'Таблица {number} – {title}')
        is_table, table = True, None
    elif line == '!end':
        is_table = False
    elif is_table:
        values = line.split('|')
        if table is None:
            table = doc.add_table(rows=0, cols=len(values))
            table.style = 'Table Grid'
        row = table.add_row()
        tr = row._tr.get_or_add_trPr()
        tr.append(OxmlElement('w:cantSplit'))
        if len(table.rows) == 1:
            tr.append(OxmlElement('w:tblHeader'))
        for idx, value in enumerate(values):
            p = row.cells[idx].paragraphs[0]
            p.paragraph_format.first_line_indent = Mm(0)
            p.paragraph_format.line_spacing = 1
            p.alignment = Align.LEFT if idx == 0 else Align.CENTER
            r = p.add_run(value)
            r.font.size = Pt(12)
            r.bold = len(table.rows) == 1
    elif line.startswith('!figure|'):
        _, number, stem, title, max_width, max_height = line.split('|')
        path = root / 'figures' / f'{stem}.png'
        with Image.open(path) as im:
            width = min(float(max_width), float(max_height) * im.width / im.height)
        p = doc.add_paragraph()
        p.alignment = Align.CENTER
        p.paragraph_format.first_line_indent = Mm(0)
        p.paragraph_format.line_spacing = 1
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Mm(width))
        caption(f'Рисунок {number} – {title}', centered=True)
    elif line.startswith('!eq|'):
        _, number, expression = line.split('|')
        p = doc.add_paragraph(f'\t{expression}\t({number})')
        fmt = p.paragraph_format
        fmt.first_line_indent = Mm(0)
        fmt.tab_stops.add_tab_stop(Mm(82.5), WD_TAB_ALIGNMENT.CENTER)
        fmt.tab_stops.add_tab_stop(Mm(165), WD_TAB_ALIGNMENT.RIGHT)
    elif line.startswith('#'):
        prefix, title = line.split(' ', 1)
        bibliography = title == 'СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ'
        p = doc.add_heading(title, len(prefix))
        if len(prefix) == 1 and title[0].isdigit():
            p.paragraph_format.page_break_before = False
            p.paragraph_format.space_before = Pt(10)
    elif line:
        suffix = f' (дата обращения: {date.today():%d.%m.%Y}).' if bibliography and 'URL:' in line else ''
        doc.add_paragraph(line + suffix)

settings = doc.settings.element
update = settings.find(qn('w:updateFields'))
if update is None:
    update = OxmlElement('w:updateFields')
    settings.append(update)
update.set(qn('w:val'), 'true')
doc.core_properties.title = 'Детекция промпт-инъекций с помощью компактных языковых моделей'
doc.core_properties.author = 'Гаранян А.Э.'
doc.save(root / 'Курсовая_Гаранян.docx')
