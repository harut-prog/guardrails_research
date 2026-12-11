from pathlib import Path
from docx import Document
from docx.oxml.ns import qn

root = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma")
for name in ["Titulny_list_osen_2026.docx", "title.docx"]:
    path = root / "report" / "requirements" / name
    doc = Document(path)
    print("=====", name, "=====")
    sect = doc.sections[0]
    print("page", sect.page_width.cm, sect.page_height.cm,
          "margins", sect.left_margin.cm, sect.right_margin.cm, sect.top_margin.cm, sect.bottom_margin.cm)
    body = doc.element.body
    idx = 0
    for child in body.iterchildren():
        if child.tag == qn('w:p'):
            from docx.text.paragraph import Paragraph
            p = Paragraph(child, doc)
            idx += 1
            print(f"P{idx}: style={p.style.name!r} align={p.alignment} spacing line={p.paragraph_format.line_spacing} "
                  f"before={p.paragraph_format.space_before} after={p.paragraph_format.space_after} "
                  f"text={p.text!r}")
        elif child.tag == qn('w:tbl'):
            from docx.table import Table
            t = Table(child, doc)
            print(f"TABLE rows={len(t.rows)} cols={len(t.columns)}")
            for row in t.rows:
                print("   " + " || ".join(c.text.replace("\n", " / ") for c in row.cells))
        else:
            print("OTHER", child.tag)
    print()
