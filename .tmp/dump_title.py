from docx import Document
from pathlib import Path
for name in ["Titulny_list_osen_2026.docx", "title.docx"]:
    p = Path("report/requirements") / name
    d = Document(p)
    print("=====", name, "=====")
    for i, para in enumerate(d.paragraphs):
        runs = []
        for r in para.runs:
            runs.append((r.text, r.font.name, r.font.size.pt if r.font.size else None, r.bold))
        if para.text.strip():
            print(i, repr(para.text), para.alignment, para.paragraph_format.first_line_indent, runs[:3])
