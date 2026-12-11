from pathlib import Path
from docx import Document
from docx.oxml.ns import qn

root = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma")
path = root / "report" / "НИР_промпт_инъекции_черновик.docx"
doc = Document(path)

out = []
out.append("=== FULL TEXT ===")
for i, p in enumerate(doc.paragraphs):
    out.append(f"[{i}] {p.text}")
out.append("\n=== TABLE XML DETAIL ===")
for ti, table in enumerate(doc.tables, 1):
    out.append(f"--- table {ti} ---")
    for ri, row in enumerate(table.rows):
        for ci, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                runs = [(r.text, r.font.name, r.font.size.pt if r.font.size else None, r.bold, r.italic) for r in p.runs]
                out.append(f"  r{ri}c{ci} align={p.alignment} style={p.style.name} text={p.text!r} runs={runs}")
    # tblPr
    out.append("  tblPr: " + table._tbl.tblPr.xml[:1500])

out.append("\n=== TOC XML ===")
for i in range(9, 20):
    p = doc.paragraphs[i]
    out.append(f"--- p{i} {p.text!r}")
    out.append(p._p.xml[:2500])

out.append("\n=== STYLE NORMAL XML ===")
out.append(doc.styles["Normal"].element.xml[:3000])
out.append("\n=== STYLE HEADING1 XML ===")
out.append(doc.styles["Heading 1"].element.xml[:3000])
out.append("\n=== STYLE TOC1 XML ===")
out.append(doc.styles["toc 1"].element.xml[:3000])

out.append("\n=== SETTINGS ===")
out.append(doc.settings.element.xml[:3000])

out.append("\n=== CHARS ===")
full = "\n".join(p.text for p in doc.paragraphs)
for ch, name in [("\u0451", "yo"), ("\u2014", "emdash"), ("\u2013", "endash"), ("\t", "tab")]:
    out.append(f"{name}: {full.count(ch)}")

(root / ".tmp" / "docx_detail.txt").write_text("\n".join(out), encoding="utf-8")
print("ok")
