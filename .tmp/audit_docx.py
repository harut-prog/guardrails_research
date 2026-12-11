from pathlib import Path
from docx import Document
from docx.shared import Pt

root = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma")
path = root / "report" / "НИР_промпт_инъекции_черновик.docx"
doc = Document(path)

out = []
out.append("=== SECTIONS ===")
for i, s in enumerate(doc.sections, 1):
    out.append(
        f"{i}: page {s.page_width.cm if s.page_width else None}x{s.page_height.cm if s.page_height else None} cm, "
        f"margins L{s.left_margin.cm:.2f} R{s.right_margin.cm:.2f} T{s.top_margin.cm:.2f} B{s.bottom_margin.cm:.2f}, "
        f"gutter {s.gutter.cm:.2f}, header {s.header_distance.cm:.2f}, footer {s.footer_distance.cm:.2f}"
    )
    out.append(f"   different_first_page={s.different_first_page_header_footer}")
    for p in s.footer.paragraphs:
        out.append(f"   FOOTER p: align={p.alignment} text={p.text!r}")
        for r in p.runs:
            out.append(f"      run {r.text!r} font={r.font.name} size={r.font.size} field={r._element.xml[:400]}")
    if s.footer._element.xpath('.//w:fldSimple | .//w:instrText'):
        out.append("   FOOTER HAS FIELDS")

out.append("\n=== STYLES (used) ===")
OUT_STYLES = {}
for p in doc.paragraphs:
    OUT_STYLES.setdefault(p.style.name, 0)
    OUT_STYLES[p.style.name] += 1
for name, count in sorted(OUT_STYLES.items(), key=lambda x: -x[1]):
    st = doc.styles[name]
    f = st.font
    pf = st.paragraph_format
    out.append(
        f"{name!r} used {count}: font={f.name} size={f.size.pt if f.size else None} bold={f.bold} "
        f"italic={f.italic} color={f.color.rgb if f.color and f.color.type is not None else None} "
        f"line={pf.line_spacing} before={pf.space_before.pt if pf.space_before else None} "
        f"after={pf.space_after.pt if pf.space_after else None} first={pf.first_line_indent.cm if pf.first_line_indent else 0} "
        f"align={pf.alignment} keep_next={pf.keep_with_next} page_break_before={pf.page_break_before}"
    )

out.append("\n=== PARAGRAPHS ===")
for i, p in enumerate(doc.paragraphs):
    text = p.text
    pf = p.paragraph_format
    runs = []
    for r in p.runs:
        if r.font.name or r.font.size or r.bold or r.italic:
            runs.append(f"[{r.text[:20]!r} name={r.font.name} size={r.font.size.pt if r.font.size else None} b={r.bold} i={r.italic}]")
    out.append(
        f"{i:03d} style={p.style.name!r} align={pf.alignment} line={pf.line_spacing} "
        f"first={pf.first_line_indent.cm if pf.first_line_indent else 0} before={pf.space_before.pt if pf.space_before else None} "
        f"after={pf.space_after.pt if pf.space_after else None} pagebreak={pf.page_break_before} "
        f"len={len(text)} | {text[:160]!r}"
        + (" RUNS:" + " ".join(runs) if runs else "")
    )

out.append("\n=== TABLES ===")
for ti, table in enumerate(doc.tables, 1):
    out.append(f"table {ti}: rows={len(table.rows)} cols={len(table.columns)} style={table.style.name if table.style else None}")
    for ri, row in enumerate(table.rows):
        out.append("   " + " || ".join(c.text.replace("\n", " / ") for c in row.cells))

out.append("\n=== INLINE SHAPES ===")
for sh in doc.inline_shapes:
    out.append(f"{sh.type} {sh.width.cm:.2f}x{sh.height.cm:.2f}")

out.append("\n=== NUMBERING / LISTS ===")
try:
    from docx.oxml.ns import qn
    for i, p in enumerate(doc.paragraphs):
        ppr = p._p.pPr
        if ppr is not None and ppr.find(qn('w:numPr')) is not None:
            out.append(f"{i:03d} numbered list: {p.text[:80]!r}")
except Exception as e:
    out.append(str(e))

(root / ".tmp" / "docx_audit.txt").write_text("\n".join(out), encoding="utf-8")
print("paragraphs", len(doc.paragraphs), "tables", len(doc.tables), "sections", len(doc.sections))
