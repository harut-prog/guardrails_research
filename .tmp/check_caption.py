from docx import Document
from docx.shared import Cm
p=Document(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\word-gost\report\НИР_промпт_инъекции_черновик.docx")
for para in p.paragraphs:
    if para.text.strip().startswith("Таблица "):
        pf=para.paragraph_format
        print(repr(para.text[:40]), "align", para.alignment,
              "left", pf.left_indent.cm if pf.left_indent else None,
              "first", pf.first_line_indent.cm if pf.first_line_indent else None,
              "line", pf.line_spacing,
              "runs", [(r.text[:10], r.font.size.pt if r.font.size else None) for r in para.runs])
