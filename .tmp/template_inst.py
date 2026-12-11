from docx import Document
d=Document(r"report\requirements\Titulny_list_osen_2026.docx")
for p in d.paragraphs:
    if "ИНСТИТУТ ФИНАНСОВЫХ" in p.text:
        for r in p.runs:
            print(repr(r.text), "bold", r.bold, "italic", r.italic, "size", r.font.size.pt if r.font.size else None)
