from docx import Document
p=Document(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\word-gost\report\НИР_промпт_инъекции_черновик.docx")
t=p.tables[2]
for ri,row in enumerate(t.rows):
    c=row.cells[0]
    for para in c.paragraphs:
        print(ri, repr(c.text), para.alignment)
