from docx import Document
p=Document(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\word-gost\report\НИР_промпт_инъекции_черновик.docx")
for ti,t in enumerate(p.tables,1):
    print("table",ti)
    for ri,row in enumerate(t.rows[:2]):
        for ci,c in enumerate(row.cells[:2]):
            for para in c.paragraphs:
                pf=para.paragraph_format
                print(ri,ci,"left",pf.left_indent.cm if pf.left_indent else None,"first",pf.first_line_indent.cm if pf.first_line_indent else None,"align",para.alignment)
