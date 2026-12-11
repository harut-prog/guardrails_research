from docx import Document
p=Document(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\word-gost\report\НИР_промпт_инъекции_черновик.docx")
print("tables", len(p.tables))
for i,t in enumerate(p.tables,1):
    print("table",i,"rows",len(t.rows),"cols",len(t.columns))
    for row in t.rows[:2]:
        print("  ", " || ".join(c.text.replace("\n"," / ") for c in row.cells))
