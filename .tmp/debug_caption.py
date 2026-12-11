from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
p=Document(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\word-gost\report\НИР_промпт_инъекции_черновик.docx")
body=list(p.element.body.iterchildren())
for i,el in enumerate(body):
    if el.tag!=qn('w:p'): continue
    par=Paragraph(el,p)
    if par.text.strip().startswith('Таблица '):
        pf=par.paragraph_format
        print(repr(par.text[:20]), 'first attr', pf.first_line_indent, 'left attr', pf.left_indent)
        print(par._p.pPr.xml[:600])
