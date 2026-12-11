from docx import Document
from pathlib import Path
p=Document(r"report\requirements\Titulny_list_osen_2026.docx")
print("inline shapes", len(p.inline_shapes))
for sh in p.inline_shapes:
    print(sh.type, sh.width.cm, sh.height.cm)
# check first page XML for drawing
from docx.oxml.ns import qn
body=p.element.body
for child in list(body.iterchildren())[:60]:
    if child.tag==qn('w:p'):
        drawings=child.findall('.//'+qn('w:drawing'))
        if drawings:
            print("drawing in paragraph", child.xpath('string(.)')[:40])
