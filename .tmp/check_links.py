from pptx import Presentation
from pptx.oxml.ns import qn
p=Presentation(r"report\НИР_презентация_переработанная.pptx")
for i in [2,3,4,5]:
    s=p.slides[i]
    print("slide",i+1)
    for sh in s.shapes:
        if not sh.has_text_frame: continue
        for para in sh.text_frame.paragraphs:
            for r in para.runs:
                rpr=r._r.find(qn("a:rPr"))
                link = rpr.find(qn("a:hlinkClick")) if rpr is not None else None
                if r.hyperlink.address or link is not None:
                    print("  LINK", sh.name, repr(r.text), r.hyperlink.address)
