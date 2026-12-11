from pathlib import Path
from pptx import Presentation
from pptx.oxml.ns import qn

path = Path(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\deck-actuality\report\НИР_презентация_переработанная.pptx")
deck = Presentation(path)
for idx in [2, 3, 4, 5, 18, 19, 20]:
    slide = deck.slides[idx]
    print(f"===== slide {idx + 1} =====")
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for p in shape.text_frame.paragraphs:
            for r in p.runs:
                hlink = r._r.find(qn('a:rPr'))
                link = None
                if hlink is not None:
                    h = hlink.find(qn('a:hlinkClick'))
                    if h is not None:
                        link = h.get(qn('r:id'))
                if r.hyperlink.address or link or r.font.underline:
                    print(
                        shape.name,
                        repr(r.text),
                        "addr=", r.hyperlink.address,
                        "rel=", link,
                        "underline=", r.font.underline,
                        "color=", r.font.color.rgb if r.font.color and r.font.color.type is not None else None,
                        "size=", r.font.size.pt if r.font.size else None,
                    )
