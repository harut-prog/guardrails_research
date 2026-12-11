from pathlib import Path
from pptx import Presentation

path = Path(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\deck-actuality\report\НИР_презентация_переработанная.pptx")
deck = Presentation(path)
for idx in [2, 3, 4, 5]:
    slide = deck.slides[idx]
    print(f"===== slide {idx + 1} =====")
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        print(f"-- {shape.name} L{shape.left} T{shape.top} W{shape.width} H{shape.height}")
        for p in shape.text_frame.paragraphs:
            print("   para align", p.alignment)
            for r in p.runs:
                print(
                    "     run", repr(r.text),
                    "color=", r.font.color.rgb if r.font.color and r.font.color.type is not None else None,
                    "size=", r.font.size.pt if r.font.size else None,
                    "bold=", r.font.bold, "underline=", r.font.underline,
                    "name=", r.font.name,
                )
