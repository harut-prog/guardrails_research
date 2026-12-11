from pathlib import Path
from pptx import Presentation

root = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma")
paths = sorted((root / "report").glob("*.pptx"))
out = []
for path in paths:
    out.append(f"===== {path.name} =====")
    deck = Presentation(path)
    out.append(f"slide size: {deck.slide_width} x {deck.slide_height}")
    for i, slide in enumerate(deck.slides, 1):
        out.append(f"--- slide {i} ---")
        for shape in slide.shapes:
            kind = shape.shape_type
            name = shape.name
            pos = f"L{shape.left} T{shape.top} W{shape.width} H{shape.height}"
            text = ""
            if shape.has_text_frame:
                text = " | ".join(p.text for p in shape.text_frame.paragraphs if p.text.strip())
            out.append(f"  [{kind}] {name!r} {pos} :: {text}")
            if shape.has_table:
                for row in shape.table.rows:
                    out.append("     TABLE: " + " || ".join(c.text for c in row.cells))
        out.append(f"  NOTES: {slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ''}")
(root / ".tmp" / "pptx_dump.txt").write_text("\n".join(out), encoding="utf-8")
print("done", len(paths))
