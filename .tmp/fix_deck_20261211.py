"""Правки презентации: порядок слайдов и источники актуальности."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\deck-actuality")
DECK = ROOT / "report" / "НИР_презентация_переработанная.pptx"
SHOTS = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma\.tmp\obscura")

NAVY = RGBColor(0x13, 0x27, 0x44)
SOURCE = RGBColor(0x43, 0x53, 0x67)


def shape_by_name(slide, name):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    raise KeyError(name)


def remove_shape(shape):
    shape._element.getparent().remove(shape._element)


def set_caption(shape, text, size=15, color=NAVY, bold=False):
    """Оставляет в рамке одну подпись без ссылки и подчеркивания."""
    frame = shape.text_frame
    frame.clear()
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.underline = False
    run.font.color.rgb = color
    run.hyperlink.address = None
    rpr = run._r.get_or_add_rPr()
    for link in rpr.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}hlinkClick"):
        rpr.remove(link)


def main():
    deck = Presentation(DECK)

    # 1. Слайд «Спасибо за внимание» переносится после списка источников.
    slide_ids = deck.slides._sldIdLst
    items = list(slide_ids)
    thanks = items[18]
    slide_ids.remove(thanks)
    slide_ids.append(thanks)

    # 2. Подписи к скриншотам актуальности: без ссылок и стрелок.
    set_caption(shape_by_name(deck.slides[2], "TextBox 4"),
                "OpenAI · Understanding prompt injections · 2025")
    set_caption(
        shape_by_name(deck.slides[3], "TextBox 4"),
        "Anthropic · Mitigating prompt injection in browser use · 24.11.2025",
    )
    set_caption(
        shape_by_name(deck.slides[4], "TextBox 4"),
        "«Лаборатория Касперского» · 06.10.2026",
    )

    # 3. Слайд 5: вместо текстовой ссылки на продукт ставится снимок страницы.
    slide5 = deck.slides[4]
    for name in ("Rectangle 5", "TextBox 6", "TextBox 7"):
        remove_shape(shape_by_name(slide5, name))
    slide5.shapes.add_picture(
        str(SHOTS / "kaspersky_product_crop.png"),
        Inches(0.71),
        Inches(4.72),
        width=Inches(7.44),
        height=Inches(2.21),
    )
    caption = slide5.shapes.add_textbox(Inches(0.72), Inches(6.96), Inches(7.35), Inches(0.27))
    caption.name = "Подпись страницы продукта"
    set_caption(
        caption,
        "Kaspersky AI Firewall · официальная страница продукта",
        size=14,
        color=SOURCE,
    )

    # 4. Слайд 6: снимок новости вместо текстового пересказа и ссылки.
    slide6 = deck.slides[5]
    old = shape_by_name(slide6, "Скриншот публикации")
    left, top, width = old.left, old.top, old.width
    remove_shape(old)
    picture = slide6.shapes.add_picture(
        str(SHOTS / "solar_news_1600x560.png"),
        left,
        top,
        width=width,
        height=int(width * 560 / 1600),
    )
    picture.name = "Скриншот публикации"
    remove_shape(shape_by_name(slide6, "TextBox 4"))
    set_caption(
        shape_by_name(slide6, "Источник"),
        "ГК «Солар» · 28.10.2026 · официальная публикация",
        size=12,
        color=SOURCE,
    )

    deck.save(DECK)
    print("saved", DECK)


if __name__ == "__main__":
    main()
