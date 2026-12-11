"""Слайды архитектуры: схема энкодера слева, пояснения справа."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\deck-actuality")
DECK = ROOT / "report" / "НИР_презентация_переработанная.pptx"
SCHEMES = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma\report\assets\schemes")

NAVY = RGBColor(0x13, 0x27, 0x44)
BLUE = RGBColor(0x00, 0x54, 0xA9)
LIGHT = RGBColor(0xF2, 0xF6, 0xFA)


def shape_by_name(slide, name):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    raise KeyError(name)


def remove_shape(shape):
    shape._element.getparent().remove(shape._element)


def set_subtitle(slide, text):
    shape = shape_by_name(slide, "TextBox 2")
    shape.width = Inches(7.75)
    paragraph = shape.text_frame.paragraphs[0]
    first = paragraph.runs[0]
    first.text = text
    for run in paragraph.runs[1:]:
        run._r.getparent().remove(run._r)
    first.font.name = "Arial"
    first.font.size = Pt(18)


def add_panel(slide, left, top, width, height, heading, bullets):
    panel = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    panel.fill.solid()
    panel.fill.fore_color.rgb = LIGHT
    panel.line.fill.background()
    panel.shadow.inherit = False

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.05), height)
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()
    accent.shadow.inherit = False

    textbox = slide.shapes.add_textbox(
        left + Inches(0.28), top + Inches(0.22),
        width - Inches(0.45), height - Inches(0.35),
    )
    frame = textbox.text_frame
    frame.word_wrap = True
    frame.clear()

    first = frame.paragraphs[0]
    first.alignment = PP_ALIGN.LEFT
    first.space_after = Pt(12)
    run = first.add_run()
    run.text = heading
    run.font.name = "Arial"
    run.font.size = Pt(18)
    run.font.bold = True
    run.font.color.rgb = BLUE

    for item in bullets:
        paragraph = frame.add_paragraph()
        paragraph.alignment = PP_ALIGN.LEFT
        paragraph.space_after = Pt(8)
        run = paragraph.add_run()
        run.text = "— " + item
        run.font.name = "Arial"
        run.font.size = Pt(15)
        run.font.color.rgb = NAVY

    return textbox


def rebuild_horizon(deck):
    slide = deck.slides[8]
    set_subtitle(slide, "Двунаправленный энкодер, 22 блока")
    for name in (
        "Rectangle 3", "TextBox 4", "TextBox 5",
        "Rectangle 6", "TextBox 7", "TextBox 8",
        "Rectangle 9", "TextBox 10", "TextBox 11",
        "Rectangle 12", "TextBox 13", "TextBox 14",
    ):
        remove_shape(shape_by_name(slide, name))

    slide.shapes.add_picture(
        str(SCHEMES / "horizon_encoder_ru.png"),
        Inches(0.45), Inches(2.02),
        width=Inches(7.85),
    )
    add_panel(
        slide, Inches(8.55), Inches(1.55), Inches(4.25), Inches(3.75),
        "Что важно",
        [
            "Вход объединяет внешний текст и доверенную задачу",
            "22 блока, скрытая размерность 384",
            "Усреднение по токенам с маской",
            "Два логита и функция softmax",
            "Дообучение затрагивает 2,83 % параметров",
        ],
    )


def rebuild_wolf(deck):
    slide = deck.slides[13]
    set_subtitle(slide, "Детектор на основе mmBERT-small")
    for name in (
        "Rectangle 3", "TextBox 4", "TextBox 5",
        "Rectangle 6", "TextBox 7", "TextBox 8",
        "Rectangle 9", "TextBox 10", "TextBox 11",
        "Rectangle 12", "TextBox 13", "TextBox 14",
    ):
        remove_shape(shape_by_name(slide, name))

    slide.shapes.add_picture(
        str(SCHEMES / "wolf_encoder_ru.png"),
        Inches(0.45), Inches(2.05),
        width=Inches(8.15),
    )
    add_panel(
        slide, Inches(8.85), Inches(1.55), Inches(3.95), Inches(3.65),
        "Что важно",
        [
            "На входе только внешний текст",
            "Компактный энкодер mmBERT-small",
            "Голова выдает два класса",
            "Рабочий порог равен 0,5",
            "Отдельные веса и другая архитектура",
        ],
    )


def rebuild_solar(deck):
    """Три коротких вывода под снимком новости заполняют нижнюю часть слайда."""
    slide = deck.slides[5]
    chips = (
        "Проверка запросов, ответов и материалов",
        "Маскирование конфиденциальных данных",
        "Блокировка вредоносных инструкций",
    )
    for index, text in enumerate(chips):
        left = Inches(0.55 + index * 4.12)
        chip = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(5.92), Inches(3.9), Inches(0.48),
        )
        chip.fill.solid()
        chip.fill.fore_color.rgb = RGBColor(0xE8, 0xF0, 0xF8)
        chip.line.fill.background()
        chip.shadow.inherit = False
        frame = chip.text_frame
        frame.word_wrap = True
        frame.margin_left = Inches(0.08)
        frame.margin_right = Inches(0.08)
        frame.clear()
        paragraph = frame.paragraphs[0]
        paragraph.alignment = PP_ALIGN.CENTER
        run = paragraph.add_run()
        run.text = text
        run.font.name = "Arial"
        run.font.size = Pt(13)
        run.font.color.rgb = NAVY

    caption = shape_by_name(slide, "Источник")
    caption.top = Inches(6.58)


def main():
    deck = Presentation(DECK)
    rebuild_horizon(deck)
    rebuild_wolf(deck)
    rebuild_solar(deck)
    deck.save(DECK)
    print("saved", DECK)


if __name__ == "__main__":
    main()
