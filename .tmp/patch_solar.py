"""Подгонка слайда Solar: снимок без нижней пустой полосы и карточки ниже него."""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma")
DECK = ROOT / "report" / "НИР_презентация_переработанная.pptx"
SHOT = ROOT / ".tmp" / "obscura" / "solar_news_1600x560.png"
CROP = ROOT / ".tmp" / "obscura" / "solar_news_1600x475.png"

Image.open(SHOT).crop((0, 0, 1600, 475)).save(CROP)

deck = Presentation(DECK)
slide = deck.slides[5]

old = None
for shape in slide.shapes:
    if shape.name == "Скриншот публикации":
        old = shape
        break
if old is None:
    raise SystemExit("не найден снимок публикации")

left, top, width = old.left, old.top, old.width
old._element.getparent().remove(old._element)
picture = slide.shapes.add_picture(
    str(CROP), left, top, width=width, height=int(width * 475 / 1600),
)
picture.name = "Скриншот публикации"

for shape in slide.shapes:
    if shape.top == Inches(5.92):
        shape.top = Inches(5.75)
        shape.height = Inches(0.5)
    if shape.name == "Источник":
        shape.top = Inches(6.35)

deck.save(DECK)
print("saved", DECK)
