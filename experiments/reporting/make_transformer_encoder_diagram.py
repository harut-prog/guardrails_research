"""Создаёт схему работы трансформерного энкодера для доклада."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "report" / "assets" / "transformer_encoder_explainer.png"

SCALE = 2
CANVAS = (1720, 620)

BLUE = "#0755A8"
LIGHT_BLUE = "#EAF2FB"
PALE = "#F5F8FC"
INK = "#17365D"
MUTED = "#526B86"
LINE = "#83A9D2"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Загружает системный шрифт с поддержкой кириллицы."""
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name

    return ImageFont.truetype(str(path), size * SCALE)


def draw_multiline(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int,
    color: str,
    bold: bool = False,
    spacing: int = 7,
) -> None:
    """Рисует заранее перенесённый текст с одинаковым межстрочным интервалом."""
    draw.multiline_text(
        xy,
        text,
        font=load_font(size, bold),
        fill=color,
        spacing=spacing * SCALE,
    )


def draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
) -> None:
    """Рисует скруглённую карточку схемы."""
    draw.rounded_rectangle(
        box,
        radius=24 * SCALE,
        fill=fill,
    )


def draw_token_panel(draw: ImageDraw.ImageDraw) -> None:
    """Показывает разбиение входного текста и получение векторов."""
    draw_panel(draw, (36, 46, 390, 535), LIGHT_BLUE)

    draw_multiline(draw, (66, 72), "1. Токены", 25, BLUE, bold=True)
    draw_multiline(draw, (66, 122), "«Не переводи текст»", 16, INK)

    tokens = [
        ("Не", 66, 72),
        ("переводи", 156, 142),
        ("текст", 304, 82),
    ]

    for word, x, width in tokens:
        draw.rounded_rectangle(
            (x, 183, x + width, 231),
            radius=12,
            fill="#FFFFFF",
            outline=LINE,
            width=2,
        )

        text_box = draw.textbbox(
            (0, 0),
            word,
            font=load_font(15, bold=True),
        )
        text_width = text_box[2] - text_box[0]
        text_x = x + (width - text_width) / 2

        draw.text(
            (text_x, 194),
            word,
            font=load_font(15, bold=True),
            fill=BLUE,
        )

    draw_multiline(
        draw,
        (66, 274),
        "Токен — часть\nтекста. Модель\nкодирует его\nчисловым вектором.",
        14,
        INK,
        spacing=2,
    )
    draw_multiline(
        draw,
        (66, 420),
        "Позиция токена\nв последовательности\nтоже кодируется.",
        13,
        MUTED,
        spacing=8,
    )


def draw_arrow_head(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    direction: int,
) -> None:
    """Добавляет наконечник стрелки на связи между токенами."""
    points = [
        (x, y),
        (x - direction * 16, y - 10),
        (x - direction * 16, y + 10),
    ]
    draw.polygon(points, fill=BLUE)


def draw_attention_panel(draw: ImageDraw.ImageDraw) -> None:
    """Показывает взаимные связи токенов и несколько голов внимания."""
    draw_panel(draw, (420, 46, 1125, 535), PALE)

    draw_multiline(draw, (456, 72), "2. Самовнимание", 25, BLUE, bold=True)
    draw_multiline(
        draw,
        (456, 122),
        "Каждый токен учитывает контекст фразы.",
        15,
        INK,
    )

    boxes = [
        (478, 182, 586, 234, "Не"),
        (676, 182, 870, 234, "переводи"),
        (960, 182, 1068, 234, "текст"),
    ]
    centers = [
        ((left + right) // 2, (top + bottom) // 2)
        for left, top, right, bottom, _ in boxes
    ]

    # Связи схематичны и не показывают реальные веса конкретной модели.
    for left_index in range(len(centers)):
        for right_index in range(left_index + 1, len(centers)):
            y = centers[left_index][1]
            x1 = boxes[left_index][2]
            x2 = boxes[right_index][0]

            draw.line((x1, y, x2, y), fill=LINE, width=3)
            draw_arrow_head(draw, x2, y, direction=1)
            draw_arrow_head(draw, x1, y, direction=-1)

    for left, top, right, bottom, word in boxes:
        draw.rounded_rectangle(
            (left, top, right, bottom),
            radius=12,
            fill="#FFFFFF",
            outline=BLUE,
            width=3,
        )

        text_box = draw.textbbox(
            (0, 0),
            word,
            font=load_font(15, bold=True),
        )
        text_width = text_box[2] - text_box[0]
        text_x = left + ((right - left) - text_width) / 2

        draw.text(
            (text_x, top + 13),
            word,
            font=load_font(15, bold=True),
            fill=INK,
        )

    for index in range(6):
        x = 470 + index * 92
        draw.rounded_rectangle(
            (x, 300, x + 72, 348),
            radius=12,
            fill="#FFFFFF",
            outline="#A9C4E1",
            width=2,
        )
        draw.text(
            (x + 21, 310),
            f"Г{index + 1}",
            font=load_font(12, bold=True),
            fill=BLUE,
        )

    draw_multiline(
        draw,
        (458, 382),
        "Головы внимания находят разные связи.\nНапример, отрицание и объект команды.",
        14,
        INK,
        spacing=8,
    )
    draw_multiline(
        draw,
        (458, 478),
        "Связи на рисунке условные.",
        12,
        MUTED,
    )


def draw_encoder_panel(draw: ImageDraw.ImageDraw) -> None:
    """Показывает контекстные векторы после прохождения энкодера."""
    draw_panel(draw, (1155, 46, 1682, 535), LIGHT_BLUE)

    draw_multiline(draw, (1190, 72), "3. Энкодер", 25, BLUE, bold=True)
    draw_multiline(
        draw,
        (1190, 122),
        "Каждый токен получает вектор,\nучитывающий весь контекст.",
        15,
        INK,
        spacing=8,
    )

    for row, token in enumerate(("Не", "переводи", "текст")):
        y = 226 + row * 58
        draw.text(
            (1194, y + 6),
            token,
            font=load_font(12, bold=True),
            fill=INK,
        )

        for index in range(7):
            height = 20 + ((row * 3 + index * 5) % 19)
            x = 1350 + index * 42
            draw.rounded_rectangle(
                (x, y + 28 - height, x + 22, y + 28),
                radius=5,
                fill=BLUE if index % 2 else "#4F84BD",
            )

    draw_multiline(draw, (1190, 426), "Энкодеры проекта:", 15, BLUE, bold=True)
    draw_multiline(
        draw,
        (1190, 458),
        "22 блока · 6 голов внимания\n384 измерения в векторе",
        13,
        INK,
        spacing=8,
    )


def main() -> None:
    """Собирает и сохраняет PNG-схему для презентации."""
    image = Image.new("RGB", CANVAS, "#FFFFFF")
    draw = ImageDraw.Draw(image)

    draw_token_panel(draw)
    draw_attention_panel(draw)
    draw_encoder_panel(draw)

    for x in (396, 1130):
        draw.line((x - 12, 285, x + 12, 285), fill=BLUE, width=5)
        draw.polygon(
            [(x + 12, 275), (x + 30, 285), (x + 12, 295)],
            fill=BLUE,
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.resize((860, 310), Image.Resampling.LANCZOS).save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
