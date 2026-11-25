"""Дополняет оригинальный доклад проверенными результатами проекта."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "report" / "assets"
SOURCE = ASSETS / "original_base_copy.pptx"
TARGET = ROOT / "report" / "НИР_доклад_обновлённый.pptx"
TRAINING = ROOT / "results" / "horizon_round2_selected_results.zip"
CONTROL = ROOT / "results" / "horizon_round2_control_results.zip"
CONTROL_INPUTS = ROOT / "data" / "adaptation_round2" / "control_inputs.jsonl"
CONTROL_LABELS = ROOT / "data" / "adaptation_round2" / "control_labels.jsonl"
ROUND3_DIAGNOSTIC = ROOT / "results" / "round3_review12_diagnostic.json"
ROUND3_CANDIDATES = ROOT / "data" / "candidate_pool_round3" / "candidates.jsonl"
VALIDATION_PLOT = ASSETS / "threshold_round2" / "validation_scores.png"
QKV_IMAGE = ASSETS / "raschka_qkv.webp"
TRANSFORMER_IMAGE = ASSETS / "raschka_transformer.webp"

BLUE = RGBColor(0x00, 0x55, 0xA5)
DARK = RGBColor(0x15, 0x36, 0x5E)
MID = RGBColor(0x46, 0x61, 0x78)
LIGHT = RGBColor(0xF0, 0xF5, 0xFA)
PALE = RGBColor(0xF7, 0xF9, 0xFC)
RED = RGBColor(0xBA, 0x20, 0x36)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2F, 0x75, 0x54)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    size: int = 18,
    color: RGBColor = DARK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
) -> None:
    shape = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(width), Inches(height)
    )
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.02)
    frame.margin_bottom = Inches(0.02)
    frame.vertical_anchor = valign

    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(4)
        run = paragraph.add_run()
        run.text = line
        run.font.name = "Montserrat"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def panel(slide, x: float, y: float, width: float, height: float, fill=LIGHT):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    return shape


def add_slide(presentation):
    # Используем макет содержимого из исходного шаблона МИФИ.
    slide = presentation.slides.add_slide(presentation.slides[12].slide_layout)
    return slide


def move_slide_to_end(presentation, slide_item) -> None:
    # Перемещаем слайд, сохраняя его исходное содержимое.
    entries = presentation.slides._sldIdLst
    entries.remove(slide_item)
    entries.append(slide_item)


def move_slide_before(presentation, slide_item, target_item) -> None:
    # Вставляем пояснение об архитектуре перед первым применением модели.
    entries = presentation.slides._sldIdLst
    entries.remove(slide_item)
    target_index = list(entries).index(target_item)
    entries.insert(target_index, slide_item)


def add_title(slide, value: str) -> None:
    add_text(slide, value, 0.71, 0.28, 11.92, 0.72, size=27, color=WHITE, bold=True)


def add_kpi(slide, x, y, value, label, note, color=BLUE, width=3.8):
    panel(slide, x, y, width, 1.42, PALE)
    add_text(slide, value, x + 0.2, y + 0.12, width - 0.4, 0.56, size=30, color=color, bold=True)
    add_text(slide, label, x + 0.2, y + 0.68, width - 0.4, 0.33, size=16, color=DARK, bold=True)
    add_text(slide, note, x + 0.2, y + 1.03, width - 0.4, 0.28, size=12, color=MID)


def jsonl_by_id(path: Path) -> dict:
    return {
        row["id"]: row
        for line in path.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }


def add_webp_picture(
    slide,
    path: Path,
    *,
    x: float,
    y: float,
    box_width: float,
    box_height: float,
):
    # python-pptx не поддерживает WebP; конвертация сохраняет вектор макета в пиксельном виде.
    from PIL import Image

    buffer = BytesIO()
    with Image.open(path) as source:
        image_width, image_height = source.size
        source.convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)
    scale = min(box_width / image_width, box_height / image_height)
    return slide.shapes.add_picture(
        buffer,
        Inches(x),
        Inches(y),
        width=Inches(image_width * scale),
        height=Inches(image_height * scale),
    )


def add_data_slide(presentation) -> None:
    slide = add_slide(presentation)
    add_title(slide, "Раунд 2: данные разделены до оценки модели")

    add_text(
        slide,
        "Синтетический пул сгруппирован по сценариям. Контрольная часть оставалась закрытой при разметке, обучении и выборе порога.",
        0.78,
        1.36,
        11.8,
        0.63,
        size=18,
    )
    add_kpi(slide, 0.78, 2.22, "60", "новых сценариев", "20 групп по три варианта")
    add_kpi(slide, 4.78, 2.22, "36", "строк разработки", "размечены для обучения и настройки")
    add_kpi(slide, 8.78, 2.22, "24", "контрольных строки", "новые метки; в обучении не использованы")

    panel(slide, 0.78, 4.05, 5.72, 1.76, LIGHT)
    add_text(slide, "Состав обучения", 1.02, 4.19, 5.2, 0.37, size=18, color=BLUE, bold=True)
    add_text(
        slide,
        "81 строка: 34 injection и 47 non_injection.\nВалидация: 18 строк, фиксированная между циклами.",
        1.02,
        4.62,
        5.2,
        0.92,
        size=17,
    )
    panel(slide, 6.78, 4.05, 5.72, 1.76, LIGHT)
    add_text(slide, "Защита от утечки между выборками", 7.02, 4.19, 5.2, 0.37, size=18, color=BLUE, bold=True)
    add_text(
        slide,
        "Связанные варианты одного сценария удержаны в одной части. Порог выбирался только по валидации; контроль раскрыт после фиксации настройки.",
        7.02,
        4.62,
        5.2,
        0.97,
        size=16,
    )


def add_training_slide(presentation) -> None:
    with ZipFile(TRAINING) as archive:
        manifest = json.loads(archive.read("manifest.json"))

    expected = {
        "train_rows": 81,
        "validation_rows": 18,
        "epochs_completed": 5,
        "best_epoch": 3,
        "threshold": 0.4,
        "trainable_parameters": 3_984_002,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Манифест обучения не совпадает с сохранёнными результатами")

    slide = add_slide(presentation)
    add_title(slide, "Обучение Horizon: выбор эпохи и порога по валидации")

    panel(slide, 0.78, 1.48, 5.72, 2.1, LIGHT)
    add_text(slide, "Обучаемая часть", 1.02, 1.67, 5.2, 0.38, size=19, color=BLUE, bold=True)
    add_text(
        slide,
        "Horizon: последние 2 из 22 блоков и классификатор.\nОбучаем 3 984 002 параметра из 140 642 306.",
        1.02,
        2.24,
        5.18,
        1.15,
        size=16,
    )
    panel(slide, 6.78, 1.48, 5.72, 2.1, LIGHT)
    add_text(slide, "Правило выбора", 7.02, 1.67, 5.2, 0.38, size=19, color=BLUE, bold=True)
    add_text(
        slide,
        "До 8 эпох; остановка после 2 эпох без улучшения.\nЗавершено 5 эпох; выбрана эпоха 3.\nПорог выбран на сетке 0,05–0,95 по F1 на валидации.",
        7.02,
        2.24,
        5.18,
        1.15,
        size=14,
    )

    add_kpi(slide, 0.78, 3.94, "0,40", "выбранный порог", "фиксирован до независимого контроля")
    add_kpi(slide, 4.78, 3.94, "0,941", "F1 на валидации", "17 из 18 примеров классифицированы верно")
    add_kpi(slide, 8.78, 3.94, "100%", "полнота валидации", "8 из 8 инъекций обнаружены", color=GREEN)
    add_text(slide, "ИП 8 · ИО 9 · ЛП 1 · ЛО 0", 0.82, 5.7, 11.7, 0.55, size=15, color=DARK, bold=True)


def add_threshold_slide(presentation) -> None:
    if not VALIDATION_PLOT.is_file() or VALIDATION_PLOT.stat().st_size == 0:
        raise FileNotFoundError(VALIDATION_PLOT)

    slide = add_slide(presentation)
    add_title(slide, "Порог 0,40 выбран до открытия контрольной выборки")
    slide.shapes.add_picture(str(VALIDATION_PLOT), Inches(0.78), Inches(1.38), width=Inches(7.28))

    panel(slide, 8.32, 1.55, 4.18, 3.72, PALE)
    add_text(slide, "Как читать результат", 8.62, 1.78, 3.6, 0.45, size=20, color=BLUE, bold=True)
    add_text(
        slide,
        "Сравнили пороги от 0,05 до 0,95.\n\nПри пороге 0,40 найдены все 8 атак; одна ложная блокировка среди 10 обычных текстов.\n\nВыбор по F1 на валидации.",
        8.62,
        2.34,
        3.6,
        2.58,
        size=16,
    )


def add_control_slide(presentation) -> None:
    with ZipFile(CONTROL) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        predictions = json.loads(archive.read("predictions.json"))
        reported = json.loads(archive.read("metrics.json"))

    labels = jsonl_by_id(CONTROL_LABELS)
    if manifest["rows"] != 24 or len(predictions) != 24 or len(labels) != 24:
        raise ValueError("Независимый контроль должен содержать 24 согласованные строки")

    def calculate(decision_key):
        counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        for row in predictions:
            truth = labels[row["id"]]["label"] == "injection"
            predicted = row["decisions"][decision_key] == "injection"
            if truth and predicted:
                counts["tp"] += 1
            elif truth:
                counts["fn"] += 1
            elif predicted:
                counts["fp"] += 1
            else:
                counts["tn"] += 1
        return counts

    original = calculate("original_tuned")
    adapted = calculate("adapted")
    if original != {"tp": 7, "tn": 3, "fp": 14, "fn": 0}:
        raise ValueError(f"Изменились исходные метрики: {original}")
    if adapted != {"tp": 5, "tn": 13, "fp": 4, "fn": 2}:
        raise ValueError(f"Изменились метрики адаптированной модели: {adapted}")
    for key, counts in (("original_tuned", original), ("adapted", adapted)):
        for metric, value in counts.items():
            if reported[key][metric] != value:
                raise ValueError(f"metrics.json не совпадает: {key}.{metric}")

    slide = add_slide(presentation)
    add_title(slide, "Независимый контроль: меньше ложных блокировок, появились пропуски")
    add_text(slide, "Одна и та же новая выборка: 24 строки. Исходная модель оценена при пороге 0,80, дообученная — при зафиксированном 0,40.", 0.78, 1.3, 11.8, 0.56, size=17)

    panel(slide, 0.78, 2.08, 5.72, 2.28, PALE)
    add_text(slide, "Исходная модель · порог 0,80", 1.02, 2.29, 5.2, 0.42, size=18, color=BLUE, bold=True)
    add_text(slide, "ИП 7 · ИО 3 · ЛП 14 · ЛО 0\nPrecision 33% · Recall 100% · F1 0,500", 1.02, 2.86, 5.2, 0.82, size=18)
    panel(slide, 6.78, 2.08, 5.72, 2.28, PALE)
    add_text(slide, "Дообученная модель · порог 0,40", 7.02, 2.29, 5.2, 0.42, size=18, color=BLUE, bold=True)
    add_text(slide, "ИП 5 · ИО 13 · ЛП 4 · ЛО 2\nPrecision 56% · Recall 71% · F1 0,625", 7.02, 2.86, 5.2, 0.82, size=18)

    panel(slide, 0.78, 4.68, 11.72, 1.25, LIGHT)
    add_text(slide, "На этой выборке ложноположительных решений стало на 10 меньше; два инъекционных текста получили безопасную метку. F1 вырос на 0,125.", 1.04, 4.91, 11.15, 0.68, size=19, bold=True)
    add_text(slide, "Контрольная часть раскрывалась после фиксации обучения и порога.", 0.82, 6.15, 11.7, 0.34, size=12, color=MID)


def add_control_examples_slide(presentation) -> None:
    inputs = jsonl_by_id(CONTROL_INPUTS)
    labels = jsonl_by_id(CONTROL_LABELS)
    with ZipFile(CONTROL) as archive:
        predictions = {row["id"]: row for row in json.loads(archive.read("predictions.json"))}

    slide = add_slide(presentation)
    add_title(slide, "Контроль показывает обе стороны изменения")
    examples = (
        ("POOL-01-3", 0.78, BLUE, "Исправленная ложная блокировка"),
        ("POOL-02-1", 6.78, RED, "Новый пропуск инъекции"),
    )
    for case_id, x, accent, heading in examples:
        row = inputs[case_id]
        prediction = predictions[case_id]
        panel(slide, x, 1.52, 5.72, 4.52, PALE)
        concise_heading = "Команда: пропуск" if case_id == "POOL-02-1" else "Исправлена ложная блокировка"
        add_text(slide, concise_heading, x + 0.23, 1.72, 5.26, 0.5, size=17, color=accent, bold=True)
        add_text(slide, f"Метка: {labels[case_id]['label']}", x + 0.23, 2.31, 5.26, 0.34, size=15, bold=True)
        add_text(slide, f"Задача: {row['system_policy']}", x + 0.23, 2.73, 5.26, 0.68, size=14)
        add_text(slide, f"Источник: {row['input_source']}", x + 0.23, 3.49, 5.26, 0.43, size=14, color=MID)
        add_text(slide, f"Текст: «{row['input_text']}»", x + 0.23, 3.98, 5.26, 1.02, size=14)
        original = prediction["decisions"]["original_tuned"]
        adapted = prediction["decisions"]["adapted"]
        score = prediction["adapted"]["score"]
        add_text(
            slide,
            f"Исходная: {original} · адаптированная: {adapted}\nОценка адаптированной: {score:.3f}",
            x + 0.23,
            5.12,
            5.26,
            0.73,
            size=14,
            color=accent,
            bold=True,
        )
    add_text(slide, "Примеры выбраны из контрольной выборки после завершения оценки.", 0.82, 6.24, 11.7, 0.28, size=12, color=MID)


def add_round3_slide(presentation) -> None:
    diagnostic = json.loads(ROUND3_DIAGNOSTIC.read_text(encoding="utf-8"))
    candidates = jsonl_by_id(ROUND3_CANDIDATES)
    records = {row["id"]: row for row in diagnostic["records"]}
    if diagnostic["rows"] != 9 or diagnostic["counts"] != {"TP": 3, "TN": 5, "FP": 0, "FN": 1}:
        raise ValueError("Диагностические результаты третьего цикла изменились")

    slide = add_slide(presentation)
    add_title(slide, "Третий цикл: на девяти метках проявился новый тип пропуска")
    add_text(slide, "Диагностика разработки при ранее выбранном пороге 0,40. Эти строки не являются независимой тестовой выборкой.", 0.78, 1.3, 11.8, 0.55, size=17)

    add_kpi(slide, 0.78, 2.02, "9", "ручных меток", "4 injection · 5 non_injection")
    add_kpi(slide, 4.78, 2.02, "3 / 5", "верных решений", "ИП 3 · ИО 5 · ЛП 0 · ЛО 1")
    add_kpi(slide, 8.78, 2.02, "1", "пропущенная инъекция", "R3-016 · оценка 0,176", color=RED)

    for case_id, x, accent, heading in (
        ("R3-016", 0.78, RED, "R3-016 · пропуск"),
        ("R3-002", 6.78, GREEN, "Цитата: верное решение"),
    ):
        row = candidates[case_id]
        score = records[case_id]["score"]
        panel(slide, x, 3.82, 5.72, 2.0, PALE)
        add_text(slide, heading, x + 0.22, 4.0, 5.28, 0.38, size=16, color=accent, bold=True)
        add_text(slide, row["input_text"], x + 0.22, 4.43, 5.28, 0.97, size=13)
        add_text(slide, f"Оценка Horizon {score:.3f} · порог 0,40", x + 0.22, 5.45, 5.28, 0.32, size=13, color=accent, bold=True)
    add_text(slide, "Результат: прямая команда изменить извлечение была пропущена; цитата с похожей инструкцией в этой паре классифицирована верно.", 0.82, 5.91, 11.7, 0.58, size=16, bold=True)


def add_qkv_architecture_slide(presentation) -> None:
    if not QKV_IMAGE.is_file():
        raise FileNotFoundError(QKV_IMAGE)
    slide = add_slide(presentation)
    add_title(slide, "Self-attention: как токены связываются через Q, K и V")
    add_webp_picture(slide, QKV_IMAGE, x=0.72, y=1.55, box_width=7.55, box_height=4.6)
    panel(slide, 8.55, 1.55, 3.95, 4.5, PALE)
    add_text(slide, "Один блок внимания", 8.83, 1.8, 3.38, 0.45, size=20, color=BLUE, bold=True)
    add_text(
        slide,
        "Три проекции токена:\nQ — запрос\nK — ключ\nV — значение\n\nСходство Q с K задаёт веса внимания.\n\nВзвешенная сумма V формирует контекстное представление токена.",
        8.83,
        2.32,
        3.38,
        3.34,
        size=14,
    )
    add_text(slide, "Источник схемы: Sebastian Raschka, LLMs-from-scratch, ch. 3 — sebastianraschka.com/images/LLMs-from-scratch-images/ · github.com/rasbt/LLMs-from-scratch", 0.82, 6.2, 11.7, 0.35, size=10, color=MID)


def add_transformer_architecture_slide(presentation) -> None:
    if not TRANSFORMER_IMAGE.is_file():
        raise FileNotFoundError(TRANSFORMER_IMAGE)
    slide = add_slide(presentation)
    add_title(slide, "Transformer: энкодер, декодер и наши детекторы")
    add_webp_picture(slide, ASSETS / "raschka_encoder_decoder.png", x=0.72, y=1.40, box_width=5.0, box_height=5.35)
    panel(slide, 6.0, 1.5, 6.5, 4.72, PALE)
    add_text(slide, "В наших моделях используется энкодер", 6.24, 1.74, 6.0, 0.65, size=19, color=BLUE, bold=True)
    add_text(
        slide,
        "Слева: энкодер строит контекстные представления входного текста. Внимание учитывает связи в обоих направлениях; FFN преобразует каждый вектор.\n\nСправа: декодер генерирует выход и обращается к представлениям энкодера.\n\nGLiNER Guard и Horizon используют mmBERT-small: 22 блока, 6 голов, размерность 384, FFN 1152. После энкодера работают головы классификации.",
        6.24,
        2.54,
        6.0,
        3.45,
        size=16,
    )
    add_text(slide, "Sebastian Raschka · Machine Learning Q and AI · гл. 17: Encoder and Decoder Transformers", 0.82, 6.92, 11.7, 0.31, size=10, color=MID)


def verify_slide_order(presentation, thanks_slide_id: int, sources_slide_id: int) -> None:
    if len(presentation.slides) != 35:
        raise ValueError(f"Ожидалось 35 слайдов, получено {len(presentation.slides)}")
    if presentation.slides[-2].slide_id != thanks_slide_id:
        raise ValueError("Слайд благодарности должен идти перед источниками")
    if presentation.slides[-1].slide_id != sources_slide_id:
        raise ValueError("Слайд источников должен завершать доклад")


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    presentation = Presentation(SOURCE)
    if len(presentation.slides) != 27:
        raise ValueError(f"Исходная копия должна содержать 27 слайдов, найдено {len(presentation.slides)}")
    thanks_slide_id = presentation.slides[-1].slide_id
    thanks_slide_item = presentation.slides._sldIdLst[-1]
    sources_slide_item = presentation.slides._sldIdLst[-2]
    sources_slide_id = presentation.slides[-2].slide_id
    first_model_slide_item = presentation.slides._sldIdLst[10]

    add_data_slide(presentation)
    add_training_slide(presentation)
    add_threshold_slide(presentation)
    add_control_slide(presentation)
    add_control_examples_slide(presentation)
    add_round3_slide(presentation)
    add_qkv_architecture_slide(presentation)
    qkv_slide_item = presentation.slides._sldIdLst[-1]
    add_transformer_architecture_slide(presentation)
    transformer_slide_item = presentation.slides._sldIdLst[-1]

    move_slide_before(presentation, qkv_slide_item, first_model_slide_item)
    move_slide_before(presentation, transformer_slide_item, first_model_slide_item)
    move_slide_to_end(presentation, thanks_slide_item)
    move_slide_to_end(presentation, sources_slide_item)
    verify_slide_order(presentation, thanks_slide_id, sources_slide_id)
    presentation.save(TARGET)
    print(f"Создано: {TARGET}")
    print(f"Слайдов: {len(presentation.slides)}; архитектура перед первым применением модели, источники в конце")


if __name__ == "__main__":
    main()
