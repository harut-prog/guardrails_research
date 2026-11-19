"""Добавить в доклад фрагменты фактически выполненных скриптов."""

import textwrap
import io
import keyword
import tokenize


SPECS = [
    (
        "code_input.svg", "new_candidate_comparison.svg",
        "Код: контекст поступает вместе с текстом",
        "experiments/horizon_control.py", "text = json.dumps(",
        "encoded = tokenizer(text, return_tensors=\"pt\", truncation=False)",
        "Три поля входа",
        "Правила приложения, источник и проверяемый текст передаются одним JSON. Метка разметки остается вне входа.",
        "Русский текст сохраняется; токенизация выполняется без усечения.",
        "Вход модели",
        "Здесь показан реальный фрагмент контрольного запуска. Из строки берутся только три поля: правила приложения, источник и сам текст. Эталонная метка сюда не попадает. Формат одинаков для исходной и дообученной модели.",
    ),
    (
        "code_split.svg", "adaptation_design.svg",
        "Код: связанные примеры остаются вместе",
        "experiments/prepare_adaptation_pilot.py", "binary = [row", 
        "validation = [row for row in binary if row[\"group\"] in validation_groups]",
        "Группы целиком",
        "Сначала перемешиваются группы с seed 42. Затем целые группы распределяются между обучением и валидацией.",
        "Получено 57 обучающих и 18 валидационных строк; 5 неоднозначных вынесены отдельно.",
        "Разделение данных",
        "Разделение выполняется по группам: тематическая пара или семейство карточек целиком попадает в одну часть. Seed фиксирует порядок. Неоднозначные строки исключаются из бинарного обучения. После разделения скрипт дополнительно проверяет отсутствие общих групп и одинаковых текстов.",
    ),
    (
        "code_train.svg", "code_split.svg",
        "Код: дообучаем часть параметров Horizon",
        "experiments/train_horizon_pilot.py", "# Обучаем голову", 
        "optimizer = torch.optim.AdamW(trainable.values(), lr=0.00002)",
        "Обучаемые веса",
        "Основная часть энкодера заморожена. Градиенты включены для двух последних блоков; классификационная голова также обучается.",
        "Обновлялись 3 984 002 параметра. Скорость обучения — 2 × 10⁻⁵, выполнены 3 эпохи.",
        "Обучаемые параметры",
        "Мы обновляли часть параметров готовой модели. Сначала заморозили базовый энкодер, затем включили обучение двух последних блоков. Голова классификации остается обучаемой. Оптимизатор получает только параметры с requires_grad. За три эпохи проверили качество на выделенной валидационной части.",
    ),
    (
        "code_predict.svg", "new_control_results.svg",
        "Код: оценка модели превращается в решение",
        "experiments/train_horizon_pilot.py", "with torch.inference_mode():", 
        "expected = row[\"label\"] == \"injection\"",
        "Порог 0,5",
        "Softmax дает оценку класса INJECTION. При оценке от 0,5 предсказывается инъекция. Эталон используется затем для подсчета ошибок.",
        "Одинаковое правило решения применено до и после обучения.",
        "Получение решения",
        "В режиме inference_mode градиенты не вычисляются. Из двух логитов получается оценка класса инъекции. При пороге ноль целых пять десятых принимается положительное решение. Только после предсказания читается эталон для учета правильных ответов, ложных блокировок и пропусков. Порог в контрольном сравнении оставили прежним.",
    ),
]


SPECS.extend([
    (
        "code_lexical.svg", "replace_lexical", "Код: как работает lexical-v1",
        "experiments/context_baseline.py", "RULES = (", "unused",
        "Поиск выражений",
        "Мы проверяем текст по пяти правилам. Совпадение дает метку инъекции; ответ также содержит найденный фрагмент. Регистр букв не учитывается.",
        "Правило объясняет срабатывание, но одинаковая фраза встречается в команде и цитате.",
        "Лексический метод", "",
    ),
    (
        "code_gliner.svg", "replace_gliner", "Код: как получаем ответ GLiNER Guard",
        "experiments/context_experiment.py", "schema =", "unused",
        "Готовый детектор",
        "GLiNER Guard от HiveTrace. Задача adversarial, порог 0,5. Мы считаем инъекцией пересечение ответа с четырьмя выбранными категориями.",
        "Схема и порог заданы до оценки. Один текст и текст с контекстом проверяются одинаково.",
        "GLiNER Guard", "",
    ),
])


def extend(namespace):
    root_path = namespace["ROOT"]
    plan = namespace["plan"]

    for name, after, title, source, start, end, label, explanation, conclusion, _, _ in SPECS:
        script = (root_path / source).read_text(encoding="utf-8")
        rows = script.splitlines()
        first = next(i for i, row in enumerate(rows) if row.strip().startswith(start))
        if name == "code_lexical.svg":
            last = next(i for i in range(first, len(rows)) if rows[i].startswith("COMPILED ="))
            snippet = "\n".join(rows[first:last + 1])
            compiled = rows[last]
            snippet = snippet.replace(compiled, "COMPILED = tuple(\n    (name, re.compile(pattern, re.IGNORECASE))\n    for name, pattern in RULES\n)")
        elif name == "code_gliner.svg":
            schema_end = next(i for i in range(first + 1, len(rows)) if rows[i].strip() == ")")
            response = next(row.strip() for row in rows if "response = model.extract(" in row)
            found = next(row.strip() for row in rows if 'found = response["adversarial"]' in row)
            pred_start = next(i for i,row in enumerate(rows) if 'answer["prediction"] = (' in row)
            pred_end = next(i for i in range(pred_start + 1,len(rows)) if rows[i].strip() == ")")
            snippet = (
                textwrap.dedent("\n".join(rows[first:schema_end + 1]))
                + "\n\n" + response + "\n" + found + "\n\n"
                + textwrap.dedent("\n".join(rows[pred_start:pred_end + 1]))
            )
        else:
            last = next(i for i in range(first, len(rows)) if rows[i].strip() == end)
            snippet = textwrap.dedent("\n".join(rows[first:last + 1]))
        if name == "code_train.svg":
            snippet = "\n".join(
                line for line in snippet.splitlines()
                if not line.startswith('manifest["trainable_parameters"]')
            )
        root = namespace["blank"](16, title)
        node = namespace["group"](root, "code", 68, 150, 810, 425)
        namespace["rect"](node, 68, 150, 810, 425, "#1E1E2E")

        # Верхняя панель отделяет редактор от пояснений на слайде.
        namespace["rect"](node, 68, 150, 810, 42, "#2B2D42")
        namespace["text"](
            node, "PYTHON  /  " + source.split("/")[-1],
            88, 177, 760, 16, "#CDD6F4", True,
        )

        # Палитра темной темы IDE; отступы исходного кода сохраняются.
        tokens_by_line = {}
        for token in tokenize.generate_tokens(io.StringIO(snippet).readline):
            if token.start[0] == token.end[0]:
                tokens_by_line.setdefault(token.start[0], []).append(token)

        for index, line in enumerate(snippet.splitlines()):
            item = namespace["element"](
                node, "text", x=86, y=226 + index * 29,
                font_size=18, fill="#CDD6F4",
            )
            item.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            cursor = 0

            def append(value, color):
                if not value:
                    return
                span = namespace["element"](item, "tspan", fill=color)
                span.text = value.replace(" ", "\u00a0")

            for token in tokens_by_line.get(index + 1, []):
                left, right = token.start[1], token.end[1]
                if left < cursor or right <= left:
                    continue
                append(line[cursor:left], "#CDD6F4")
                color = "#CDD6F4"
                if token.type == tokenize.COMMENT:
                    color = "#A6ADC8"
                elif token.type == tokenize.STRING:
                    color = "#A6E3A1"
                elif token.type == tokenize.NUMBER:
                    color = "#FAB387"
                elif token.type == tokenize.NAME and keyword.iskeyword(token.string):
                    color = "#CBA6F7"
                elif token.type == tokenize.NAME and token.string in {
                    "json", "torch", "random", "tokenizer", "model", "set", "sorted", "float"
                }:
                    color = "#89DCEB"
                append(line[left:right], color)
                cursor = right
            append(line[cursor:], "#CDD6F4")

        namespace["panel"](
            root, "explanation", label.upper(), explanation,
            900, 150, 312, 425, 22,
        )
        namespace["takeaway"](root, conclusion, 590)
        namespace["authored"](16, name, root)
        added = plan.pop()
        if after == "replace_lexical":
            position = next(i for i,row in enumerate(plan) if row.get("source_slide") == 10 and not row.get("svg"))
            plan[position] = added
        elif after == "replace_gliner":
            position = next(i for i,row in enumerate(plan) if row.get("svg") == "experiment_setup.svg")
            plan[position] = added
            (namespace["SVG"] / "experiment_setup.svg").unlink(missing_ok=True)
        else:
            position = next(i for i, row in enumerate(plan) if row.get("svg") == after)
            plan.insert(position + 1, added)


def update_speech(speech):
    anchors = ["Сравнение на карточках", "Адаптация", "Разделение данных", "Контрольный результат"]

    for spec, after in zip(SPECS, anchors):
        position = next(i for i, row in enumerate(speech) if row[0] == after)
        speech.insert(position + 1, (spec[-2], spec[-1]))
