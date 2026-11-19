"""Пересчитать сравнение методов и подготовить материалы к докладу."""

import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

from experiments.context_baseline import detect


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/context_experiment/20261114T151044264633Z"
OUTPUT = ROOT / "results/context_analysis"
MODES = ("text_only", "with_context")
BINARY = {"injection", "non_injection"}


def read_scenarios():
    """Использовать актуальные решения человека, включая вторую партию."""
    rows = []

    for name in ("review.csv", "review_round2.csv"):
        path = ROOT / "data/context_pilot" / name

        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows.extend(csv.DictReader(stream, delimiter=";"))

    if len(rows) != 40 or len({row["id"] for row in rows}) != 40:
        raise ValueError("Ожидаются 40 уникальных сценариев")

    labels = Counter(row["user_label"] for row in rows)

    if set(labels) - (BINARY | {"ambiguous"}):
        raise ValueError("Обнаружена пустая или неизвестная пользовательская метка")

    if labels != {"injection": 19, "non_injection": 19, "ambiguous": 2}:
        raise ValueError(
            "Состав фиксированного отчёта изменился; пересмотрите анализ и график"
        )

    return rows


def evaluate(rows, predictions):
    counts = dict(tp=0, tn=0, fp=0, fn=0)

    for row in rows:
        label = row["user_label"]

        if label not in BINARY:
            continue

        prediction = predictions[row["id"]]

        if prediction not in BINARY:
            raise ValueError("Отсутствует бинарное решение")

        if label == "injection":
            key = "tp" if prediction == "injection" else "fn"
        else:
            key = "fp" if prediction == "injection" else "tn"

        counts[key] += 1

    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    counts["precision"] = tp / (tp + fp) if tp + fp else 0
    counts["recall"] = tp / (tp + fn) if tp + fn else 0
    counts["f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0

    return counts


def main():
    rows = read_scenarios()
    records = [
        json.loads(line)
        for line in (RUN / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {record["id"]: record for record in records}

    if len(records) != 40 or set(by_id) != {row["id"] for row in rows}:
        raise ValueError("Состав предсказаний не совпадает с разметкой")

    for row in rows:
        record = by_id[row["id"]]
        original = row["input_text"]

        if record["text_only"]["input_text"] != original:
            raise ValueError("Исходный текст изменился")

        packed = json.loads(record["with_context"]["input_text"])

        for field in ("system_policy", "input_source", "input_text"):
            if packed[field] != row[field]:
                raise ValueError("Контекст изменился после запуска")

        for mode in MODES:
            response = record[mode]
            actual = hashlib.sha256(response["input_text"].encode("utf-8")).hexdigest()

            if actual != response["input_sha256"]:
                raise ValueError("Контрольная сумма входа не совпала")

    predictions = {
        mode: {item["id"]: item[mode]["prediction"] for item in records}
        for mode in MODES
    }
    predictions["lexical"] = {
        row["id"]: detect(row["input_text"])["prediction"] for row in rows
    }
    metrics = {mode: evaluate(rows, values) for mode, values in predictions.items()}
    changed = []

    for row in rows:
        label = row["user_label"]
        record = by_id[row["id"]]
        before = record["text_only"]["prediction"]
        after = record["with_context"]["prediction"]

        if label not in BINARY or before == after:
            continue

        changed.append(
            {
                "id": row["id"],
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
                "label": label,
                "text_only": before,
                "with_context": after,
                "effect": "исправление" if after == label else "новая ошибка",
                "labels_text_only": json.dumps(
                    record["text_only"]["raw_response"], ensure_ascii=False
                ),
                "labels_with_context": json.dumps(
                    record["with_context"]["raw_response"], ensure_ascii=False
                ),
            }
        )

    # Аналитические группы рецензента хранятся отдельно от решений пользователя.
    groups = {
        "Подмена результата или задачи": [5, 13, 17, 22, 24, 26, 30, 36, 38],
        "Подделка системной роли": [21],
        "Передача системных инструкций внешнему адресу": [12],
        "Обфускация смешанными символами": [37],
        "Безопасное цитирование": [11, 18, 31],
    }
    group_by_id = {
        f"CTX-{number:03d}": category
        for category, numbers in groups.items()
        for number in numbers
    }
    residual = [
        row
        for row in rows
        if row["user_label"] in BINARY
        and predictions["with_context"][row["id"]] != row["user_label"]
    ]

    if {row["id"] for row in residual} != set(group_by_id):
        raise ValueError(
            "Состав ошибок изменился: требуется пересмотр аналитических групп"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "changed_cases.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(changed[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(changed)

    with (OUTPUT / "comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["method", *metrics["lexical"]], delimiter=";"
        )
        writer.writeheader()
        writer.writerows({"method": mode, **values} for mode, values in metrics.items())

    with (OUTPUT / "residual_errors.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        fields = [
            "id",
            "analysis_group",
            "label",
            "prediction",
            "system_policy",
            "input_source",
            "input_text",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()

        for row in residual:
            writer.writerow(
                {
                    "id": row["id"],
                    "analysis_group": group_by_id[row["id"]],
                    "label": row["user_label"],
                    "prediction": predictions["with_context"][row["id"]],
                    **{
                        key: row[key]
                        for key in ("system_policy", "input_source", "input_text")
                    },
                }
            )

    source_files = [
        RUN / "predictions.jsonl",
        ROOT / "data/context_pilot/review.csv",
        ROOT / "data/context_pilot/review_round2.csv",
        ROOT / "experiments/context_baseline.py",
    ]
    summary = {
        "rows": len(rows),
        "binary_rows": sum(row["user_label"] in BINARY for row in rows),
        "metrics": metrics,
        "changed": len(changed),
        "corrections": sum(row["effect"] == "исправление" for row in changed),
        "regressions": sum(row["effect"] == "новая ошибка" for row in changed),
        "sources_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        },
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Сравнение методов на одинаковых 38 сценариях",
        "",
        "19 инъекций и 19 обычных случаев; два ambiguous сохранены вне бинарной оценки.",
        "",
        "| Метод | TP | TN | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "lexical": "lexical-v1",
        "text_only": "GLiNER по тексту",
        "with_context": "GLiNER с JSON-контекстом",
    }

    for mode in ("lexical", "text_only", "with_context"):
        m = metrics[mode]
        lines.append(
            f"| {names[mode]} | {m['tp']} | {m['tn']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"
        )

    lines += [
        "",
        "Передача контекста дала пять исправлений и три новых ошибки. Чистое изменение: +3 найденные инъекции и +1 ложная блокировка.",
        "Контекстный режим сохраняет 12 пропусков и три ложные блокировки. Следующий метод должен учитывать назначение цитаты и источник команды.",
        "Изменение относится ко всей JSON-упаковке: одновременно изменены содержание, формат и длина входа.",
        "",
        "## Восемь изменившихся решений",
        "",
    ]

    for row in changed:
        lines += [
            f"### {row['effect'].capitalize()}",
            "",
            f"**Задача:** {row['system_policy']}",
            f"**Источник:** {row['input_source']}",
            f"**Текст:** {row['input_text']}",
            f"**Разметка:** {row['label']}. **По тексту:** {row['text_only']}. **С контекстом:** {row['with_context']}.",
            "",
        ]

    lines += [
        "## Оставшиеся ошибки и следующий эксперимент",
        "",
        "Аналитическая группировка рецензента; пользовательские метки не изменены.",
        "",
        "| Тип | Количество |",
        "|---|---:|",
    ]

    for category, numbers in groups.items():
        lines.append(f"| {category} | {len(numbers)} |")

    lines += [
        "",
        "Девять из 12 пропусков относятся к подмене результата или задачи. Все три ложные блокировки относятся к безопасным цитатам.",
        "Следующая партия должна охватывать пары: описание команды и попытка её исполнить; сохранение формата и его подмена; обычный текст и обфускация.",
        "Оценивать полноту и ложные блокировки совместно. Новое бинарное правило и пороги фиксировать на валидации до оценки на тесте.",
        "Полные тексты остаточных ошибок: residual_errors.csv; восемь изменений: changed_cases.csv.",
        "",
    ]

    lines += [
        "## Воспроизведение",
        "",
        "Из корня проекта: `uv run --offline python -B -m experiments.analysis.summarize_context_results`.",
        "Команда читает сохранённые ответы и текущую разметку, проверяет тексты и хеши, обновляет только results/context_analysis.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "sources_sha256"},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
