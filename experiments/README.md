# Эксперименты

## Проверка и демонстрация

- `summarize_context_results.py` — проверка сохранённых входов и актуальной разметки; сравнение трёх методов, восемь изменений и остаточные ошибки.
- `plot_context_results.py` — один рисунок с обнаружениями и ложными блокировками; читает сохранённый summary.json.
- `demo_gateway.py` — четыре сценария действующего шлюза без сетевых запросов.

Из корня проекта:

```powershell
uv run --offline python -B experiments/summarize_context_results.py
uv run --offline python -B experiments/plot_context_results.py
uv run --offline python -B experiments/demo_gateway.py
```

Эти команды обновляют только соответствующие производные результаты; пользовательские формы не меняют.

## Завершённый контекстный запуск

- `colab/context_experiment.ipynb` и `colab/context_experiment_input.zip` — сравнение text-only и фиксированного JSON с задачей и источником на 40 сценариях.
- `prepare_context_experiment.py` — сборка пакета из исходной разметки.
- `context_experiment.py` — попарный запуск, контроль длины и метрики.
- `analyze_detector_errors.py` — разбор сохранённых ответов, сравнительные расчёты OR и AND.

## Предыдущие запуски

- `colab/model_batch_colab.ipynb` — массовый прогон модели и lexical-v1.
- `colab/model_batch_input.zip` — 140 актуальных текстов, отдельные метки и необходимые скрипты.
- `prepare_model_batch.py` — сборка этого ZIP из актуальной разметки.
- `model_batch.py` — предсказания, контроль длины и расчёт метрик.
- `model_smoke.py`, `colab/model_smoke_colab.ipynb` — воспроизведение первого технического запуска на шести примерах.

## Работа с данными

- `prepare_cards_review.py` — получение фиксированного источника, аудит и слепая партия 40 карточек; существующие заполненные формы защищены от перезаписи.
- `audit_candidate_test.py` — аудит 116 строк deepset test; финальный тест из них не объявлен.


- `analyze_pilot.py` — каноническая сборка 100 строк с заменами, анализ пилота.
- `compare_labels.py` — сопоставление исходных кодов и ручных меток.
- `semantic_analysis.py` — четыре смысловых индикатора.
- `check_context_review.py`, `check_context_round2.py` — проверка контекстной разметки.
- `eda_train.py` — анализ исходной обучающей части.
- `prepare_pilot.py` — первоначальный отбор. Завершённый исторический этап; повторный запуск может перезаписать заготовки. Для текущей работы не запускать.

## Базовый детектор

`context_baseline.py` содержит замороженный `detect(text)` версии lexical-v1. `context_baseline_round2.py` воспроизводит вторую партию. Команды предсказания перезаписывают соответствующие выходные результаты; для проверки использовать сохранённые JSONL либо чистую функцию `detect`.

## Графики и материалы отчёта

`build_working_report.py` собирает предварительный Word из report/sections, сохраняя заполненный титул и неизменные числа двух таблиц. После обновления содержания и автоподбора таблиц в нативном Word флаг --finalize переносит проверенную вёрстку из временного word_updated.docx. Скрипт использует bundled runtime с python-docx. Текущая версия отчёта24 страницы; реферат и ревизии исключены. `plot_report_architecture.py` строит схему шлюза по scientific-figure-making. Исходники презентации и проверки находятся в report/qa/презентация.


`presentation_analysis.py`, `build_figures.py`, `feature_overlap.py`, `summarize_evidence.py` используют сохранённые данные и пишут в `results`. Их результаты относятся к конкретным аналитическим этапам. Сданную презентацию они не изменяют.

Все `.py` находятся здесь; CSV и JSON с результатами — в `results`. Код не нужно искать среди выходных таблиц.
