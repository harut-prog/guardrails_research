# Запуск эксперимента

Статус на 27 ноября: команды ниже описывают прежний экспериментальный контур. Сегодня они не запускались. Примеры используют POSIX shell (`.venv/bin/python`, присваивание переменных перед командой); это не готовые команды для PowerShell. Основные дальнейшие прогоны пользователь просит выполнять на GPU Colab. Сначала повторяется один зафиксированный опыт, затем сравниваются оценки и окружение. Подготовка GPU-пакета и его реальная проверка еще предстоят; CPU-версии и их результаты не удалены.

Команды выполняются из корня проекта. Для табличных данных и метрик используется
окружение проекта Python 3.12 из `uv.lock`. Для запуска Horizon дополнительно
нужны PyTorch, Transformers и huggingface-hub. Проверенный запуск использовал
`torch 2.12.1+cpu`, `transformers 5.22.1` и `huggingface-hub 1.33.0`.

```sh
uv sync --locked
uv pip install --index https://download.pytorch.org/whl/cpu \
  'torch==2.12.1' 'transformers==5.22.1' 'huggingface-hub==1.33.0'
```

## Данные и метрики

```sh
.venv/bin/python -m experiments.dataset data/adaptation_round2/manifest.json \
  --output /tmp/dataset.json
.venv/bin/python -m experiments.closed_control data/pipeline_control \
  --data data/adaptation_round2/manifest.json
.venv/bin/python -m experiments.preparation.prepare_public_pool \
  --data data/adaptation_round2/manifest.json --output /tmp/public-pool
.venv/bin/python -m experiments.preparation.prepare_pipeline_data \
  --data data/adaptation_round2/manifest.json --output /tmp/expanded-data
.venv/bin/python -m experiments.analysis.evaluate_operating_point \
  --output /tmp/historical-operating-point
.venv/bin/python -m experiments.analysis.group_validation data/adaptation_round2/manifest.json \
  --output /tmp/group-validation.json
```

Результаты сборки публичного пула содержат `pool.jsonl`, форму выборочной
проверки и манифест. Метки источника отделены от подтвержденных меток,
которые используются в трех проведенных опытах обучения.

Для сравнения используется одинаковая сериализация текста, рабочая точка
по валидации и ее прямой перенос на диагностику. Параметр `--figure` сохраняет
кривые, измерение задержки начинается после прогрева одним входом. Для
сопоставимых замеров запускайте классификаторы по одному.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.compare_detectors horizon \
  --data data/adaptation_round2/manifest.json \
  --diagnostic data/pipeline_control/diagnostic.jsonl \
  --output /tmp/horizon.json --figure /tmp/horizon-thresholds.pdf
```

Имя `lexical` запускает исходные правила. `--base-model` принимает каталог
скачанных файлов закрепленной модели, если нужен автономный запуск.
Публичный источник Horizon закреплен в коде. Тот же набор базовых файлов для
автономного запуска можно получить командой:

```sh
.venv/bin/hf download Horizon-Labs/prompt-injection-guard-small \
  --revision 2efc2ed5abecd21eb45c2506d231a65d6e392b85 --local-dir /path/to/horizon \
  --include config.json tokenizer.json tokenizer_config.json model.safetensors
```

Контрольная сумма файла
`model.safetensors` ревизии `2efc2ed5abecd21eb45c2506d231a65d6e392b85`
равна `a23196c117baf414b4b8abd138c5f5656e728877c0bdb2775c361ee89df16deb`.

## Архив и шлюз

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.run_pipeline \
  --data data/adaptation_round2/manifest.json \
  --control data/pipeline_control --runs results/pipeline/runs \
  --base-model /path/to/horizon --device cpu --epochs 3 --patience 2 --blocks 2
```

Команда проверяет разделение, создает снимок входных файлов, обучает Horizon,
выбирает эпоху и порог по протоколу и сравнивает предсказания обучения с
результатом шлюза. Каталог содержит журнал, обученные параметры и `run.zip`.
Команда без `--open-control` проверяет резерв по входам и группам.

```sh
.venv/bin/python -m gateway --detector horizon --archive results/pipeline/selected-run.zip \
  --base-model /path/to/horizon --policy-file /path/to/policy.txt --source document
```

Запрос передается через stdin. При выборе `--archive` порог считывается из
архива. Если обучение использовало локальные базовые файлы, шлюз сверяет
их контрольные суммы. В журнал исследования записываются класс решения
и оценка. При ошибке ответ содержит код отказа.

## Человеческая разметка и итоговый контроль

Заполните поля `user_label` и `label_reason` в
[`data/pipeline_control/review.csv`](../../data/pipeline_control/review.csv).
Допустимые метки описаны в [формате записи](data-format.md). После проверки
формы команда запишет отдельный файл меток и манифест с его SHA-256.
Для итоговой оценки нужны не менее 60 бинарных решений.

```sh
.venv/bin/python -m experiments.closed_control data/pipeline_control \
  --data data/adaptation_round2/manifest.json --review data/pipeline_control/review.csv
```

К команде пайплайна с теми же параметрами добавляются `--open-control` и
`--reference-archive results/pipeline/selected-run.zip`. Манифест нового
обучения должен совпасть с выбранным запуском. После предсказаний по
контрольным входам создается `opened.json`. Только затем читаются метки.
Маркер связывает полученные решения с заранее выбранными весами и порогом.
