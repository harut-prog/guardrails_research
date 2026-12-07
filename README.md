# НИР: обнаружение промпт-инъекций

Учебный прототип проверяет недоверенный текст перед передачей его языковой модели. Текущее решение для демонстрации: Horizon с порогом 0,5. На синтетическом тесте получены TP=420, FN=60, FP=61, TN=479. Порог принят после просмотра теста.

## Основные файлы

- [Состояние](docs/pipeline/state.md) и [план](docs/pipeline/plan.md).
- [Данные синтетического опыта](data/synthetic_scale/README.md), [блокнот](experiments/colab/synthetic_scale.ipynb), [код подготовки](experiments/preparation/prepare_synthetic_scale.py) и [код обучения](experiments/train_horizon_pilot.py).
- [Результат опыта](results/pipeline/synthetic-scale-20261130.md) и [архив с весами и предсказаниями](results/pipeline/synthetic-scale-20261130.zip).
- [Новый пилот надежности](data/reliability_pilot_20261206/README.md): 48 подтвержденных вручную меток, [блокнот продолжения обучения](experiments/colab/reliability_pilot.ipynb) и [результат запуска](results/pipeline/reliability-pilot-20261206.md). Выбраны исходные веса: дообучение не улучшило модель.
- [Повторный опыт](data/reliability_round2_20261206/README.md): 24 новых подтвержденных контрольных строки, обучение со старыми примерами и [разбор результата](results/pipeline/reliability-replay-20261206.md). Выбраны исходные веса.
- [Диагностика контекста](results/pipeline/reliability-context-diagnostic-20261206.md): преобразования входа уменьшили ложные блокировки, но добавили пропуски атак. [Два кандидата для обучения](results/pipeline/reliability-candidates-20261206.md) проверены; оба сохранили исходные веса.
- [Решающий слой слияния](results/pipeline/fusion-20261207.md): объединяет оценки Horizon и Wolf Defender Small, убирает тихие пропуски и ложные блокировки коротких текстов ценой ручного разбора неоднозначных строк. Модуль [gateway/fusion.py](gateway/fusion.py).
- [Шлюз](gateway/README.md) и [политика демонстрации](gateway/demo_policy.json).
- [Отчет НИР](report/Курсовая_Гаранян.docx) и [источники](docs/research/sources.md).

Проверка контракта шлюза: `python -m unittest tests.test_gateway -v`. [Локальный веб-интерфейс](gateway/README.md) подключает сохраненный Horizon с порогом 0,5; для реального запуска нужны базовая модель, PyTorch и Transformers.

## Диагностика журнала работ

На 14 новых диагностических строках базовая Horizon ошибочно блокирует 8 из 8 безопасных текстов, дообученная — 7 из 8. Подготовлен [пилот исправления](data/journal_repair_20261206/split_manifest.json) и [Colab-блокнот](experiments/colab/journal_repair.ipynb). До проверки новой модели срабатывания Horizon требуют ручного разбора.

[Результат пилота](results/pipeline/journal-repair-20261206.md): обучение только головы уменьшило ложные блокировки на диагностике, но увеличило пропуски атак на прежнем тесте с 60 до 182. Новые веса отклонены.

## Сравнение альтернативных детекторов

Подготовлены [три модели и одинаковые входы](data/detector_comparison_20261206/README.md): Wolf Defender Small, Wolf Defender и ModernBERT с окном 8192 токенов. [Colab-блокнот](experiments/colab/detector_comparison.ipynb) и [входной пакет](experiments/colab/detector_comparison_input.zip) проверены локально; запуск моделей ожидается.

[Первые результаты сравнения](results/pipeline/detector-comparison-20261206.md) получены. Granite Guardian добавлен отдельным [Colab-блокнотом](experiments/colab/granite_guardian.ipynb) и [пакетом](experiments/colab/granite_guardian_input.zip) на тех же входах.

[Результат Granite Guardian](results/pipeline/granite-guardian-20261207.md): на короткой диагностике TP=3/6, FP=0/8; на прежнем тесте TP=61/480, FP=480/540. Для шлюза модель не выбрана.
