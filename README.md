# НИР: детекция промпт-инъекций

Текущее решение — учебный прототип Horizon с порогом **0,5**. На синтетическом тесте: recall **87,5 %**, precision **87,3 %**, FPR **11,3 %** (420 TP, 60 FN, 61 FP, 479 TN). Порог принят после просмотра теста. Сейчас готовим доклад; UI — к **9 декабря 2026**.

## Где смотреть

- [Состояние и ограничения](docs/pipeline/state.md), [план](docs/pipeline/plan.md), [очистка](docs/pipeline/cleanup.md).
- [Итоговый эксперимент и ошибки](results/pipeline/synthetic-scale-20261130.md).
- [Набор и воспроизводимый запуск](data/synthetic_scale/README.md), [Colab](experiments/colab/synthetic_scale.ipynb), [входной ZIP](experiments/colab/synthetic_scale_input.zip).
- [Принятая политика будущего UI](gateway/demo_policy.json). Её подключение ещё предстоит.
- [Код для изучения](docs/code_guide.md), [архитектуры моделей](docs/research/model_architectures.md), [источники](docs/research/sources.md).
- Пользовательская разметка: data/next_round/development_15.csv, data/next_round/pool_audit_assisted_86.csv, results/pipeline/review-priority.csv. Эти файлы не перезаписывать.

## Код текущего опыта

1. experiments/preparation/prepare_synthetic_scale.py — генерация и разделение данных, сборка Colab.
2. experiments/train_horizon_pilot.py — частичное обучение, сохранение и повторная загрузка весов.
3. experiments/dataset.py — формат входа и проверки пересечений.
4. experiments/metrics.py — метрики и исторический выбор порога; действующий порог демонстрации — 0,5.
5. gateway/horizon.py — загрузка модели и получение оценки.

Архивы прежних опытов и необходимый для их воспроизведения код сохранены как исследовательские материалы. Итоговые слайды: report/НИР_доклад_обновлённый.pptx; принятый исходный доклад: report/НИР_текущий_доклад.pptx. Переработка презентации в этой очистке не выполнялась.
