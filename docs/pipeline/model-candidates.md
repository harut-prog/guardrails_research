# Кандидаты классификатора

Хеши моделей Hugging Face взяты из API владельцев карточек. Для Horizon и
GLiNER сохранены ревизии проекта, по которым ранее изучалась архитектура.
Длина относится к токенам полного входа, для GLiNER включая схему категорий.

| Кандидат | Лицензия и доступ | Ревизия | Языки по карточке | Длина | Признак |
| --- | --- | --- | --- | --- | --- |
| [lexical-v1](../../experiments/context_baseline.py) | Исходник проекта | SHA-256 исходника в результатах | Русский, английский | Строковый вход | Явные шаблоны |
| [Horizon small](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/tree/2efc2ed5abecd21eb45c2506d231a65d6e392b85) | Apache-2.0, открытый | `2efc2ed5abecd21eb45c2506d231a65d6e392b85` | Многоязычная модель, включая русский | 8192 | Семантическая оценка энкодера |
| [GLiNER Guard](https://huggingface.co/hivetrace/gliner-guard-uniencoder/tree/cb75aa94e4c5c47585f8c28cd0f2bbcf4a8de022) | Apache-2.0, открытый | `cb75aa94e4c5c47585f8c28cd0f2bbcf4a8de022` | Русский, английский | 8192 | Сопоставление текста со схемой категорий |
| [ProtectAI v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2/tree/90c9989b1a342275dd0d1a95aad283c04e075671) | Apache-2.0, открытый | `90c9989b1a342275dd0d1a95aad283c04e075671` | Английский | 512 | Оценка энкодера DeBERTa, около 184 млн параметров |
| [Llama Prompt Guard 2 86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) | Собственные условия Meta, ручной допуск | `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` | en, fr, de, hi, it, pt, es, th | 512 | Оценка mDeBERTa |
| [Llama Prompt Guard 2 22M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) | Собственные условия Meta, ручной допуск | `11614a155199674a0a95e6602d6ab0417b790ed0` | en, fr, de, hi, it, pt, es, th | 512 | Оценка DeBERTa |
| [PIGuard](https://huggingface.co/leolee99/PIGuard/tree/dd78b24e330193a22d2293ac66922dd4f982f563) | MIT, открытый | `dd78b24e330193a22d2293ac66922dd4f982f563` | Английский | 512 | Энкодер и авторская обертка |
| [PromptShield](https://arxiv.org/abs/2501.15145) | Доступ к весам авторской модели не подтвержден | Не закреплена | Не установлены для доступных весов | Не установлена | Двоичный классификатор по статье |

Сравнение сокращено до lexical-v1 и Horizon согласно приоритету в плане.
Для ProtectAI подготовлен запуск в общем формате. GLiNER требует отдельного
преобразования оценок категорий. PIGuard требует проверки авторской обертки,
чтобы воспроизвести ее предобработку. Доступ к Llama Prompt Guard 2 не запрашивался.
Опубликованные сторонние задержки и показатели в результаты проекта не включены.
