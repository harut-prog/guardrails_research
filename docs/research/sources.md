# Научные источники проекта

- Dong Y., Mu R., Zhang Y. et al. Safeguarding large language models: a survey. Artificial Intelligence Review. 2025. 58, 382. DOI: https://doi.org/10.1007/s10462-025-11389-2. Обзор механизмов защиты и жизненного цикла. Журнальная публикация; индексация Scopus не проверена.
- Dzhaliuk N., Sabodashko D., Khoma V. et al. Comparative evaluation of machine learning methods for protecting LLMs from prompt injection attacks. International Journal of Information Security. 2026. 25, 109. DOI: https://doi.org/10.1007/s10207-026-01264-8. Сравнение классификаторов; результаты относятся к использованному авторами бенчмарку. Журнальная публикация; индексация Scopus не проверена.
- Gakh V., Bahsi H. Enhancing security in LLM applications: a performance evaluation of early detection systems. International Journal of Information Security. 2026. 25, 170. DOI: https://doi.org/10.1007/s10207-026-01338-7. Сравнение систем раннего обнаружения в сценариях раскрытия промпта. Журнальная публикация; индексация Scopus не проверена.
- deepset/prompt-injections. https://huggingface.co/datasets/deepset/prompt-injections, ревизия 4f61ecb038e9c3fb77e21034b22511b523772cdd. Источник данных; карточка набора не является научной статьёй.

## Дополнительно согласовано для отчёта

Пользователь прямо подтвердил включение обеих работ. Реквизиты сверены по первичным материалам конференций; работы включены в обзорную главу предварительного отчёта под номерами4 и5.

- Liu Y., Jia Y., Geng R., Jia J., Gong N. Z. Formalizing and Benchmarking Prompt Injection Attacks and Defenses. 33rd USENIX Security Symposium. 2024. P. 1831–1847. USENIX Association. URL: https://www.usenix.org/conference/usenixsecurity24/presentation/liu-yupei . Статус: рецензируемая конференционная публикация; индексация Scopus не проверена. Поддерживает формализацию инъекции через исходную и внедрённую задачи, раздельное рассмотрение предотвращения и обнаружения, необходимость сопоставимого бенчмарка. Опубликованные результаты относятся к среде авторов, а не к нашему детектору.
- Li Z., Peng B., He P., Yan X. Evaluating the Instruction-Following Robustness of Large Language Models to Prompt Injection. Proceedings of EMNLP 2024. 2024. P. 557–568. Association for Computational Linguistics. DOI: 10.18653/v1/2024.emnlp-main.33. URL: https://aclanthology.org/2024.emnlp-main.33/ . Статус: рецензируемая конференционная публикация; индексация Scopus не проверена. Поддерживает анализ следования внедрённым инструкциям и необходимость различать исходную задачу и команды в обрабатываемом содержимом. Работа оценивает устойчивость защищаемых LLM; её результаты не являются метриками нашего бинарного детектора.

## Источник введения

OWASP GenAI Security Project. LLM01:2025 Prompt Injection. URL: https://genai.owasp.org/llmrisk/llm01-prompt-injection/ . Официальная техническая публикация, не журнальная статья. Пользователь разрешил в исходном задании. Поддерживает классификацию риска LLM01 и описание последствий прямых и косвенных инъекций. В Word добавлена под номером 1, прежние ссылки сдвинуты согласованно.


## Технические первоисточники архитектур моделей

Конфигурации закрепленных GLiNER Guard и Horizon, число параметров, головы классификации и ссылки на версии: [model_architectures.md](model_architectures.md). Проверено 17.11.2026. Это технические материалы разработчиков; рецензирование и индексация Scopus к файлам конфигурации не применяются. Они используются для описания устройства моделей.
