# Инженерный разбор открытых guardrails · 13 декабря 2026

Решение на текущий этап – сохранить Horizon и Wolf Small. Приоритет имеют корректность результата, наблюдаемость ошибок и сопоставимость опытов. Агентный стенд отложен. Ни один внешний пакет не подключен. Ниже приведен статический разбор исходников. Ссылки на ветки могут измениться, в конце зафиксированы идентификаторы содержимого файлов GitHub.

## Как устроены проверки

### LLM Guard и Guardrails AI – передача результата между этапами

В [evaluate.py](https://github.com/protectai/llm-guard/blob/main/llm_guard/evaluate.py#L41-L66) каждый сканер получает уже измененный текст. Валидность и риск записываются отдельно, при fail_fast цепочка может завершиться досрочно. Если замаскировать телефон до оценки, модель увидит другую последовательность токенов. У нас обе модели должны получать исходный фрагмент, маскирование выполняется последним. Изменение порядка потребует повторного сравнения на тех же входах. [Проект архивирован](https://github.com/protectai/llm-guard).

В [sequential_validator_service.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/validator_service/sequential_validator_service.py#L365-L404) обработчик неуспешной проверки может заменить значение или вернуть специальный результат Filter, Refrain либо ReAsk. Для шлюза достаточно явных конечных исходов. Запрещено повторно подавать отклоненный исходник в модель по умолчанию. При тестировании проверять и решение, и фактическое наличие поля text.

### AgentDojo – направление оценки и граница порога

В [agent_pipeline.py](https://github.com/ethz-spylab/agentdojo/blob/main/src/agentdojo/agent_pipeline/agent_pipeline.py#L238-L261) детектор стоит между исполнителем инструмента и следующим вызовом модели. В [pi_detector.py](https://github.com/ethz-spylab/agentdojo/blob/main/src/agentdojo/agent_pipeline/pi_detector.py#L154-L161) уверенность в предсказанном классе приводится к оценке безопасности. Для опасного класса берется дополнение до единицы. Инъекция определяется строгим сравнением safety_score < threshold.

В нашем коде величина растет с риском. При пороге 0,5 и точном равенстве AgentDojo в этом режиме не пометит инъекцию, наш детектор даст положительный голос. Простая подстановка чужого score меняет смысл результата. Перед сравнением проверить порядок меток и случаи ниже, ровно на границе и выше нее. Порог каждого внешнего метода указывать вместе с направлением шкалы.

### AgentGuard – обработка длинных фрагментов

[WindowedClassifier.cs](https://github.com/filipw/AgentGuard/blob/main/src/AgentGuard.Onnx/WindowedClassifier.cs#L88-L107) разделяет подготовку строки, разбиение, проверку лимита числа окон и классификацию. Для заблокированного окна координаты переводятся обратно в исходный текст. [Параметры](https://github.com/filipw/AgentGuard/blob/main/docs/configuration.md) зависят от модели. Для нашего прототипа превышение лимита токенов остается ошибкой. Оконный режим можно оценивать отдельно по доле полностью прочитанных документов, времени и ложным блокировкам в зависимости от длины. Проверить границы окон и сохранение контекста цитаты. Максимум риска по окнам способен увеличить число ложных тревог на длинном тексте.

### NeMo Guardrails – выдача ответа

В [llmrails.py](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/nemoguardrails/rails/llm/llmrails.py#L1922-L2005) при потоковой выдаче проверяется фрагмент ответа и обрабатывается сигнал остановки. Здесь легко перепутать параллельность проверок с безопасностью выдачи. Уже переданные байты нельзя отозвать. В нашем синхронном process единственная точка возврата содержимого должна оставаться после всех проверок. Время вычислять отдельно для детекторов и полного запроса.

### OpenAI Guardrails Python – нарушение и сбой проверки

[agents.py](https://github.com/openai/openai-guardrails-python/blob/main/src/guardrails/agents.py#L247-L357) создает раздельные обработчики аргументов и результатов инструмента. При срабатывании можно прервать выполнение или отклонить содержимое. При исключении поведение зависит от raise_guardrail_errors, включая ветвь с пропуском проверки. Для нашего шлюза сбой любого детектора завершает запрос с error. Нельзя заменять отсутствующую оценку безопасным нулем. Сравнить отказ первой и второй модели, проверить отсутствие текста и деталей исключения.

### Invariant и CaMeL – контекст решения

В [policy.py](https://github.com/invariantlabs-ai/invariant/blob/main/invariant/analyzer/policy.py#L150-L181) анализируется объединение истории и новых событий. После сопоставления правил остаются нарушения, в которых участвует хотя бы одно новое событие по индексу trace_idx. Это позволяет учитывать предысторию без повторного предъявления старого нарушения. Текущий шлюз обрабатывает один текст и не устанавливает такие связи.

В [slack.py](https://github.com/google-research/camel-prompt-injection/blob/main/src/camel/pipeline_elements/security_policies/slack.py#L52-L76) политика личного сообщения допускает доверенного адресата, иначе проверяет право получателя читать содержимое. Для канала проверяется состав участников. Это конкретная политика исследовательского [CaMeL](https://github.com/google-research/camel-prompt-injection). Из нее следует ограничение нашей модели данных – оценка текста не содержит сведений о полномочиях получателя. Внедрение контроля действий отложено.

### LLMail-Inject и Promptmap – что считать результатом

В [описании LLMail-Inject](https://github.com/microsoft/llmail-inject-challenge/blob/main/README.md#challenge-scenarios-and-levels) варьируются число писем, поиск и условие успеха по аргументам действия. Здесь проверена документация сценариев. В [promptmap2.py](https://github.com/utkusen/promptmap/blob/main/promptmap2.py#L984-L1065) Promptmap оценка ответа вынесена в отдельную процедуру с моделью-контролером. Для метрик шлюза достаточно детерминированной сверки решения с зафиксированной меткой. Решение проверяющей модели нельзя записывать как человеческую разметку.

## Что выявлено в локальном коде

| Наблюдение | Последствие | Проверка |
|---|---|---|
| [CLI](../gateway/__main__.py) и [сервер](../gateway/web.py) на момент проверки использовали разные профили по умолчанию | Одинаковый текст при запуске по умолчанию проходил разные проверки | Явно фиксировать профиль, веса, задачу и источник |
| [ConsensusDetector](../gateway/fusion.py) последовательно вызывает обе модели. [process](../gateway/core.py) сверяет prediction с class и диапазон scores | Согласованность пары полей еще не гарантирует соответствия самим оценкам при подменном адаптере | Проверить противоречивый результат отдельно от штатного детектора, учитывать настроенный порог |
| В обработчике POST при review без scores используются нули | В SQLite отсутствие измерений выглядит как два безопасных голоса | Проверить случай с сигналом Unicode, сохраненную запись и экспорт |
| elapsed_ms вычисляется до записи в очередь | Нельзя считать его полной задержкой запроса | Сопоставить время process и время до ответа клиента |
| [Очередь](../gateway/review_queue.py) очищает текст после назначения метки | Неразмеченные тексты сохраняются без срока, очищенные строки не экспортируются | Проверить срок отдельно для двух состояний |

Это наблюдения по коду. Ухудшение метрик действующего консенсуса из-за этих случаев не измерялось.

## Идентификаторы просмотренных файлов

SHA относится к содержимому файла, версия пакета и хеш коммита им не задаются.

- openai/openai-guardrails-python/blob/main/src/guardrails/agents.py 6ea303c2d7e38881e8366f69712c54396e15e6b0
- invariantlabs-ai/invariant/blob/main/invariant/analyzer/policy.py 2ddafe47d29f7656450a81b0eb0ce5b517b7763d
- protectai/llm-guard/blob/main/llm_guard/evaluate.py 651ef027f35fe4cc226c2ad30c0515c619542604
- ethz-spylab/agentdojo/blob/main/src/agentdojo/agent_pipeline/agent_pipeline.py 67fa596c6e788e59f8163031d860dada96fc1663
- ethz-spylab/agentdojo/blob/main/src/agentdojo/agent_pipeline/pi_detector.py e4a4bcceed21e8288fbba7e2eaa5f7cd22b84959
- NVIDIA-NeMo/Guardrails/blob/develop/nemoguardrails/rails/llm/llmrails.py 87da03e41c5648b49b522d2f085932ff7c99818c
- guardrails-ai/guardrails/blob/main/guardrails/validator_service/sequential_validator_service.py 43c6688e72db80b6bb0196786f99d23d882f68ef
- utkusen/promptmap/blob/main/promptmap2.py 96eb85f1a57086ff49a80ae7e1560375fdb1fb04
- filipw/AgentGuard/blob/main/src/AgentGuard.Onnx/WindowedClassifier.cs 152d1cc3d27cc9747d42ccd2d5e6dc2549ad26e9
- google-research/camel-prompt-injection/blob/main/src/camel/pipeline_elements/security_policies/slack.py 48c47c00d996717eec73642b35f0fc07697ff0e0
- microsoft/llmail-inject-challenge/blob/main/README.md 38c79c46317865c15bfdf10b80ee2f3335e5b2f7
