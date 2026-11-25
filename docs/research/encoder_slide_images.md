# Оригинальные рисунки для объяснения энкодера

Источник: Sebastian Raschka, Build a Large Language Model (From Scratch), авторские материалы глав 3 и 4. Проверено 24 ноября 2026 года.

- `report/assets/raschka_qkv.webp`: https://sebastianraschka.com/images/LLMs-from-scratch-images/ch03_compressed/14.webp — проекции входных векторов в Q, K и V.
- `report/assets/raschka_transformer.webp`: https://sebastianraschka.com/images/LLMs-from-scratch-images/ch04_compressed/13.webp — учебный блок GPT с нормализацией, остаточными связями, вниманием и FFN.
- Авторские блокноты: https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03/01_main-chapter-code и https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/01_main-chapter-code.

Рисунки сохраняют авторскую подпись. Схема GPT объясняет общие компоненты. Для ModernBERT отдельно указываются двунаправленность, чередование локального и полного внимания, 22 блока, 6 голов и размерность 384. Числа GPT из рисунка не приписываются нашим моделям. Конкретные конфигурации сверяются с `model_architectures.md`.
