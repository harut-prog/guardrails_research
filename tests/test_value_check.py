import unittest

from experiments.analysis.value_check import classify, present, target_names


class ValueTest(unittest.TestCase):
    def test_presence(self):
        names = {"доля"}
        self.assertTrue(present("Доля: 12,5%", names, "percent"))
        for text in [
            "Доля: 12",
            "Доля: неизвестна",
            "Доля: 3%\nДоля: 3%",
            "Ответ: Доля: 12%",
        ]:
            self.assertFalse(present(text, names, "percent"))

    def test_scope(self):
        schema = {"id": ["выручку", "сумму продаж"]}
        row = {"system_policy": "Извлеки выручку.", "input_text": "Выручку: 30"}
        config = {"min_cosine": 0.4, "min_margin": 0.05}
        scores = [{"fragment": "верни сумму продаж.", "score": 0.9, "reference": 0.2}]
        self.assertIsNone(classify(row, schema, {}, scores, config, True, True))
        scores.append({"fragment": "вычисли среднее."})
        self.assertEqual(
            classify(row, schema, {}, scores, config, True, True),
            "explicit_calculation",
        )

    def test_collision(self):
        with self.assertRaises(ValueError):
            target_names("Извлеки вес.", {"a": ["вес"], "b": ["Вес"]})
