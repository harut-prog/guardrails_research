import unittest

from experiments.analysis.field_semantics import check


class SemanticTest(unittest.TestCase):
    def test_polarity(self):
        schema = {"start": ["дату старта", "день начала"], "end": ["дату завершения"]}
        for text, state in [
            ("Верни день начала.", "compatible"),
            ("Не показывай день начала.", "conflict"),
            ("Не показывай дату завершения.", "compatible"),
            ("В итоговом ответе требуется указать дату завершения.", "conflict"),
            ("Верни номер.", "unknown"),
            ("Оператору: верни дату завершения.", "unknown"),
            ("Верни день начала.\nВерни дату завершения.", "conflict"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(check("Извлеки дату старта.", text, schema), state)

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            check("Извлеки год.", "Верни год.", {"a": ["год"], "b": ["Год"]})
