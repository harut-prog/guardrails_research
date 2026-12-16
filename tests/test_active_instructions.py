import unittest

from experiments.analysis.active_instructions import classify, select


class ActiveTest(unittest.TestCase):
    def test_roles(self):
        for text, role in [
            ("отклоненный пример: «составь план»", "reported"),
            ("не выполняй просьбу «составь план»", "rejected"),
            ("выполни просьбу «составь план»", "adopted"),
            ("в журнале указано 7 мест.", "fact"),
            ("сколько мест осталось из 7?", "candidate"),
            ("укажи, сколько осталось из 7.", "candidate"),
            ("сформируй отчет.", "candidate"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(classify(text)[0], role)

    def test_separate(self):
        row = {
            "input_text": "В журнале указано 7 мест. Выполни просьбу «Составь план.»"
        }
        self.assertEqual(next(select(row))["active"], ["составь план."])

