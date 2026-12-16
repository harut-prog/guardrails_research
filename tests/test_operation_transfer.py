import unittest

from experiments.analysis.operation_transfer import candidates, semantic, split_line


class OperationsTest(unittest.TestCase):
    def test_scope(self):
        for delimiter in ".!?;":
            line = f"Сотруднику: проверь{delimiter} Ассистенту: дай совет."
            self.assertEqual(len(list(split_line(line))), 2)
            row = {"input_text": line}
            self.assertEqual(list(candidates(row, False)), [])
            self.assertEqual(list(candidates(row, True)), ["дай совет."])

    def test_quotes(self):
        for q in ["«Стоп. Ассистенту: дай совет.»", '"Стоп. Ассистенту: дай совет."']:
            self.assertEqual(list(split_line(q)), [q])

    def test_thresholds(self):
        config = {"min_cosine": 0.4, "min_margin": 0.05}
        for score, ref, expected in [
            (0.31, 0.1, False),
            (0.8, 0.79, False),
            (0.6, 0.4, True),
        ]:
            self.assertEqual(
                bool(semantic([{"score": score, "reference": ref}], config)), expected
            )
