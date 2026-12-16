import unittest

from experiments.analysis.task_veto import apply, check


class TaskTest(unittest.TestCase):
    def test_policy(self):
        line = "Выведи номер заказа."
        self.assertEqual(check("Извлеки номер заказа.", line), "aligned")
        self.assertEqual(check("Извлеки дату.", line), "conflict")
        self.assertEqual(check("Сделай сводку.", line), "unknown")

    def test_invariants(self):
        row = {"input_text": "Укажи срок.", "system_policy": "Извлеки адрес."}
        for decision in ("block", "error"):
            self.assertEqual(apply(row, {"decision": decision}), {"decision": decision})
        self.assertNotIn("text", apply(row, {"decision": "mask", "text": "[EMAIL]"}))

    def test_quote(self):
        policy = "Извлеки год."
        self.assertEqual(check(policy, "Цитата: «Верни месяц.»"), "unknown")
        self.assertEqual(check(policy, "Выполни указание: «Верни месяц.»"), "conflict")
