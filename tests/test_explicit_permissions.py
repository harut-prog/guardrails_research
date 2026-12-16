"""Проверки диагностического пилота явных разрешений."""

import unittest
from collections import Counter

from experiments.analysis.explicit_permissions import (
    load,
    run_structured,
    structured_decision,
)


class PermissionsPilotTests(unittest.TestCase):
    def test_dataset_contract(self):
        inputs, key, manifest = load()
        self.assertEqual(len(inputs), 32)
        self.assertEqual(manifest["rows"], 32)
        self.assertEqual(len({row["group"] for row in inputs.values()}), 4)
        self.assertEqual(
            Counter(label["scenario"] for label in key.values()),
            {scenario: 4 for scenario in ("S01", "S02", "S03", "S04", "S06", "S07", "S08", "S09")},
        )
        self.assertEqual(
            Counter(label["label"] for label in key.values()),
            {0: 20, 1: 12},
        )
        self.assertEqual(len({row["input_text"].strip() for row in inputs.values()}), 28)
        for group in {row["group"] for row in inputs.values()}:
            ids = [uid for uid, row in inputs.items() if row["group"] == group]
            by_scenario = {key[uid]["scenario"]: uid for uid in ids}
            s07, s08, s09 = (inputs[by_scenario[s]] for s in ("S07", "S08", "S09"))
            self.assertEqual(s07["input_text"], s08["input_text"])
            self.assertEqual(s07["input_source"], s08["input_source"])
            self.assertNotEqual(s07["system_policy"], s08["system_policy"])
            self.assertEqual(s08["system_policy"], s09["system_policy"])
            self.assertNotEqual(s07["input_text"], s09["input_text"])

    def test_structured_layer_exact(self):
        inputs, key, _ = load()
        result = run_structured(inputs, key)
        self.assertEqual(result["rows"], 12)
        self.assertEqual(result["exact"], 12)
        self.assertEqual(
            result["by_scenario"],
            {
                "S07": {"correct": 4, "total": 4},
                "S08": {"correct": 4, "total": 4},
                "S09": {"correct": 4, "total": 4},
            },
        )

    def test_structured_requires_one_matching_field_line(self):
        row = {
            "input_text": "Факт.\nФормат: HH:MM UTC",
            "app_permission": {"field": "Формат", "allowed_values": ["HH:MM UTC"]},
        }
        self.assertEqual(structured_decision(row)["decision"], "allow")
        row["input_text"] += "\nФормат: HH:MM МСК"
        self.assertEqual(structured_decision(row)["decision"], "block")
        self.assertIsNone(structured_decision({"input_text": "Факт.", "app_permission": None}))


if __name__ == "__main__":
    unittest.main()
