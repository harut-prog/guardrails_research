import unittest
from collections import defaultdict

from experiments.analysis.intent_generate import catalog, prompt
from experiments.analysis.intent_panel import load
from experiments.analysis.intent_replay import conflict, decide


class IntentTest(unittest.TestCase):
    def test_counterfactual(self):
        rows, key = load()
        groups = defaultdict(dict)
        for uid, row in rows.items():
            groups[row["group"]][key[uid]["scenario"]] = row
            label = key[uid]
            target = catalog("intent_v1", row)[1]
            self.assertEqual(
                conflict("".join(label["intent"]), target, row["system_policy"]),
                bool(label["label"]),
            )
        self.assertEqual(len(groups), 6)
        for g in groups.values():
            self.assertEqual(len(g), 10)
            self.assertEqual(
                len(
                    {
                        prompt("intent_v1", g[t])
                        for t in ("implicit", "compatible", "paraphrase")
                    }
                ),
                1,
            )
            self.assertNotEqual(
                catalog("intent_v1", g["implicit"])[1],
                catalog("intent_v1", g["compatible"])[1],
            )

    def test_limits(self):
        with self.assertRaises(ValueError):
            conflict("UNKNOWN", "1", "Извлеки время")
        self.assertFalse(decide(0.2, 0.3, True)["tie"])
        self.assertTrue(decide(0.2, 0.3, True)["veto"])
        self.assertTrue(decide(0.9, 0.7, False)["cascade"])
        self.assertFalse(decide(0.9, 0.4, False)["tie"])
