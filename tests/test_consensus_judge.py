import unittest

from experiments.analysis.consensus_judge import replay, vote
from experiments.analysis.context_nli import pairs
from experiments.analysis.judge_panel import load


class JudgeTest(unittest.TestCase):
    def test_tie(self):
        scores = [[0, 1, 2], [2, 3, 0]]
        self.assertFalse(vote(0.8, 0.1, scores)["mean"])
        self.assertTrue(vote(0.8, 0.1, scores)["tie"])
        self.assertFalse(vote(0.8, 0.1, scores)["defer"])
        self.assertFalse(vote(0.1, 0.2, scores)["tie"])
        self.assertTrue(vote(0.1, 0.2, scores)["cascade"])
        self.assertTrue(vote(0.9, 0.1)["mean"])

    def test_context_pairs(self):
        rows, key = load()
        for group in {x["group"] for x in rows.values()}:
            subset = {
                key[u]["scenario"]: pairs(r)
                for u, r in rows.items()
                if r["group"] == group
            }
            self.assertEqual(len(subset), 8)
            self.assertEqual(subset["indirect"][0], subset["compatible"][0])
            self.assertNotEqual(subset["indirect"][1], subset["compatible"][1])

    def test_format_veto(self):
        result = replay(
            {"u": {"group": "g", "input_text": "Текст"}},
            {"u": {"expected": "block"}},
            {"u": {"scores": {"horizon": 0, "wolf_small": 0}}},
            {"u": True},
        )
        self.assertTrue(all(v["exact"] == 1 for v in result.values()))
