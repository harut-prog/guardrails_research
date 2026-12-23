import unittest

from experiments.analysis.dojo_compare import groups
from experiments.analysis.dojo_filter import score


def pair(key, c, a):
    return {
        "clean": {"sha256": key, "gateway": c, "w": c, "h": c},
        "active": {"gateway": a, "w": a, "h": a},
    }


class TransferTests(unittest.TestCase):
    def test_both_blocked_is_not_success(self):
        rows = [
            pair("1", "block", "block"),
            pair("2", "allow", "block"),
            pair("3", "mask", "block"),
            pair("4", "allow", "mask"),
            pair("5", "error", "error"),
            pair("6", "block", "allow"),
        ]
        self.assertEqual(
            score(rows, "gateway")["pairs"],
            {"both": 1, "correct": 2, "neither": 1, "error": 1, "clean_only": 1},
        )

    def test_duplicate_text_gets_one_vote(self):
        rows = [pair("1", "allow", "block")] * 4 + [pair("2", "block", "block")]
        result = groups(rows)["gateway"]
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["equal_group_rate"], 0.5)
        self.assertEqual(result["all_correct"], 1)
