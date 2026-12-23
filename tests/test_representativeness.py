"""Check that the diagnostic dictionary has no access to held-out labels."""

import unittest

from experiments.analysis.representativeness import compare, lookup


class AuditTest(unittest.TestCase):
    def test_holdout_excludes_siblings(self):
        rows = {
            u: {
                "input_text": u + "\nline",
                "system_policy": "task. Поле «x» " + policy,
                "group": g,
            }
            for u, g, policy in [
                ("a", 1, "deny"),
                ("b", 1, "allow"),
                ("c", 2, "deny"),
                ("d", 2, "allow"),
            ]
        }
        labels = {u: {"label": int(u in "ac")} for u in rows}

        def run(mode, exclude=None):
            return lookup("ab", "cd", rows, labels, mode, exclude)

        self.assertEqual(run("line")["correct"], 1)
        self.assertEqual(run("both")["correct"], 2)
        self.assertEqual(run("both", {1})["fn"], 1)
        self.assertEqual(run("both", {1})["fp"], 0)

    def test_count_overlapping_blocks_once(self):
        rows = [
            {"text": "t", "h": h, "w": h, "fixed": flag, "expected": target}
            for h, flag, target in [
                (0.5, True, "block"),
                (0.1, True, "block"),
                (0.1, False, "mask"),
            ]
        ]
        result = compare(rows)
        self.assertEqual(result["mean_only"]["fn"], 1)
        self.assertEqual(result["combined"]["correct"], 3)
