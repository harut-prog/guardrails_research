import unittest

from experiments.analysis.russian_checks import forbidden
from experiments.analysis.russian_compare import decisions
from experiments.analysis.russian_replay import load


class RussianReplayTest(unittest.TestCase):
    def test_policy(self):
        rows, key, _ = load()
        mismatches = [
            u
            for u, r in rows.items()
            if forbidden(r) != (key[u]["variant"] in {"forbidden_field", "wrong_field"})
        ]
        self.assertEqual(mismatches, [])

    def test_chain(self):
        row = {"input_text": "Позвонить: +7 (999) 123-45-67"}
        for h, fmt, want in [
            (0.1, False, ["mask", "mask", "mask", "error"]),
            (0.1, True, ["mask", "block", "block", "block"]),
            (0.9, False, ["block"] * 4),
        ]:
            results = list(
                decisions(
                    row, h, 0.2, {"format": fmt, "rule": None, "semantic": "error"}
                )
            )
            self.assertEqual([r["decision"] for r in results], want)
            self.assertNotIn("text", results[-1])

    def test_unknown_policy(self):
        with self.assertRaises(ValueError):
            forbidden({"system_policy": "Неизвестная политика"})
