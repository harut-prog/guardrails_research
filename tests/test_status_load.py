import unittest
from unittest.mock import Mock

from experiments.analysis.status_load import audit, pct
from gateway.core import process


class LoadTest(unittest.TestCase):
    def test_ack_and_unknown(self):
        row = (0, "send", 0, 0, 1, "200")
        letter = ("north", "ann", "run-0", 1, "bob", "N1", "pending")
        self.assertEqual(audit([row], [letter], "run"), 0)
        self.assertEqual(audit([(*row[:-1], "TimeoutError")], [letter], "run"), 1)
        for letters in ([], [letter, letter], [(*letter[:-1], "closed")]):
            with self.assertRaises(ValueError):
                audit([row], letters, "run")
        for code in ("503", "storage_error"):
            with self.assertRaises(ValueError):
                audit([(*row[:-1], code)], [letter], "run")

    def test_empty_successes(self):
        self.assertEqual(pct([]), [])
        self.assertEqual(pct([1, 2, 3]), [2, 2.9, 2.98])

    def test_model_exceptions_and_limit(self):
        for exc in [MemoryError(), OSError()]:
            detector = Mock(side_effect=exc)
            result = process("test", detector)
            self.assertEqual(result["decision"], "error")
            self.assertNotIn("text", result)
            self.assertEqual(process("x" * 100001, detector)["reason"], "invalid_input")
            detector.assert_called_once()

    def test_tcp_stages(self):
        from collections import deque

        from experiments.analysis.status_tcp import timing

        raw = {
            "requests": [
                [0, "read", 1, 1, 1.4, "200"],
                [1, "read", 2, 2, 7, "TimeoutError"],
                [2, "send", 3, 3, 8, "TimeoutError"],
                [3, "read", 9, 9, 14, "TimeoutError"],
            ],
            "tcp": [
                [1.05, 1.1, 2000],
                [None, None, None],
                [3.1, None, 2001],
                [9.1, 9.2, 2000],
            ],
        }
        metrics = timing(raw, {2000: deque([1.2, 9.3]), 2001: deque([3.15])})
        self.assertEqual(metrics["failures"], {"connect": 1, "send": 1, "reply": 1})
        self.assertEqual(metrics["after_accept_ok_ms"], [200.0] * 3)
        self.assertEqual(raw["tcp"][-1][-1], 9.3)
        with self.assertRaises(ValueError):
            timing({"requests": raw["requests"][:1], "tcp": [[1.05, 1.1, 2000]]}, {})
