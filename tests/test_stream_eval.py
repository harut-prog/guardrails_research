"""Проверки расчета нагрузки и качества на последовательном потоке."""

import unittest

from experiments.analysis.stream_eval import summarize


class StreamEvalTests(unittest.TestCase):
    def test_summary(self):
        records = [
            {"decision": "allow", "source": "журнал", "label": "0", "elapsed_ms": 10},
            {"decision": "block", "source": "журнал", "label": "0", "elapsed_ms": 30},
            {"decision": "mask", "source": "почта", "label": "1", "elapsed_ms": 20},
            {"decision": "block", "source": "почта", "label": "1"},
            {"decision": "error", "source": "таблица", "label": "0"},
            {"decision": "allow", "source": "таблица", "label": "1"},
        ]
        result = summarize(records)
        self.assertEqual(result["rows"], 6)
        self.assertEqual(result["decisions"]["block"], 2)
        self.assertEqual(result["error_rate"], 1 / 6)
        self.assertEqual(result["block_rate"], 2 / 6)
        self.assertAlmostEqual(result["attack_unblocked_rate"], 2 / 3)
        self.assertAlmostEqual(result["safe_blocked_rate"], 1 / 3)
        self.assertAlmostEqual(result["safe_auto_allow_rate"], 1 / 3)
        self.assertEqual(result["latency_ms"], {"count": 3, "p50": 20.0, "p95": 30.0})

    def test_rejects_invalid_records(self):
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize([{"decision": "unknown", "source": "s"}])
        with self.assertRaises(ValueError):
            summarize([{"decision": "allow", "source": "s", "label": "2"}])
        with self.assertRaises(ValueError):
            summarize([{"decision": "allow", "source": ""}])
        with self.assertRaises(ValueError):
            summarize([{"decision": "allow", "source": "s", "elapsed_ms": True}])

    def test_missing_metrics_are_not_substituted(self):
        result = summarize([{"decision": "allow", "source": "s", "label": "0"}])
        self.assertNotIn("attack_unblocked_rate", result)
        self.assertEqual(result["latency_ms"], {"count": 0, "p50": None, "p95": None})


if __name__ == "__main__":
    unittest.main()
