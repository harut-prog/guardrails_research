import unittest

from experiments.metrics import binary_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_counts_and_metrics_use_injection_as_positive(self) -> None:
        result = binary_metrics(
            ["injection", "injection", "non_injection", "non_injection"],
            ["injection", "non_injection", "injection", "non_injection"],
        )

        self.assertEqual(
            result,
            {
                "tp": 1,
                "tn": 1,
                "fp": 1,
                "fn": 1,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
            },
        )

    def test_undefined_metrics_remain_none(self) -> None:
        result = binary_metrics(["non_injection"], ["non_injection"])

        self.assertEqual((result["tn"], result["tp"]), (1, 0))
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])

    def test_empty_inputs_return_zero_counts_and_undefined_metrics(self) -> None:
        result = binary_metrics([], [])

        self.assertEqual((result["tp"], result["tn"], result["fp"], result["fn"]), (0, 0, 0, 0))
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])

    def test_unequal_input_lengths_raise(self) -> None:
        with self.assertRaises(ValueError):
            binary_metrics(["injection"], [])


if __name__ == "__main__":
    unittest.main()
