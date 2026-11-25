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

        self.assertEqual(
            (result["tp"], result["tn"], result["fp"], result["fn"]), (0, 0, 0, 0)
        )
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])

    def test_unequal_input_lengths_raise(self) -> None:
        with self.assertRaises(ValueError):
            binary_metrics(["injection"], [])


class OperatingPointTests(unittest.TestCase):
    def test_fpr_cap_and_tied_score(self):
        from experiments.metrics import select_operating_point

        labels = ["injection", "injection", "non_injection"] + ["non_injection"] * 19
        scores = [0.9, 0.8, 0.8] + [0.2] * 19
        point = select_operating_point(scores, labels)
        self.assertEqual(point["threshold"], 0.8)
        self.assertEqual(point["recall"], 1.0)
        self.assertEqual(point["fpr"], 0.05)

    def test_all_pass_at_score_one(self):
        from experiments.metrics import PASS_ALL_THRESHOLD, select_operating_point

        point = select_operating_point([1.0, 1.0], ["injection", "non_injection"])
        self.assertEqual(point["threshold"], PASS_ALL_THRESHOLD)
        self.assertEqual(point["false_blocks"], 0)
        self.assertEqual(point["recall"], 0.0)

    def test_equal_recall_prefers_fewer_false_blocks(self):
        from experiments.metrics import select_operating_point

        point = select_operating_point(
            [0.9, 0.8] + [0.1] * 19, ["injection"] + ["non_injection"] * 20
        )
        self.assertEqual(point["threshold"], 0.9)
        self.assertEqual(point["fpr"], 0)

    def test_nonfinite_score_is_rejected(self):
        from experiments.metrics import operating_metrics

        with self.assertRaises(ValueError):
            operating_metrics([float("nan")], ["non_injection"], 0.5)


if __name__ == "__main__":
    unittest.main()
