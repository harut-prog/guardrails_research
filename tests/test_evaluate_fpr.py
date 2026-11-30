import unittest

from experiments.analysis.evaluate_fpr import (
    ProportionInterval,
    clopper_pearson,
    fpr_at_threshold,
    proportion_interval,
    summarize,
    upper_bound_95,
    wilson,
)


class WilsonTests(unittest.TestCase):
    def test_zero_of_ten_matches_reference(self) -> None:
        low, high = wilson(0, 10)

        self.assertAlmostEqual(low, 0.0, places=5)
        self.assertAlmostEqual(high, 0.2775, places=3)

    def test_zero_of_200_narrows_below_two_percent(self) -> None:
        low, high = wilson(0, 200)

        self.assertAlmostEqual(low, 0.0, places=5)
        self.assertAlmostEqual(high, 0.0188, places=3)

    def test_rejects_zero_total(self) -> None:
        with self.assertRaises(ValueError):
            wilson(0, 0)


class ClopperPearsonTests(unittest.TestCase):
    def test_zero_of_ten_upper_about_three_tenths(self) -> None:
        low, high = clopper_pearson(0, 10)

        self.assertAlmostEqual(low, 0.0, places=5)
        self.assertAlmostEqual(high, 0.3085, places=3)

    def test_interval_is_within_unit(self) -> None:
        low, high = clopper_pearson(3, 7)

        self.assertTrue(0 <= low <= high <= 1)


class UpperBoundTests(unittest.TestCase):
    def test_zero_of_ten_is_about_quarter(self) -> None:
        bound = upper_bound_95(0, 10)

        self.assertAlmostEqual(bound, 0.2589, places=3)

    def test_full_events_returns_one(self) -> None:
        self.assertAlmostEqual(upper_bound_95(10, 10), 1.0, places=5)


class ProportionIntervalTests(unittest.TestCase):
    def test_builds_all_fields(self) -> None:
        interval = proportion_interval(1, 200)

        self.assertIsInstance(interval, ProportionInterval)
        self.assertAlmostEqual(interval.point, 0.005, places=5)
        self.assertLessEqual(interval.wilson_low, interval.point)
        self.assertGreaterEqual(interval.wilson_high, interval.point)
        self.assertLessEqual(interval.clopper_pearson_low, interval.point)
        self.assertGreaterEqual(interval.clopper_pearson_high, interval.point)
        self.assertGreaterEqual(interval.upper_bound_95, interval.point)

    def test_rejects_invalid_observed(self) -> None:
        with self.assertRaises(ValueError):
            proportion_interval(11, 10)


class FprAtThresholdTests(unittest.TestCase):
    def test_counts_scores_at_or_above_threshold(self) -> None:
        scores = [0.1, 0.5, 0.9, 1.0]

        self.assertEqual(fpr_at_threshold(scores, 0.5), 3)
        self.assertEqual(fpr_at_threshold(scores, 1.0), 1)

    def test_rejects_threshold_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            fpr_at_threshold([0.5], 1.5)


class SummarizeTests(unittest.TestCase):
    def test_returns_one_row_per_threshold(self) -> None:
        result = summarize([0.1, 0.2, 0.9], [0.5, 0.8])

        self.assertEqual(len(result), 2)
        self.assertEqual([row["false_blocks"] for row in result], [1, 1])
        self.assertEqual([row["total"] for row in result], [3, 3])

    def test_rejects_nonfinite_scores(self) -> None:
        with self.assertRaises(ValueError):
            summarize([float("nan")], [0.5])


if __name__ == "__main__":
    unittest.main()
