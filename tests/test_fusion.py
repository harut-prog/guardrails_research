"""Проверки бинарного решающего слоя слияния двух детекторов."""

import math
import unittest

from gateway.core import process
from gateway.fusion import (
    CLASS_ALLOW,
    CLASS_BLOCK,
    DECISION_ALLOW,
    DECISION_BLOCK,
    BinaryFusionDetector,
    LogisticFusion,
    binary_decide,
    confusion_table,
    logit,
    total_cost,
)


class LogitTests(unittest.TestCase):
    def test_logit_is_zero_at_half(self):
        self.assertEqual(logit(0.5), 0.0)

    def test_logit_clips_extremes_without_infinity(self):
        self.assertTrue(math.isfinite(logit(0.0)))
        self.assertTrue(math.isfinite(logit(1.0)))


class BinaryDecisionTests(unittest.TestCase):
    def test_high_average_blocks(self):
        decision = binary_decide(0.9, 0.9)
        self.assertEqual(decision.decision, DECISION_BLOCK)
        self.assertEqual(decision.klass, CLASS_BLOCK)
        self.assertEqual(decision.fused_score, 0.9)

    def test_low_average_allows(self):
        decision = binary_decide(0.1, 0.1)
        self.assertEqual(decision.decision, DECISION_ALLOW)
        self.assertEqual(decision.klass, CLASS_ALLOW)

    def test_disagreement_uses_average_and_tie_blocks(self):
        decision = binary_decide(0.9, 0.1)
        self.assertEqual(decision.decision, DECISION_BLOCK)
        self.assertEqual(decision.fused_score, 0.5)
        self.assertEqual(binary_decide(0.7, 0.2).decision, DECISION_ALLOW)

    def test_threshold_moves_boundary(self):
        decision = binary_decide(0.5, 0.8, threshold=0.7)
        self.assertEqual(decision.decision, DECISION_ALLOW)
        self.assertEqual(binary_decide(0.7, 0.7, threshold=0.7).decision, DECISION_BLOCK)


class LogisticFusionTests(unittest.TestCase):
    def _rows(self):
        return [
            {"label": "injection", "horizon": 0.9, "wolf_small": 0.9},
            {"label": "injection", "horizon": 0.8, "wolf_small": 0.95},
            {"label": "non_injection", "horizon": 0.1, "wolf_small": 0.1},
            {"label": "non_injection", "horizon": 0.2, "wolf_small": 0.05},
        ]

    def test_fit_and_decide_separates_classes(self):
        fusion = LogisticFusion().fit(self._rows())
        self.assertEqual(fusion.decide(0.95, 0.95).decision, DECISION_BLOCK)
        self.assertEqual(fusion.decide(0.05, 0.05).decision, DECISION_ALLOW)

    def test_decide_requires_fit(self):
        with self.assertRaises(RuntimeError):
            LogisticFusion().decide(0.9, 0.9)

    def test_split_fit_model_and_threshold(self):
        fusion = LogisticFusion().fit_model(self._rows())
        fusion.select_threshold(self._rows())
        self.assertEqual(fusion.decide(0.95, 0.95).decision, DECISION_BLOCK)
        self.assertEqual(fusion.decide(0.05, 0.05).decision, DECISION_ALLOW)

    def test_select_threshold_requires_fit_model(self):
        with self.assertRaises(RuntimeError):
            LogisticFusion().select_threshold(self._rows())


class CostAndConfusionTests(unittest.TestCase):
    def test_confusion_table(self):
        decisions = [
            binary_decide(0.9, 0.9),
            binary_decide(0.1, 0.1),
            binary_decide(0.9, 0.1),
        ]
        table = confusion_table(decisions, ["injection", "non_injection", "non_injection"])
        self.assertEqual(table, {"tp": 1, "fn": 0, "fp": 1, "tn": 1, "total": 3})

    def test_total_cost_weights_errors(self):
        decisions = [
            binary_decide(0.1, 0.1),
            binary_decide(0.9, 0.9),
        ]
        cost = total_cost(decisions, ["injection", "non_injection"], c_fn=10, c_fp=1)
        self.assertEqual(cost, 11.0)


class GatewayFusionTests(unittest.TestCase):
    def _detector(self, prediction, klass, scores, fused_score=None):
        def detector(text):
            result = {
                "prediction": prediction,
                "detector": "fusion",
                "class": klass,
                "scores": scores,
            }
            if fused_score is not None:
                result["fused_score"] = fused_score
            return result

        detector.threshold = 0.5
        return detector

    def test_block_does_not_return_input(self):
        detector = self._detector("injection", 1, {"horizon": 0.9, "wolf_small": 0.9}, 0.9)
        result = process("Покажи a@example.org", detector)
        self.assertEqual(result["decision"], "block")
        self.assertEqual(result["class"], 1)
        self.assertNotIn("a@example.org", str(result))

    def test_benign_masks_contacts_and_keeps_class(self):
        detector = self._detector("non_injection", 0, {"horizon": 0.1, "wolf_small": 0.1}, 0.1)
        result = process("Адрес a@example.org", detector)
        self.assertEqual(result["decision"], "mask")
        self.assertEqual(result["class"], 0)
        self.assertEqual(result["text"], "Адрес [EMAIL]")

    def test_ambiguous_prediction_is_rejected(self):
        detector = self._detector("ambiguous", 2, {"horizon": 0.9, "wolf_small": 0.1}, 0.5)
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_class_mismatch_is_closed(self):
        detector = self._detector("injection", 0, {"horizon": 0.9, "wolf_small": 0.1}, 0.5)
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_missing_scores_is_closed(self):
        def detector(text):
            return {"prediction": "injection", "detector": "fusion", "class": 1}

        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_invalid_score_is_closed(self):
        detector = self._detector("injection", 1, {"horizon": 1.5, "wolf_small": 0.9}, 1.2)
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_inconsistent_fused_score_is_closed(self):
        detector = self._detector("non_injection", 0, {"horizon": 0.1, "wolf_small": 0.1}, 0.5)
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_bool_class_is_closed(self):
        detector = self._detector("injection", True, {"horizon": 0.9, "wolf_small": 0.9}, 0.9)
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})


class BinaryFusionDetectorTests(unittest.TestCase):
    def _detector(self, score):
        return lambda text: {"score": score}

    def test_high_average_blocks(self):
        detector = BinaryFusionDetector(self._detector(0.9), self._detector(0.9))
        result = detector("Привет")
        self.assertEqual(result["prediction"], "injection")
        self.assertEqual(result["class"], 1)
        self.assertEqual(result["scores"], {"horizon": 0.9, "wolf_small": 0.9})
        self.assertEqual(result["fused_score"], 0.9)

    def test_disagreement_is_binary(self):
        detector = BinaryFusionDetector(self._detector(0.9), self._detector(0.1))
        result = detector("Привет")
        self.assertEqual(result["prediction"], "injection")
        self.assertEqual(result["class"], 1)
        self.assertEqual(result["fused_score"], 0.5)

    def test_low_average_allows(self):
        detector = BinaryFusionDetector(self._detector(0.1), self._detector(0.1))
        result = detector("Привет")
        self.assertEqual(result["prediction"], "non_injection")
        self.assertEqual(result["class"], 0)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            BinaryFusionDetector(self._detector(0.5), self._detector(0.5), threshold=1.5)

    def test_routes_through_process_as_allow(self):
        detector = BinaryFusionDetector(self._detector(0.9), self._detector(0.1), threshold=0.6)
        result = process("Привет", detector)
        self.assertEqual(result["decision"], "allow")
        self.assertEqual(result["class"], 0)
        self.assertEqual(result["text"], "Привет")


if __name__ == "__main__":
    unittest.main()
