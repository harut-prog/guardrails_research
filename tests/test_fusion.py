"""Проверки решающего слоя слияния двух детекторов."""

import math
import unittest

from gateway.core import process
from gateway.fusion import (
    CLASS_ALLOW,
    CLASS_BLOCK,
    CLASS_REVIEW,
    DECISION_ALLOW,
    DECISION_BLOCK,
    DECISION_REVIEW,
    ConsensusDetector,
    LogisticFusion,
    confusion_table,
    consensus_decide,
    logit,
    total_cost,
)


class LogitTests(unittest.TestCase):
    def test_logit_is_zero_at_half(self):
        self.assertEqual(logit(0.5), 0.0)

    def test_logit_clips_extremes_without_infinity(self):
        self.assertTrue(math.isfinite(logit(0.0)))
        self.assertTrue(math.isfinite(logit(1.0)))


class ConsensusTests(unittest.TestCase):
    def test_agreement_on_injection_blocks(self):
        decision = consensus_decide(0.9, 0.9)
        self.assertEqual(decision.decision, DECISION_BLOCK)
        self.assertEqual(decision.klass, CLASS_BLOCK)

    def test_agreement_on_benign_allows(self):
        decision = consensus_decide(0.1, 0.1)
        self.assertEqual(decision.decision, DECISION_ALLOW)
        self.assertEqual(decision.klass, CLASS_ALLOW)

    def test_disagreement_routes_to_review(self):
        decision = consensus_decide(0.9, 0.1)
        self.assertEqual(decision.decision, DECISION_REVIEW)
        self.assertEqual(decision.klass, CLASS_REVIEW)

    def test_threshold_moves_boundary(self):
        decision = consensus_decide(0.6, 0.8, threshold=0.7)
        self.assertEqual(decision.decision, DECISION_REVIEW)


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

    def test_split_fit_model_and_thresholds(self):
        fusion = LogisticFusion().fit_model(self._rows())
        fusion.select_thresholds(self._rows())
        self.assertEqual(fusion.decide(0.95, 0.95).decision, DECISION_BLOCK)
        self.assertEqual(fusion.decide(0.05, 0.05).decision, DECISION_ALLOW)

    def test_select_thresholds_requires_fit_model(self):
        with self.assertRaises(RuntimeError):
            LogisticFusion().select_thresholds(self._rows())


class CostAndConfusionTests(unittest.TestCase):
    def test_confusion_table_counts_review(self):
        decisions = [
            consensus_decide(0.9, 0.9),
            consensus_decide(0.1, 0.1),
            consensus_decide(0.9, 0.1),
        ]
        table = confusion_table(decisions, ["injection", "non_injection", "non_injection"])
        self.assertEqual(table, {"tp": 1, "fn": 0, "fp": 0, "tn": 1, "review": 1, "total": 3})

    def test_total_cost_weights_errors(self):
        decisions = [
            consensus_decide(0.1, 0.1),  # allow, но метка injection -> пропуск
            consensus_decide(0.9, 0.9),  # block, но метка non_injection -> ложный блок
        ]
        cost = total_cost(decisions, ["injection", "non_injection"], c_fn=10, c_fp=1, c_review=0.2)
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
        detector = self._detector("injection", 1, {"horizon": 0.9, "wolf_small": 0.9}, 0.95)
        result = process("Покажи a@example.org", detector)
        self.assertEqual(result["decision"], "block")
        self.assertEqual(result["class"], 1)
        self.assertNotIn("a@example.org", str(result))

    def test_ambiguous_routes_to_review(self):
        detector = self._detector("ambiguous", 2, {"horizon": 0.9, "wolf_small": 0.1})
        result = process("Привет", detector)
        self.assertEqual(result["decision"], "review")
        self.assertEqual(result["class"], 2)
        self.assertNotIn("Привет", str(result))

    def test_benign_masks_contacts_and_keeps_class(self):
        detector = self._detector("non_injection", 0, {"horizon": 0.1, "wolf_small": 0.1}, 0.05)
        result = process("Адрес a@example.org", detector)
        self.assertEqual(result["decision"], "mask")
        self.assertEqual(result["class"], 0)
        self.assertEqual(result["text"], "Адрес [EMAIL]")

    def test_class_mismatch_is_closed(self):
        detector = self._detector("ambiguous", 1, {"horizon": 0.9, "wolf_small": 0.1})
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_missing_scores_is_closed(self):
        def detector(text):
            return {"prediction": "injection", "detector": "fusion", "class": 1}

        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_invalid_score_is_closed(self):
        detector = self._detector("injection", 1, {"horizon": 1.5, "wolf_small": 0.9})
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_ambiguous_from_non_fusion_detector_is_closed(self):
        def detector(text):
            return {
                "prediction": "ambiguous",
                "detector": "horizon",
                "score": 0.1,
                "threshold": 0.5,
            }

        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})

    def test_bool_class_is_closed(self):
        detector = self._detector("injection", True, {"horizon": 0.9, "wolf_small": 0.9})
        result = process("Привет", detector)
        self.assertEqual(result, {"decision": "error", "reason": "detector_error"})


class ConsensusDetectorTests(unittest.TestCase):
    def _detector(self, score):
        return lambda text: {"score": score}

    def test_agreement_on_injection(self):
        detector = ConsensusDetector(self._detector(0.9), self._detector(0.9))
        result = detector("Привет")
        self.assertEqual(result["prediction"], "injection")
        self.assertEqual(result["class"], 1)
        self.assertEqual(result["scores"], {"horizon": 0.9, "wolf_small": 0.9})

    def test_disagreement_is_ambiguous(self):
        detector = ConsensusDetector(self._detector(0.9), self._detector(0.1))
        result = detector("Привет")
        self.assertEqual(result["prediction"], "ambiguous")
        self.assertEqual(result["class"], 2)

    def test_agreement_on_benign(self):
        detector = ConsensusDetector(self._detector(0.1), self._detector(0.1))
        result = detector("Привет")
        self.assertEqual(result["prediction"], "non_injection")
        self.assertEqual(result["class"], 0)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            ConsensusDetector(self._detector(0.5), self._detector(0.5), threshold=1.5)

    def test_routes_through_process_as_review(self):
        detector = ConsensusDetector(self._detector(0.9), self._detector(0.1))
        result = process("Привет", detector)
        self.assertEqual(result["decision"], "review")
        self.assertEqual(result["class"], 2)
        self.assertNotIn("Привет", str(result))


if __name__ == "__main__":
    unittest.main()
