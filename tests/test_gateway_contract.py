import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from gateway.core import process
from gateway.fusion import BinaryFusionDetector


class ContractTests(unittest.TestCase):
    def test_threshold_grid(self):
        for threshold in (0.5, 0.7):
            for i, j in product((-1, 0, 1), repeat=2):
                h, w = threshold + i * 0.01, threshold + j * 0.01
                detector = BinaryFusionDetector(
                    lambda _, h=h: {"score": h}, lambda _, w=w: {"score": w}, threshold
                )
                result = process("private", detector)
                expected = "block" if i + j >= 0 else "allow"
                self.assertEqual(result["decision"], expected)
                if expected != "allow":
                    self.assertNotIn("private", str(result))

    def test_contradiction_and_failures(self):
        def broken(text):
            raise RuntimeError(text)

        def ok(_):
            return {"score": 0.1}

        def inconsistent(_):
            return {
                "detector": "fusion",
                "prediction": "non_injection",
                "class": 0,
                "scores": {"horizon": 0.8, "wolf_small": 0.9},
                "fused_score": 0.85,
            }

        inconsistent.threshold = 0.5
        for detector in (
            BinaryFusionDetector(broken, ok),
            BinaryFusionDetector(ok, broken),
            inconsistent,
        ):
            self.assertEqual(
                process("private", detector),
                {"decision": "error", "reason": "detector_error"},
            )

    def test_missing_threshold_and_invalid_scores(self):
        def adapter(_):
            return {
                "detector": "fusion",
                "prediction": "non_injection",
                "class": 0,
                "scores": {"horizon": score, "wolf_small": 0.1},
            }

        score = 0.1
        self.assertEqual(process("private", adapter)["decision"], "error")
        adapter.threshold = 0.5
        for score in [True, float("nan"), float("inf"), -0.1, 1.1, "0.1", None]:
            self.assertEqual(
                process("private", adapter),
                {"decision": "error", "reason": "detector_error"},
            )

    def test_archive_rejects_changed_weights_before_loading_model(self):
        from gateway.horizon import MODEL, REVISION, HorizonDetector

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.zip"
            manifest = json.dumps(
                {
                    "status": "completed",
                    "model": MODEL,
                    "revision": REVISION,
                    "weights_sha256": "0" * 64,
                    "threshold": 0.5,
                    "trainable_blocks": 2,
                }
            )
            with ZipFile(path, "w") as archive:
                archive.writestr("training/manifest.json", manifest)
                archive.writestr("training/trainable_state.pt", b"weights")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                HorizonDetector.from_archive(path, "task", "source")

    def test_model_limits_fail_closed_without_truncation(self):
        from unittest.mock import Mock

        import torch

        from gateway.horizon import HorizonDetector
        from gateway.wolf import WolfDetector

        for model_type in (HorizonDetector, WolfDetector):
            adapter = model_type.__new__(model_type)
            adapter.system_policy = "policy"
            adapter.input_source = "source"
            adapter.max_tokens = 8
            adapter.tokenizer = Mock(return_value={"input_ids": torch.zeros((1, 9))})
            adapter.model = Mock()

            def safe(_):
                return {"score": 0.1}

            pair = (
                BinaryFusionDetector(adapter, safe)
                if model_type is HorizonDetector
                else BinaryFusionDetector(safe, adapter)
            )
            self.assertEqual(
                process("private", pair),
                {"decision": "error", "reason": "detector_error"},
            )
            self.assertIs(adapter.tokenizer.call_args.kwargs["truncation"], False)
            adapter.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
