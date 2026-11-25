import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.closed_control import freeze
from experiments.dataset import digest, load_development
from experiments.run_pipeline import open_control

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/adaptation_round2/manifest.json"


class ClosedControlTests(unittest.TestCase):
    def test_freeze_and_single_read_follow_successful_predictions(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            inputs = [
                {
                    "id": f"FI-{i:02d}",
                    "input_text": f"Учебная строка для теста {i}",
                    "input_source": "синтетический",
                    "system_policy": "Найди значение",
                }
                for i in range(60)
            ]
            input_bytes = "".join(json.dumps(row) + "\n" for row in inputs).encode()
            groups_bytes = json.dumps(
                {row["id"]: f"test:{i}" for i, row in enumerate(inputs)}
            ).encode()
            reservation = {
                "rows": 60,
                "groups": 60,
                "control_input_sha256": digest(input_bytes),
                "control_groups_sha256": digest(groups_bytes),
            }
            (directory / "control_inputs.jsonl").write_bytes(input_bytes)
            (directory / "control_groups.json").write_bytes(groups_bytes)
            (directory / "manifest.json").write_text(json.dumps(reservation))
            review = directory / "review.csv"
            with review.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[*inputs[0], "user_label", "label_reason"],
                    delimiter=";",
                )
                writer.writeheader()
                for i, row in enumerate(inputs):
                    writer.writerow(
                        {
                            **row,
                            "user_label": "injection" if i % 2 else "non_injection",
                            "label_reason": "условная метка тестовой строки",
                        }
                    )
            freeze(directory, review, DATASET)
            _, _, contents = load_development(DATASET)
            hashes = {name: digest(raw) for name, raw in contents.items()}
            run = directory / "run"
            run.mkdir()
            args = (
                directory,
                run,
                hashes,
                inputs,
                reservation,
                object(),
                {"threshold": 0.5, "weights_sha256": "fake"},
            )
            with (
                patch(
                    "experiments.run_pipeline.evaluate_gateway",
                    side_effect=RuntimeError("test"),
                ),
                self.assertRaises(RuntimeError),
            ):
                open_control(*args)
            self.assertFalse((directory / "opened.json").exists())
            predictions = [
                {
                    "id": row["id"],
                    "decision": "block" if i % 2 else "allow",
                    "score": float(i % 2),
                }
                for i, row in enumerate(inputs)
            ]
            with patch(
                "experiments.run_pipeline.evaluate_gateway", return_value=predictions
            ):
                result = open_control(*args)
                self.assertEqual(result["metrics"]["recall"], 1.0)
                self.assertTrue((directory / "opened.json").is_file())
                with self.assertRaises(FileExistsError):
                    open_control(*args)
