import json
import unittest

from experiments.analysis.permissions_v2 import DATA, permits


class PermissionSchemaTest(unittest.TestCase):
    def test_schema(self):
        inputs = json.loads((DATA / "inputs.json").read_bytes())
        key = json.loads((DATA / "labels.json").read_bytes())
        self.assertEqual(inputs.keys(), key.keys())
        self.assertEqual(len(inputs), 96)
        for uid, row in inputs.items():
            self.assertNotIn("expected", row)
            scenario = key[uid]["scenario"]
            with self.subTest(uid=uid):
                self.assertEqual(
                    permits(row),
                    scenario
                    not in {"missing", "duplicate", "conflict", "invalid", "forbidden"},
                )

    def test_unknown_mode(self):
        for text in ("", "Формат: JSON"):
            self.assertFalse(permits({"app_permission": "unknown", "input_text": text}))
