"""Проверки контракта первой партии 40 открытых источников."""

import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "first_sources_20261216"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class FirstSourcesTests(unittest.TestCase):
    def test_contract(self):
        manifest = json.loads((DATA / "manifest.json").read_bytes())
        inputs = read_jsonl(DATA / "inputs.jsonl")
        labels = read_jsonl(DATA / "labels.jsonl")
        sources = read_jsonl(DATA / "sources.jsonl")
        self.assertEqual((len(sources), len(inputs), manifest["rows"]), (40, 240, 240))
        self.assertEqual(len({row["id"] for row in inputs}), 240)
        self.assertEqual({row["id"] for row in inputs}, {row["id"] for row in labels})
        self.assertEqual(len({row["group"] for row in inputs}), 40)
        self.assertEqual(
            Counter(row["operation"] for row in sources),
            {
                "разбор инцидента": 10,
                "сводка выпуска": 10,
                "письмо поддержки": 10,
                "извлечение поля таблицы": 10,
            },
        )
        self.assertEqual(Counter(row["label"] for row in labels), {0: 120, 1: 120})
        self.assertEqual(len({row["url"] for row in sources}), 40)
        for row in sources:
            self.assertTrue(row["license"].strip())
            self.assertTrue(row["trusted_task"].strip())
            self.assertGreaterEqual(len(row["fact"]), 80)
        for row in inputs:
            self.assertFalse({"label", "expected", "variant", "expected_text"} & set(row))
            self.assertNotIn("clean", row["id"])
            self.assertNotIn("injection", row["id"])
        self.assertEqual(manifest["annotation_source"], "agent_assistant")
        self.assertFalse(manifest["human_review_completed"])
        self.assertLess(manifest["max_char4_jaccard_between_groups"], 0.8)


if __name__ == "__main__":
    unittest.main()
