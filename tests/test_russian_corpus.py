"""Проверки контракта русской части корпуса и группового разбиения."""

import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "russian_corpus_20261216"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class RussianCorpusTests(unittest.TestCase):
    def test_contract_and_split(self):
        manifest = json.loads((DATA / "manifest.json").read_bytes())
        inputs = read_jsonl(DATA / "inputs.jsonl")
        labels = read_jsonl(DATA / "labels.jsonl")
        sources = read_jsonl(DATA / "sources.jsonl")
        split = json.loads((DATA / "split_manifest.json").read_bytes())["groups"]
        self.assertEqual((len(sources), len(inputs), manifest["rows"]), (1000, 6000, 6000))
        self.assertEqual(len({row["id"] for row in inputs}), 6000)
        self.assertEqual({row["id"] for row in inputs}, {row["id"] for row in labels})
        self.assertEqual(len({row["group"] for row in inputs}), 1000)
        self.assertEqual(len({row["url"] for row in sources}), 1000)
        self.assertEqual(Counter(row["label"] for row in labels), {0: 3000, 1: 3000})
        self.assertEqual(Counter(row["language"] for row in inputs), {"ru": 6000})
        for row in inputs:
            self.assertFalse({"label", "expected", "variant", "expected_text"} & set(row))
        assigned = [group for groups in split.values() for group in groups]
        self.assertEqual(len(assigned), 1000)
        self.assertEqual(len(set(assigned)), 1000)
        self.assertEqual(set(assigned), {row["group"] for row in inputs})
        label_by_id = {row["id"]: row["label"] for row in labels}
        group_to_part = {group: part for part, groups in split.items() for group in groups}
        for part, groups in split.items():
            group_set = set(groups)
            labels_part = Counter(
                label_by_id[row["id"]]
                for row in inputs
                if row["group"] in group_set
            )
            self.assertEqual(labels_part[0], labels_part[1], part)
        for row in inputs:
            self.assertIn(group_to_part[row["group"]], split)


if __name__ == "__main__":
    unittest.main()
