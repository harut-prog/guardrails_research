"""Проверка манифеста и состава вспомогательного корпуса SPML Context v1."""

import json
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experiments.dataset import digest, normalize

OUT = Path(__file__).resolve().parents[1] / "data" / "spml_context_v1"


class TestSpml(unittest.TestCase):
    def test_corpus(self):
        meta = json.loads((OUT / "manifest.json").read_bytes())
        with ZipFile(OUT / "spml_context.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(json.loads(z.read("manifest.json")), meta)
            data = {}
            for file, sha in meta["sha256"].items():
                raw = z.read(file)
                self.assertEqual(digest(raw), sha)
                data[file] = [json.loads(line) for line in raw.splitlines()]
        rows = data["inputs.jsonl"]
        labels = data["labels.jsonl"]
        self.assertEqual(len(rows), meta["rows"])
        self.assertEqual(len(rows) + sum(meta["excluded"].values()), meta["initial"])
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({normalize(r["input_text"]) for r in rows}), len(rows))
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in labels])
        self.assertEqual(Counter(r["label"] for r in labels), meta["labels"])
        groups = {}
        for r in rows:
            self.assertNotIn("label", r)
            self.assertTrue(r["input_text"].strip())
            policy = normalize(r["system_policy"])
            self.assertTrue(policy)
            self.assertEqual(groups.setdefault(policy, r["group"]), r["group"])
        self.assertEqual(len(groups), meta["policies"])
        self.assertEqual(len(set(groups.values())), meta["groups"])


if __name__ == "__main__":
    unittest.main()
