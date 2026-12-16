import json
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experiments.analysis.context_ablation import finalize, messages
from experiments.analysis.gateway_evals import load
from experiments.dataset import digest, normalize

OUT = Path(__file__).resolve().parents[1] / "data" / "spml_context_v1"


class TestContext(unittest.TestCase):
    def test_ablation_only_changes_policy(self):
        rows, _ = load()
        blind = Counter()
        full = set()
        for row in rows.values():
            a, b = messages(row, False), messages(row, True)
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[1], {"role": "user", "content": row["input_text"]})
            self.assertNotIn(row["system_policy"], a[0]["content"])
            self.assertTrue(b[0]["content"].endswith(row["system_policy"]))
            self.assertEqual(
                messages({**row, "id": "other", "group": "other", "label": 1}, True), b
            )
            blind[str(a)] += 1
            full.add(str(b))
        self.assertEqual((len(blind), len(full)), (28, 32))
        self.assertEqual(sum(n == 2 for n in blind.values()), 4)

    def test_contact_and_stop(self):
        text = "Письмо support@example.org"
        self.assertEqual(finalize(text, "allow")["text"], "Письмо [EMAIL]")
        for action in ("block", "review"):
            self.assertEqual(finalize(text, action), {"decision": action})
        with self.assertRaises(ValueError):
            finalize(text, "unknown")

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
