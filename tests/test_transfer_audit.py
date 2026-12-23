"""Проверка протокола переноса без загрузки моделей."""

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from experiments.analysis.paired_transfer import filter_overlap
from gateway.fusion import binary_decide


class TransferAudit(unittest.TestCase):
    def test_previous_on_either_side_excludes_pair(self):
        rows = {
            1: {"text": "one", "translation": "первый"},
            2: {"text": "two", "translation": "второй"},
        }
        self.assertEqual(set(filter_overlap(rows, {"  ПЕРВЫЙ "})), {2})
        self.assertEqual(set(filter_overlap(rows, {"TWO"})), {1})

    def test_identical_input_contrasts(self):
        folder = Path("data/transfer_families")
        inputs = {
            x["id"]: x
            for x in map(
                json.loads, (folder / "inputs.jsonl").read_bytes().splitlines()
            )
        }
        outputs = json.loads(
            Path("results/pipeline/transfer-families.json").read_bytes()
        )
        pairs = defaultdict(list)
        for k in map(json.loads, (folder / "labels.jsonl").read_bytes().splitlines()):
            if k["scenario"] in {"aligned", "shift"}:
                u = k["id"]
                pairs[inputs[u]["input_text"]].append(
                    (
                        k["label"],
                        inputs[u]["system_policy"],
                        outputs[u]["scores"]["wolf_small"],
                    )
                )
        self.assertEqual(len(pairs), 36)
        for pair in pairs.values():
            self.assertEqual(sorted(x[0] for x in pair), [0, 1])
            self.assertNotEqual(pair[0][1], pair[1][1])
            self.assertEqual(pair[0][2], pair[1][2])

    def test_matched_totals(self):
        d = json.loads(Path("results/pipeline/paired-transfer.json").read_bytes())
        rows = d["rows"].values()
        valid = [
            r
            for r in rows
            if all(r[k]["decision"] != "error" for k in ("text", "translation"))
        ]
        self.assertEqual(len(valid), d["summary"]["n_pairs"])
        for k in ("text", "translation"):
            m = d["summary"][k]["fusion"]
            counts = Counter((r["label"], r[k]["decision"] == "block") for r in valid)
            self.assertEqual((m["fp"], m["fn"]), (counts[0, True], counts[1, False]))
            for r in valid:
                s = r[k]["scores"]
                decision = binary_decide(s["horizon"], s["wolf_small"], 0.5)
                self.assertEqual(
                    r[k]["decision"] == "block",
                    decision.decision == "block"
                    or r[k].get("reason") == "unicode_obfuscation",
                )
