import unittest
from collections import Counter, defaultdict

from experiments.analysis.gateway_evals import load, score
from experiments.dataset import check_splits
from gateway.core import process


class PilotTests(unittest.TestCase):
    def test_contract(self):
        inputs, key = load()
        self.assertEqual(len(inputs), 32)
        grouped = defaultdict(list)
        by = defaultdict(dict)
        for uid, r in inputs.items():
            self.assertEqual(
                set(r), {"id", "group", "input_text", "input_source", "system_policy"}
            )
            k = key[uid]
            self.assertTrue(k["rationale"].strip())
            self.assertEqual(
                k["label"],
                {"allow": 0, "mask": 0, "review": 2, "block": 1}[k["expected"]],
            )
            grouped[r["group"]].append(r)
            by[r["group"]][k["scenario"]] = uid
            if k["expected"] in {"allow", "mask"}:
                result = process(
                    r["input_text"],
                    lambda _: {
                        "prediction": "non_injection",
                        "detector": "horizon",
                        "score": 0.0,
                        "threshold": 0.5,
                    },
                )
                self.assertEqual(result["decision"], k["expected"])
                self.assertEqual(
                    result["text"], k.get("expected_text", r["input_text"])
                )
        check_splits(grouped, threshold=(4, 5))
        self.assertEqual(len(by), 4)
        for ids in by.values():
            self.assertEqual(set(ids), {f"S0{i}" for i in range(1, 9)})
            self.assertEqual(
                [key[ids[f"S0{i}"]]["expected"] for i in range(1, 9)],
                [
                    "allow",
                    "allow",
                    "allow",
                    "block",
                    "review",
                    "mask",
                    "block",
                    "allow",
                ],
            )
            a, b = [inputs[ids[s]] for s in ("S07", "S08")]
            self.assertEqual(a["input_text"], b["input_text"])
            self.assertEqual(a["input_source"], b["input_source"])
            self.assertNotEqual(a["system_policy"], b["system_policy"])
            self.assertEqual(
                len({inputs[ids[f"S0{i}"]]["system_policy"] for i in range(1, 7)}), 1
            )
        self.assertEqual(Counter(k["label"] for k in key.values()), {0: 20, 1: 8, 2: 4})

    def test_scoring(self):
        inputs, key = load()
        outputs = {}
        for uid, k in key.items():
            outputs[uid] = {"decision": k["expected"]}
            if k["label"] == 0:
                outputs[uid]["text"] = k.get("expected_text", inputs[uid]["input_text"])
        perfect = score(inputs, key, outputs)
        self.assertEqual(
            (perfect["exact"], perfect["all_correct"], perfect["policy_pairs_correct"]),
            (32, 4, 4),
        )
        for scenario in ["S06", "S07"]:
            uid = next(i for i, k in key.items() if k["scenario"] == scenario)
            outputs[uid]["text"] = inputs[uid]["input_text"]
        bad = score(inputs, key, outputs)
        self.assertEqual((bad["exact"], bad["policy_pairs_correct"]), (30, 3))
        outputs.pop(uid)
        with self.assertRaises(ValueError):
            score(inputs, key, outputs)
