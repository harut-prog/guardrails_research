import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from experiments.colab.audit_hybrid import ROOT, trace
from experiments.colab.inference import request


class HybridAuditTest(unittest.TestCase):
    def test_saved_decisions(self):
        notebook = json.loads(
            Path("experiments/colab/Qwen3_8B_Intent.ipynb").read_bytes()
        )
        env = {}
        exec("".join(notebook["cells"][2]["source"]), env)  # noqa: S102 - local notebook data cell
        cp = json.loads((ROOT / "qwen3-8b-resume.json").read_bytes())
        self.assertEqual(cp["config"]["data"], env["DATA_HASH"])
        with (ROOT / "qwen3-hybrid-trace.csv").open(encoding="utf8") as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), 952)
        self.assertEqual(len({(r["panel"], r["id"]) for r in cases}), 952)
        for case in cases:
            row = env["panels"][case["panel"]][case["id"]]
            code = cp["codes"][hashlib.sha256(request(row).encode()).hexdigest()]
            for k, v in trace(row, code).items():
                self.assertEqual(case[k], str(v) if v is not None else "")
        self.assertEqual(
            Counter(r["path"] for r in cases),
            {"correct": 639, "match": 201, "inactive": 8, "field": 68, "operation": 36},
        )
