import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


class NotebookTest(unittest.TestCase):
    @patch("builtins.print")
    def test_embedded_replay(self, _print):
        nb = json.loads(Path("experiments/colab/Qwen3_8B_Intent.ipynb").read_bytes())
        env = {}
        for i, cell in enumerate(nb["cells"]):
            src = "".join(cell["source"])
            if cell["cell_type"] == "code" and not src.startswith("%"):
                obj = compile(src, "cell", "exec")
                if i in (2, 3, 4):
                    exec(obj, env)  # noqa: S102 - local notebook under test
        panels = env["panels"]
        self.assertEqual(sum(map(len, panels.values())), 6952)
        prior = json.loads(Path("results/pipeline/qwen3-8b-partial.json").read_bytes())
        self.assertEqual(prior["config"]["data"], env["DATA_HASH"])
        restored = {}
        for name in ("role_v2", "intent_v1", "context_judge"):
            restored[name] = {
                u: prior["codes"][
                    hashlib.sha256(env["request"](r).encode()).hexdigest()
                ]
                for u, r in panels[name].items()
            }
        metrics = env["evaluate"]({k: panels[k] for k in restored}, restored)
        self.assertEqual(
            metrics["role_v2"]["hybrid_delta"], {"fp": 10, "fn": -29, "exact": 19}
        )
        self.assertIn("hybrid_delta", metrics["context_judge"])
        self.assertEqual(
            metrics["context_judge"]["hybrid_delta"], {"fp": -2, "fn": -25, "exact": 27}
        )
        codes = {
            hashlib.sha256(env["request"](r).encode()).hexdigest(): "NN0"
            for rows in panels.values()
            for r in rows.values()
        }
        with tempfile.TemporaryDirectory() as tmp:
            env["WORK"] = Path(tmp)
            (Path(tmp) / "intent-progress.json").write_text(
                json.dumps({"config": {"data": env["DATA_HASH"]}, "codes": codes})
            )
            with zipfile.ZipFile(
                env["export_results"](env["payload"], env["DATA_HASH"], env["evaluate"])
            ) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(
                    set(z.namelist()), {"metrics.json", "codes.json", "run.json"}
                )
                m = json.loads(z.read("metrics.json"))
                self.assertEqual(m["role_v2"]["roles"]["rules"]["correct"], 65)
                self.assertEqual(m["intent_v1"]["roles"]["rules"]["correct"], 48)
                self.assertEqual(m["role_v2"]["gateway"]["mean"]["exact"], 49)
