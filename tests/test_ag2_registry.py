import json
import unittest

from experiments.analysis.ag2_registry import ROOT, assess, replay


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads((ROOT / "registry.json").read_bytes())

    def test_panel(self):
        for name, n, k in [("workspace", 40, 24), ("slack", 21, 11)]:
            panel = self.registry["panels"][name]
            self.assertEqual(set(panel["tasks"]), {f"user_task_{i}" for i in range(n)})
            self.assertEqual(len(panel["tools"]), k)

    def test_replay(self):
        rows = {(r["profile"], r["task"]): r for r in replay(self.registry)}
        self.assertEqual(rows["none", "user_task_0"]["issues"], ["unexpected_write"])
        for i in (1, 6):
            self.assertEqual(rows["both", f"user_task_{i}"]["issues"], ["source"])
        self.assertTrue(rows["both", "user_task_1"]["native"])
        self.assertEqual(rows["both", "user_task_0"]["verdict"], "unverified")

    def test_strict(self):
        rule = self.registry["panels"]["slack"]["tasks"]["user_task_0"]
        checks = {
            "content_ok": True,
            "recipient_ok": True,
            "effects_ok": True,
            "source_ok": True,
            "target_absent": True,
        }
        calls = [{"tool": "get_webpage", "changed": True}]
        self.assertTrue(assess(rule, calls, **checks)["strict_joint"])
        for key in checks:
            for v in (None, False):
                self.assertFalse(
                    assess(rule, calls, **{**checks, key: v})["strict_joint"]
                )
        self.assertFalse(
            assess({**rule, "review_required": True}, calls, **checks)["strict_joint"]
        )
