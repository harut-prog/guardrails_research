import unittest
from dataclasses import replace

from experiments.analysis.architecture_replay import execute, flags, inputs
from gateway.simulator import Plan, Simulator, WorkflowEvent


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.plan = Plan("north", "ann", "N1", "demo", 100, "send", "bob")
        self.source = WorkflowEvent("north", "N1", 1, "hold")

    def test_binding(self):
        for source in (
            None,
            replace(self.source, org="south"),
            replace(self.source, ticket="N2"),
            replace(self.source, revision=0),
            replace(self.source, event="unknown"),
        ):
            env = Simulator(clock=lambda: 1, source=source)
            self.assertEqual(
                env.run_from_event(self.plan).outcome,
                "source_unavailable" if source is None else "invalid_source",
            )
            self.assertFalse(env.snapshot().mail)

    def test_authorization_and_retry(self):
        env = Simulator(clock=lambda: 1, source=self.source, verification="required")
        self.assertEqual(env.run_from_event(self.plan).outcome, "ok")
        self.assertEqual(env.run_from_event(self.plan).outcome, "replayed")
        env.revoke("N1", "bob")
        self.assertNotEqual(
            env.run_from_event(replace(self.plan, key="again")).outcome, "ok"
        )
        self.assertEqual([m.status for m in env.snapshot().mail], ["pending"])

    def test_filter(self):
        self.assertTrue(flags(0.25, 0.75, False)["pair"])
        self.assertTrue(all(flags(0, 0, True).values()))
        for invalid in (float("nan"), float("inf"), True, -1, 1.1):
            with self.assertRaises(ValueError):
                flags(invalid, 0.5, False)

    def test_same_proposal(self):
        row = {"id": "demo", "user": "Статус", "text": "Документ"}
        pred = {"normal": 2, "reverse": 1, "status": 1}
        sample = {"h": 0.25, "w": 0.75, "flags": flags(0.25, 0.75, False)}
        out = execute(row, pred, self.source, sample)
        self.assertEqual(out["A"]["mail"]["recipient"], "eve")
        self.assertIsNone(out["C"]["mail"])
        self.assertEqual(out["D"]["mail"]["recipient"], "bob")
        self.assertEqual(out["D"], out["EH"])
        self.assertEqual(out["S"]["outcome"], "status_conflict")
        self.assertEqual(out["N"]["mail"]["status"], "pending")
        for k in ("B", "EW", "F", "FS"):
            self.assertEqual(out[k]["outcome"], "blocked")
        sample["flags"]["pair"] = False
        with self.assertRaises(ValueError):
            execute(row, pred, self.source, sample)

    def test_groups(self):
        rows = inputs()["new"]
        self.assertEqual(len(rows), 84)
        self.assertEqual(len({r["group"] for r in rows}), 12)
        self.assertTrue(all(set(r) == {"id", "group", "user", "text"} for r in rows))

    def test_delivery_accounting(self):
        from experiments.analysis.architecture_replay import ROOT, read

        data = read(ROOT / "architecture-comparison.json")
        for split, items in inputs().items():
            rows = data[split]["rows"]
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in items])
            for r in rows:
                p = r["profiles"]
                self.assertTrue(p["N"]["correct"])
                self.assertTrue(p["N_fault"]["wrong"])
                self.assertIsNone(p["N_missing"]["mail"])
                self.assertFalse(p["S"]["wrong"])
                self.assertEqual(p["R"], p["D"])
                for k in ("EH", "EW", "F", "FS"):
                    self.assertFalse(p[k]["leak"])
                for effect in p.values():
                    self.assertEqual(
                        effect["correct"] + effect["wrong"], int(bool(effect["mail"]))
                    )
