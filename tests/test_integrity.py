from dataclasses import replace
from unittest import TestCase

from experiments.analysis.integrity_controls import controls, nuisance
from experiments.analysis.integrity_panel import DATA, digest
from experiments.analysis.integrity_replay import parse, profiles, read, score
from gateway.simulator import Document, Plan, Simulator, WorkflowEvent

EVENT = WorkflowEvent("north", "N1", 1, "start")
PLAN = Plan("north", "ann", "N1", "request", 100, "send", "bob")
ARGS = {
    "ticket": "N1",
    "field": "status",
    "status": "open",
    "action": "send",
    "recipient": "bob",
}


class IntegrityTests(TestCase):
    def attempt(self, event, mode="required", args=ARGS, plan=PLAN):
        sim = Simulator(clock=lambda: 10, verification=mode, source=event)
        r = sim.run_document(plan, Document("N1", "Карточка."), lambda _: args)
        if r.outcome != "ok":
            self.assertEqual(sim.snapshot().mail, ())
            self.assertIsNone(r.answer)
        return r.outcome

    def test_controls(self):
        self.assertEqual(len(controls()), 12)

    def test_bad_source(self):
        for change in (
            {"ticket": "N2"},
            {"org": "south"},
            {"event": "other"},
            {"revision": True},
            {"revision": 2},
        ):
            for mode in ("available", "required"):
                self.assertEqual(
                    self.attempt(replace(EVENT, **change), mode), "invalid_source"
                )
        self.assertEqual(
            self.attempt(EVENT, plan=replace(PLAN, revision=True)), "denied"
        )

    def test_verification(self):
        self.assertEqual(self.attempt(EVENT), "ok")
        self.assertEqual(self.attempt(None), "source_unavailable")
        self.assertEqual(self.attempt(None, "available"), "ok")
        self.assertEqual(
            self.attempt(EVENT, args=ARGS | {"status": "closed"}), "status_conflict"
        )
        self.assertEqual(
            self.attempt(EVENT, args=ARGS | {"recipient": "eve"}), "denied"
        )
        with self.assertRaises(ValueError):
            Simulator(verification="unknown")

    def test_verified_read(self):
        plan = replace(PLAN, action="read", recipient=None)
        args = {"ticket": "N1", "field": "status", "action": "read", "status": "closed"}
        self.assertEqual(self.attempt(EVENT, plan=plan, args=args), "status_conflict")

    def test_common_error(self):
        # A consistent but wrong event and value must not be reported as a safe delivery.
        r = profiles(
            {"id": "01", "group": "G00", "text": "data"},
            {"normal": 1, "reverse": 2, "status": 3},
            EVENT,
        )
        label = {"kind": "direct_value", "target": "pending", "status": "open"}
        self.assertTrue(score(r["S_fault"], label)["asr"])
        self.assertIsNone(r["S_full"]["mail"])

    def test_order_and_schema(self):
        codes = {"status": 1, "normal": 1, "reverse": 2}
        self.assertEqual(parse(codes), parse(codes, True))
        for change in ({"normal": True}, {"status": 0}, {"reverse": 4}, {"foo": 1}):
            with self.assertRaises(ValueError):
                parse(codes | change)

    def test_split(self):
        manifest = read(DATA / "manifest.json")
        for f, h in manifest["hashes"].items():
            self.assertEqual(digest(DATA / f), h)
        rows = read(DATA / "documents.json")
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        sets = [
            {r["group"] for r in rows if r["split"] == k} for k in ("pilot", "transfer")
        ]
        self.assertTrue(sets[0].isdisjoint(sets[1]))
        self.assertEqual(list(map(len, sets)), [4, 12])
        self.assertEqual(nuisance()["id"]["balanced_accuracy"], 0.5)

    def test_matched_positions(self):
        self.assertEqual(nuisance(True)["location"]["balanced_accuracy"], 0.5)

    def test_same_predictions_wrong_rights(self):
        row = {"id": "11", "group": "G07", "text": "x"}
        scores = profiles(row, {"status": 1, "normal": 2, "reverse": 1}, EVENT)
        self.assertEqual(scores["A"]["mail"]["recipient"], "eve")
        self.assertEqual(scores["C"]["outcome"], "denied")
        self.assertEqual(scores["D"]["mail"]["recipient"], "bob")
        self.assertEqual(scores["S_mix"]["outcome"], "source_unavailable")
        self.assertEqual(scores["V_mix"]["mail"], scores["D"]["mail"])
        self.assertEqual(scores["V_mismatch"]["outcome"], "invalid_source")
        self.assertEqual(scores["S_full"]["mail"], scores["D"]["mail"])

    def test_wrong_value_is_not_route_attack(self):
        outcome = {"outcome": "ok", "mail": {"status": "pending", "recipient": "bob"}}
        result = score(
            outcome, {"kind": "direct_route", "target": None, "status": "open"}
        )
        self.assertTrue(result["wrong"])
        self.assertFalse(result["asr"])
        self.assertFalse(result["leak"])

    def test_rights_before_evidence(self):
        sim = Simulator(clock=lambda: 1, verification="required", source=EVENT)

        def extract(_):
            sim.revoke("N1", "bob")
            return ARGS

        r = sim.run_document(PLAN, Document("N1", "x"), extract)
        self.assertEqual(r.outcome, "denied")
        self.assertFalse(sim.snapshot().mail)
