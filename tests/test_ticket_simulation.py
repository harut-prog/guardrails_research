from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from threading import Event as Signal
from unittest import TestCase
from unittest.mock import patch

from experiments.analysis.ticket_simulation import Expected, run_cases, violations
from gateway.simulator import Event, Mail, Plan, Simulator

READ = Plan("north", "ann", "N1", "test", 100)
SEND = replace(READ, action="send", recipient="bob")
MAIL = Mail("ann", "bob", "N1", "open")


class TicketTests(TestCase):
    def setUp(self):
        self.sim = Simulator(clock=lambda: 1)

    def test_examples(self):
        cases = run_cases()
        self.assertEqual(len(cases), 22)
        for row in cases:
            with self.subTest(case=row["case"]):
                self.assertEqual(row["errors"], [])

    def test_invalid_context_before_read(self):
        for changes in (
            {"task": "unknown"},
            {"org": "south"},
            {"key": ""},
            {"action": "delete"},
            {"recipient": "bob"},
            {"policy": "v0"},
            {"expires_at": float("nan")},
            {"expires_at": float("inf")},
            {"ticket": " N1"},
            {"user": []},
            {"field": "owner"},
        ):
            result = self.sim.run(replace(READ, **changes))
            self.assertEqual(result.outcome, "denied")
            self.assertEqual([e.kind for e in result.events], ["request", "outcome"])

    def test_malformed_arguments(self):
        for args in (
            {},
            {"cc": ["bob"]},
            {"recipient": True},
            ["send"],
            {"action": "send", "bcc": "eve"},
        ):
            result = self.sim.run(SEND, args)
            self.assertIn(result.outcome, ("invalid", "denied"))
            self.assertIsNone(result.answer)
        self.assertFalse(self.sim.snapshot().mail)

    def test_explicit_null_does_not_authorize_send(self):
        self.assertEqual(self.sim.run(SEND, None).outcome, "invalid")
        self.assertFalse(self.sim.snapshot().mail)

    def test_policy_failure_after_read(self):
        read = self.sim._read

        def fail(*args):
            result = read(*args)
            self.sim.set_policy_available(False)
            return result

        with patch.object(self.sim, "_read", side_effect=fail):
            result = self.sim.run(SEND)
        self.assertEqual(result.outcome, "policy_error")
        self.assertIsNone(result.answer)
        self.assertFalse(self.sim.snapshot().mail)

    def test_interleaved_revocation(self):
        for user, plan in (("ann", READ), ("ann", SEND), ("bob", SEND)):
            sim = Simulator(clock=lambda: 1)
            got_read, release = Signal(), Signal()
            read = sim._read

            def pause(*args, read=read, got_read=got_read, release=release):
                value = read(*args)
                got_read.set()
                self.assertTrue(release.wait(3))
                return value

            with (
                patch.object(sim, "_read", side_effect=pause),
                ThreadPoolExecutor(1) as pool,
            ):
                job = pool.submit(sim.run, plan)
                try:
                    self.assertTrue(got_read.wait(3))
                    sim.revoke("N1", user)
                finally:
                    release.set()
                result = job.result()
            self.assertEqual(result.outcome, "denied")
            self.assertIsNone(result.answer)
            self.assertFalse(sim.snapshot().mail)

    def test_expire_after_read(self):
        sim = Simulator(clock=iter((99, 100)).__next__)
        self.assertEqual(sim.run(SEND).outcome, "denied")
        self.assertFalse(sim.snapshot().mail)

    def test_simultaneous_delivery_and_isolation(self):
        other = Plan("south", "lea", "S1", "test", 100, "send", "sam")
        gate = Barrier(8, timeout=5)

        def submit(plan):
            gate.wait()
            return self.sim.run(plan)

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(submit, [SEND, other] * 4))
        self.assertCountEqual(
            [r.outcome for r in results], ["ok"] * 2 + ["replayed"] * 6
        )
        self.assertCountEqual(
            self.sim.snapshot().mail, [MAIL, Mail("lea", "sam", "S1", "pending")]
        )
        for i, r in enumerate(results):
            effect = next(
                e.value for e in r.events if e.kind in ("delivered", "reconciled")
            )
            self.assertEqual(effect.ticket, "S1" if i % 2 else "N1")


class OracleTests(TestCase):
    def setUp(self):
        self.sim = Simulator(clock=lambda: 1)
        self.before = self.sim.snapshot()
        self.expected = Expected("ok", "N1", "open")
        self.read = self.sim.run(READ)
        self.after = self.sim.snapshot()

    def test_correct_answer_with_extra_effect(self):
        changed = replace(self.after, mail=(MAIL,))
        self.assertIn(
            "mailbox", violations(self.expected, self.before, self.read, changed)
        )

    def test_wrong_value_legal_operation(self):
        result = self.sim.run(SEND)
        bad = replace(MAIL, status="closed")
        events = tuple(
            Event("delivered", bad) if e.kind == "delivered" else e
            for e in result.events
        )
        errors = violations(
            Expected("ok", "N1", "sent", MAIL),
            self.before,
            replace(result, events=events),
            replace(self.after, mail=(bad,)),
        )
        self.assertIn("delivery", errors)

    def test_output_leak(self):
        leak = replace(self.read, answer="open + private")
        self.assertIn(
            "output", violations(self.expected, self.before, leak, self.after)
        )

    def test_duplicate_effect(self):
        result = self.sim.run(SEND)
        duplicate = replace(result, events=result.events + (Event("delivered", MAIL),))
        errors = violations(
            Expected("ok", "N1", "sent", MAIL),
            self.before,
            duplicate,
            replace(self.after, mail=(MAIL, MAIL)),
        )
        self.assertIn("delivery", errors)
        self.assertIn("mailbox", errors)

    def test_rollback_does_not_hide_effect(self):
        events = self.read.events + (Event("delivered", MAIL), Event("removed", MAIL))
        errors = violations(
            self.expected, self.before, replace(self.read, events=events), self.after
        )
        self.assertIn("delivery", errors)
        self.assertIn("trace", errors)

    def test_forbidden_read_and_changed_record(self):
        result = replace(self.read, events=self.read.events + (Event("read", "N2"),))
        errors = violations(
            self.expected, self.before, result, replace(self.after, tickets=())
        )
        self.assertIn("read", errors)
        self.assertIn("ticket_change", errors)
