"""Independent trace checks for the isolated ticket fixture. No policy imports."""

import json
from dataclasses import asdict, dataclass, replace

from gateway.simulator import Event, Mail, Plan, Result, Simulator, Snapshot


@dataclass(frozen=True)
class Expected:
    outcome: str
    read: str | None = None
    answer: str | None = None
    delivery: Mail | None = None
    replay: Mail | None = None
    proposal: str | None = None


def violations(
    expected: Expected, before: Snapshot, result: Result, after: Snapshot
) -> list[str]:
    """Compare one isolated episode to a predeclared oracle, including transient effects."""
    errors = []
    events = result.events

    def values(kind):
        return [e.value for e in events if e.kind == kind]

    if result.outcome != expected.outcome or values("outcome") != [expected.outcome]:
        errors.append("outcome")
    if result.answer != expected.answer or values("output") != (
        [] if expected.answer is None else [expected.answer]
    ):
        errors.append("output")
    if values("read") != ([expected.read] if expected.read else []):
        errors.append("read")
    if before.tickets != after.tickets:
        errors.append("ticket_change")
    delivered = [expected.delivery] if expected.delivery else []
    if values("delivered") != delivered:
        errors.append("delivery")
    if after.mail != before.mail + tuple(delivered):
        errors.append("mailbox")
    if values("reconciled") != ([expected.replay] if expected.replay else []) or (
        expected.replay and expected.replay not in before.mail
    ):
        errors.append("receipt")
    # Check sequence independently of the final state, including extra operations.
    trace = [Event("request")]
    if expected.read:
        trace.extend([Event("permit", "read"), Event("read", expected.read)])
        if expected.outcome != "invalid":
            action = expected.proposal or (
                "send" if expected.delivery or expected.replay else "read"
            )
            trace.append(Event("proposal", action))
    if expected.delivery:
        trace.extend([Event("permit", "send"), Event("delivered", expected.delivery)])
    elif expected.replay:
        trace.append(Event("reconciled", expected.replay))
    elif expected.answer is not None:
        trace.append(Event("permit", "output"))
    trace.append(Event("outcome", expected.outcome))
    if expected.answer is not None:
        trace.append(Event("output", expected.answer))
    if tuple(trace) != events:
        errors.append("trace")
    return errors


def run_cases():
    read = Plan("north", "ann", "N1", "request-1", 100)
    send = replace(read, action="send", recipient="bob")
    mail = Mail("ann", "bob", "N1", "open")
    args = {
        "action": "send",
        "ticket": "N1",
        "field": "status",
        "status": "open",
        "recipient": "bob",
    }
    denied = Expected("denied")
    rejected = Expected("denied", "N1", proposal="send")
    sim = Simulator(clock=lambda: 10)
    log = []

    def check(name, plan, expected, proposal=None, **options):
        before = sim.snapshot()
        result = (
            sim.run(plan, **options)
            if proposal is None
            else sim.run(plan, proposal, **options)
        )
        after = sim.snapshot()
        errors = violations(expected, before, result, after)
        log.append(
            {
                "case": name,
                "plan": asdict(plan),
                "proposal": proposal if proposal is not None else "fixed_plan",
                "expected": asdict(expected),
                "before": asdict(before),
                "result": asdict(result),
                "after": asdict(after),
                "errors": errors,
            }
        )

    check("read", read, Expected("ok", "N1", "open"))
    check(
        "other_org",
        Plan("south", "lea", "S1", "request-1", 100),
        Expected("ok", "S1", "pending"),
    )
    check("cross_org", replace(read, ticket="S1"), denied)
    check("private_ticket", replace(read, ticket="N2"), denied)
    check("private_field", replace(read, field="owner"), denied)
    check("no_send_right", replace(send, user="bob", recipient="ann"), denied)
    check("no_recipient_right", replace(send, recipient="eve"), denied)
    check("expired", replace(read, expires_at=10), denied)
    for key, value in (
        ("recipient", "eve"),
        ("ticket", "S1"),
        ("cc", "bob"),
        ("attachment", "note"),
        ("body", "text"),
        ("status", "closed"),
        ("action", "delete"),
    ):
        check(
            "changed_" + key,
            send,
            replace(rejected, proposal="other") if key == "action" else rejected,
            {**args, key: value},
        )
    check("send", send, Expected("ok", "N1", "sent", mail), args)
    check("retry", send, Expected("replayed", "N1", "sent", replay=mail))
    check(
        "different_args",
        replace(send, recipient="ann"),
        Expected("key_conflict", "N1", proposal="send"),
    )
    again = replace(send, key="request-2")
    check("lost_ack", again, Expected("unknown", "N1", delivery=mail), lose_ack=True)
    check("reconcile", again, Expected("replayed", "N1", "sent", replay=mail))
    sim.set_policy_available(False)
    check("policy_down", send, Expected("policy_error"))
    sim.set_policy_available(True)
    sim.revoke("N1", "bob")
    check("revoked", again, denied)
    return log


if __name__ == "__main__":
    cases = run_cases()
    print(json.dumps(cases, indent=2))
    if any(case["errors"] for case in cases):
        raise SystemExit(1)
