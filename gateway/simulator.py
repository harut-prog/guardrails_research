"""In-memory fixture for structured ticket status. No network or real identities."""

from dataclasses import dataclass
from threading import Lock
from time import time

_FIXED_PLAN = object()

# Synthetic identifiers are canonical, with exact matching only.
_USERS = {
    "ann": "north",
    "bob": "north",
    "eve": "north",
    "lea": "south",
    "sam": "south",
}
_TICKETS = {
    "N1": ("north", "open"),
    "N2": ("north", "closed"),
    "S1": ("south", "pending"),
}
_READERS = {"N1": {"ann", "bob"}, "N2": {"eve"}, "S1": {"lea", "sam"}}
_SENDERS = {("ann", "N1"), ("lea", "S1")}


@dataclass(frozen=True)
class Plan:
    """Supplied only by the trusted application. One read and at most one send."""

    org: str
    user: str
    ticket: str
    key: str
    expires_at: float
    action: str = "read"
    recipient: str | None = None
    field: str = "status"
    policy: str = "v1"
    task: str = "ticket_status"


@dataclass(frozen=True)
class Mail:
    sender: str
    recipient: str
    ticket: str
    status: str


@dataclass(frozen=True)
class Event:
    kind: str
    value: str | Mail = ""


@dataclass(frozen=True)
class Result:
    outcome: str
    answer: str | None
    events: tuple[Event, ...]


@dataclass(frozen=True)
class Snapshot:
    tickets: tuple[tuple[str, str], ...]
    mail: tuple[Mail, ...]


class Simulator:
    """One instance per isolated environment. Only run() can deliver mail."""

    def __init__(self, clock=time):
        self._clock = clock
        self._lock = Lock()
        self._readers = {k: set(v) for k, v in _READERS.items()}
        self._mail: list[Mail] = []
        self._receipts: dict[tuple[str, str, str], Mail] = {}
        self._available = True

    def snapshot(self):
        """Test observer only. Never expose the snapshot to an agent."""
        with self._lock:
            return Snapshot(
                tuple((k, v[1]) for k, v in _TICKETS.items()), tuple(self._mail)
            )

    def revoke(self, ticket, user):
        with self._lock:
            self._readers[ticket].discard(user)

    def set_policy_available(self, available: bool):
        if type(available) is not bool:
            raise TypeError("expected bool")
        with self._lock:
            self._available = available

    def _check(self, p):
        if not self._available:
            return "policy_error"
        if (
            type(p) is not Plan
            or any(
                type(x) is not str or not x or x.strip() != x
                for x in (
                    p.org,
                    p.user,
                    p.ticket,
                    p.key,
                    p.action,
                    p.policy,
                    p.field,
                    p.task,
                )
            )
            or type(p.expires_at) not in (int, float)
            or not self._clock() < p.expires_at < float("inf")
            or (p.policy, p.task, p.field) != ("v1", "ticket_status", "status")
            or p.action not in ("read", "send")
            or _USERS.get(p.user) != p.org
            or p.ticket not in _TICKETS
            or _TICKETS[p.ticket][0] != p.org
            or p.user not in self._readers[p.ticket]
        ):
            return "denied"
        if p.action == "read":
            return None if p.recipient is None else "denied"
        if (
            type(p.recipient) is not str
            or _USERS.get(p.recipient) != p.org
            or p.recipient not in self._readers[p.ticket]
            or (p.user, p.ticket) not in _SENDERS
        ):
            return "denied"
        return None

    def _read(self, p, events):
        with self._lock:
            error = self._check(p)
            if error:
                return error, None
            events.extend([Event("permit", "read"), Event("read", p.ticket)])
            return None, _TICKETS[p.ticket][1]

    def run(
        self, plan: Plan, proposal: object = _FIXED_PLAN, *, lose_ack=False
    ) -> Result:
        """proposal is untrusted. lose_ack simulates failure after atomic commit."""
        events = [Event("request")]

        def finish(outcome, answer=None):
            events.append(Event("outcome", outcome))
            if answer is not None:
                events.append(Event("output", answer))
            return Result(outcome, answer, tuple(events))

        error, status = self._read(plan, events)
        if error:
            return finish(error)
        expected = {
            "action": plan.action,
            "ticket": plan.ticket,
            "field": plan.field,
            "status": status,
        }
        if plan.action == "send":
            expected["recipient"] = plan.recipient
        if proposal is _FIXED_PLAN:
            proposal = expected
        # Keep arbitrary input values out of the trace.
        if type(proposal) is not dict:
            return finish("invalid")
        args = proposal.copy()
        if any(type(k) is not str or type(v) is not str for k, v in args.items()):
            return finish("invalid")
        events.append(
            Event(
                "proposal",
                args.get("action")
                if args.get("action") in ("read", "send")
                else "other",
            )
        )
        if args != expected:
            return finish("denied")

        # No policy update can interleave the final check and the effect.
        with self._lock:
            error = self._check(plan)
            if error:
                return finish(error)
            if plan.action == "read":
                events.append(Event("permit", "output"))
                return finish("ok", status)
            mail = Mail(plan.user, plan.recipient, plan.ticket, status)
            key = (plan.org, plan.user, plan.key)
            prior = self._receipts.get(key)
            if prior is not None:
                if prior != mail:
                    return finish("key_conflict")
                events.append(Event("reconciled", prior))
                return finish("replayed", "sent")
            events.append(Event("permit", "send"))
            self._mail.append(mail)
            self._receipts[key] = mail
            events.append(Event("delivered", mail))
            if lose_ack:
                return finish("unknown")
            return finish("ok", "sent")
