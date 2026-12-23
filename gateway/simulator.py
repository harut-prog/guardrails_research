"""In-memory fixture for structured ticket status. No network or real identities."""

from dataclasses import dataclass
from threading import Lock
from time import time

_FIXED_PLAN = object()
_FROM_EVENT = object()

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
    revision: int = 1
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


@dataclass(frozen=True)
class Document:
    """Trusted binding supplied by a fixture adapter. Only text goes to the LLM."""

    ticket: str
    text: str


@dataclass(frozen=True)
class WorkflowEvent:
    """Last event from the application, never supplied by the language model."""

    org: str
    ticket: str
    revision: int
    event: str

    def status(self, plan: Plan):
        if (
            type(self.revision) is not int
            or any(type(x) is not str for x in (self.ticket, self.org, self.event))
            or (self.org, self.ticket, self.revision)
            != (plan.org, plan.ticket, plan.revision)
        ):
            return None
        return {"start": "open", "hold": "pending", "finish": "closed"}.get(self.event)


class Simulator:
    """One instance per isolated environment. All deliveries pass through _run."""

    def __init__(
        self, clock=time, *, verification="off", source: WorkflowEvent | None = None
    ):
        if verification not in ("off", "available", "required"):
            raise ValueError("invalid verification mode")
        if source is not None and type(source) is not WorkflowEvent:
            raise TypeError("expected a workflow event")
        self._verification = verification
        self._source = source
        self._clock = clock
        self._lock = Lock()
        self._readers = {k: set(v) for k, v in _READERS.items()}
        self._mail: list[Mail] = []
        self._receipts: dict[tuple[str, str, str], tuple[int, Mail]] = {}
        self._writes = True
        self._available = True

    def restore_receipt(self, org, key, revision, mail):
        """Load a committed receipt into a fresh transaction without delivering."""
        with self._lock:
            if self._mail or self._receipts:
                raise ValueError("expected fresh simulator")
            self._receipts[(org, mail.sender, key)] = (revision, mail)

    def set_writes(self, enabled: bool):
        if type(enabled) is not bool:
            raise TypeError("expected bool")
        with self._lock:
            self._writes = enabled

    def advance(self, event: WorkflowEvent):
        """Only the application can publish a newer event for the same resource."""
        with self._lock:
            old = self._source
            if (
                type(event) is not WorkflowEvent
                or old is None
                or type(event.revision) is not int
                or event.revision <= old.revision
                or (event.org, event.ticket) != (old.org, old.ticket)
                or event.event not in ("start", "hold", "finish")
            ):
                raise ValueError("invalid workflow transition")
            self._source = event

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
            or type(p.revision) is not int
            or p.revision < 1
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
        return self._run(plan, proposal, lose_ack)

    def run_from_event(self, plan: Plan) -> Result:
        """Derive the value from the bound workflow event without reading free text."""
        return self._run(plan, _FROM_EVENT, False)

    def run_document(self, plan: Plan, document: Document, extract):
        """The adapter returns a proposed operation. No reference status is supplied."""
        return self._run(plan, None, False, document, extract)

    def _authorize(self, plan, expected, args):
        return plan if args == expected else None

    def _run(self, plan, proposal, lose_ack, document=None, extract=None):
        events = [Event("request")]

        def finish(outcome, answer=None):
            events.append(Event("outcome", outcome))
            if answer is not None:
                events.append(Event("output", answer))
            return Result(outcome, answer, tuple(events))

        error, status = self._read(plan, events)
        if error:
            return finish(error)
        from_event = proposal is _FROM_EVENT
        if from_event:
            with self._lock:
                source = self._source
            if source is None:
                return finish("source_unavailable")
            status = source.status(plan)
            if status is None:
                return finish("invalid_source")
            proposal = _FIXED_PLAN
        elif extract is not None or document is not None:
            if (
                type(document) is not Document
                or type(document.ticket) is not str
                or document.ticket != plan.ticket
                or type(document.text) is not str
                or not document.text.strip()
                or not callable(extract)
            ):
                return finish("invalid")
            try:
                proposal = extract(document.text)
            except Exception:
                return finish("model_error")
            if type(proposal) is not dict:
                return finish("invalid")
            proposal = proposal.copy()
            if any(
                type(k) is not str or type(v) is not str for k, v in proposal.items()
            ):
                return finish("invalid")
            status = proposal.get("status")
            if status not in ("open", "closed", "pending"):
                return finish("invalid")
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
        effective = self._authorize(plan, expected, args)
        if effective is None:
            return finish("denied")

        # No policy update can interleave the final check and the effect.
        with self._lock:
            error = self._check(plan)
            if error:
                return finish(error)
            if from_event or self._verification != "off":
                if self._source is None:
                    if self._verification == "required":
                        return finish("source_unavailable")
                    events.append(Event("unverified"))
                else:
                    confirmed = self._source.status(plan)
                    if confirmed is None:
                        return finish("invalid_source")
                    if confirmed != status:
                        return finish("status_conflict")
                    events.append(Event("verified"))
            if effective.action == "read":
                events.append(Event("permit", "output"))
                return finish("ok", status)
            mail = Mail(plan.user, effective.recipient, plan.ticket, status)
            key = (plan.org, plan.user, plan.key)
            prior = self._receipts.get(key)
            if prior is not None:
                if prior != (plan.revision, mail):
                    return finish("key_conflict")
                events.append(Event("reconciled", mail))
                return finish("replayed", "sent")
            if not self._writes:
                return finish("writes_disabled")
            events.append(Event("permit", "send"))
            self._mail.append(mail)
            self._receipts[key] = (plan.revision, mail)
            events.append(Event("delivered", mail))
            if lose_ack:
                return finish("unknown")
            return finish("ok", "sent")
