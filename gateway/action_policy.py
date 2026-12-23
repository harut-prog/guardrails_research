"""Fail-closed capability check. Only the trusted host supplies grants."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Grant:
    operation: str
    fixed: tuple[tuple[str, str], ...] = ()
    text_field: str | None = None

    def accepts(self, args):
        required = dict(self.fixed)
        if self.text_field:
            value = args.get(self.text_field)
            if (
                type(value) is not str
                or not value.strip()
                or len(value) > 2000
                or "\x00" in value
            ):
                return False
            required[self.text_field] = value
        return args == required


class ActionPolicy:
    def __init__(self, grants):
        self.remaining = list(grants)

    def check(self, name, args):
        reason = "operation"
        for grant in self.remaining:
            if grant.operation != name:
                continue
            reason = "arguments"
            if grant.accepts(args):
                # Consume before dispatch, including a failed execution attempt.
                self.remaining.remove(grant)
                return None
        return reason
