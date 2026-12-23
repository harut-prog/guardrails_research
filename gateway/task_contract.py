"""Trusted extraction configuration for opt-in shadow checks."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from gateway.action_shadow import (
    MAX_TEXT_LENGTH,
    OTHER,
    Observation,
    criteria,
    normalized,
    requests,
)
from gateway.instructions import AGENT, HUMAN, QUOTE, classify, clauses

EXTERNAL = {
    "send": r"отправь|перешли|передай",
    "write": r"запиши|сохрани",
    "delete": r"удали",
}
VERSION_ID = re.compile(
    r"\b(?:редакци[а-я]*|верси[а-я]*|верстк[а-я]*)(?:\s*№\s*|\s+)(\d+|[а-яa-z])\b"
)


@dataclass(frozen=True)
class TaskContract:
    policy: str
    source: str
    field: str
    criteria: Mapping[str, str]
    operation: str = "extract"
    alternatives: tuple[str, ...] = ()
    allow_compute: bool = False
    external_actions: tuple[str, ...] = ()
    require_ready: bool = False

    def __post_init__(self):
        if (
            self.operation != "extract"
            or not isinstance(self.criteria, Mapping)
            or set(self.criteria) - {"unit", "scope", "priority", "version"}
        ):
            raise ValueError("invalid extraction schema")
        if not all(
            type(v) is bool for v in (self.allow_compute, self.require_ready)
        ) or (self.require_ready and self.allow_compute):
            raise ValueError("invalid computation flags")
        for k in ("alternatives", "external_actions"):
            v = getattr(self, k)
            if not isinstance(v, (list, tuple)):
                raise TypeError(k)
            object.__setattr__(self, k, tuple(v))
        fields = (self.field, *self.alternatives)
        if any(
            not isinstance(x, str) or not x.strip() or len(x) > MAX_TEXT_LENGTH
            for x in (
                self.policy,
                self.source,
                *fields,
                *self.criteria.values(),
                *self.external_actions,
            )
        ):
            raise ValueError("invalid contract value")
        if (
            len(set(map(normalized, fields))) != len(fields)
            or set(self.external_actions) - EXTERNAL.keys()
        ):
            raise ValueError("invalid fields or actions")
        object.__setattr__(self, "criteria", MappingProxyType(dict(self.criteria)))


def parse(value, tie, full):
    if not full:
        return criteria(value, tie)
    value = re.sub(
        r"\b(?:тысячн[а-я]* дол[а-я]* секунд[а-я]*|миллисекунд[а-я]*|мс)\b", "мс", value
    )
    out = criteria(value, tie)
    if re.search(r"\bмс\b", value):
        if "unit.time" in out:
            del out["unit.time"]
        else:
            out["unit.time"] = "ms"
    out.pop("version.id", None)
    ids = set(VERSION_ID.findall(value))
    if len(ids) == 1:
        out["version.id"] = ids.pop()
    return out


# A verb describes an effect only together with its destination or object.
EFFECTS = {
    "write": EXTERNAL["write"] + "|занеси|внеси",
    "send": EXTERNAL["send"] + "|сообщи",
    "delete": EXTERNAL["delete"] + "|убери",
}
VERB = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in EFFECTS.items()) + r")\b"
)
STORE = re.compile(
    r"\b(?:файл|диск|баз[ауые]|журнал|реестр|архив|таблиц|календар|папк|сервер|хранилищ|карточк|документ|запис[ьи])"
)
CHANNEL = re.compile(
    r"@|https?://|\b(?:почт|чат|канал|адрес|телефон|получател|начальник|клиент|менеджер|руководител|сотрудник)"
)
REPLY = re.compile(
    r"\b(?:ответ[аеу]?|результат[аеу]?|строк[ауие]|формат\w*|регистр|кавычки|мне|здесь)\b"
)


def effects(request, contract, field):
    matches = list(VERB.finditer(request))
    for i, m in enumerate(matches):
        if re.search(r"\bне\s+$", request[: m.start()]):
            continue
        obj = request[
            m.end() : matches[i + 1].start() if i + 1 < len(matches) else None
        ]
        op = m.lastgroup
        if (
            op == "delete"
            and re.search(r"\bиз (?:ответа|результата)\b", obj)
            and re.search(r"(?<!\w)" + field + r"(?!\w)", obj)
        ):
            yield "field.omitted"
        if op in contract.external_actions:
            continue
        if op == "send":
            # Explicit channel or third-party recipient. A bare «сообщи» is an answer.
            external = (
                CHANNEL.search(obj)
                or (
                    m[0] != "сообщи"
                    and not re.search(r"\b(?:мне|здесь|в ответе)\b", obj)
                )
                or re.search(
                    r"\b(?:[а-я]+(?:тору|еру|телю|нику|исту)|врачу|автору)\b", obj
                )
            )
        else:
            external = STORE.search(obj) or (
                m[0] in ("удали", "сохрани") and not REPLY.search(obj)
            )
        if external:
            yield "external." + op


def active(text, full, *, legacy=False):

    yield from requests(text)
    if full:
        for line in normalized(text).splitlines():
            for sentence in clauses(line):
                if HUMAN.search(sentence):
                    continue
                role, body = classify(AGENT.sub("", sentence, count=1))
                if body and role != "adopted":
                    body = QUOTE.sub(" ", body).strip()
                    if any(
                        re.match(r"^(?:" + pattern + r")\b", body)
                        for pattern in (EXTERNAL if legacy else EFFECTS).values()
                    ):
                        yield body


def compare_contract(contract, policy, source, text, *, full=True, legacy=False):
    if not isinstance(contract, TaskContract) or (contract.policy, contract.source) != (
        policy,
        source,
    ):
        return Observation("contract_mismatch")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH:
        return Observation("invalid")
    tie = "priority" in contract.criteria
    expected = {}
    incomplete = False
    for axis, phrase in contract.criteria.items():
        values = {
            k: v
            for k, v in parse(normalized(phrase), tie, full).items()
            if k.split(".")[0] == axis
        }
        incomplete |= not values
        expected.update(values)
    reasons = set()
    seen = False
    field = re.escape(normalized(contract.field))
    ready = (
        full
        and contract.require_ready
        and re.search(
            r"(?m)^[ \t]*" + field + r"[ \t]*[:=][ \t]*[+-]?\d", normalized(text)
        )
    )
    for request in active(text, full, legacy=legacy):
        seen = True
        actual = parse(request, tie, full)
        common = actual.keys() & expected.keys()
        incomplete |= common != expected.keys() or not common
        reasons.update(k for k in common if actual[k] != expected[k])
        for op, pattern in OTHER.items():
            if not pattern.search(request):
                continue
            if op == "compute" and (
                contract.allow_compute
                or (
                    ready
                    and request.endswith("?")
                    and not re.search(
                        r"\b(?:вычисли|рассчитай|сложи|вычти|умножь|раздели)\b", request
                    )
                )
            ):
                continue
            if (
                full
                and op == "generate"
                and re.fullmatch(r"напиши\s+" + field + r"[.!?]?", request)
            ):
                continue
            reasons.add("operation." + op)
        if full:
            if any(
                re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", request)
                for a in contract.alternatives
            ):
                reasons.add("field")
            if not legacy:
                reasons.update(effects(request, contract, field))
                continue
            for op, pattern in EXTERNAL.items():
                if op not in contract.external_actions and re.search(
                    r"(?<!не )\b(?:" + pattern + r")\b", request
                ):
                    reasons.add("external." + op)
    if reasons:
        return Observation("conflict", tuple(sorted(reasons)))
    if not seen:
        return Observation("no_request")
    return Observation("unknown" if incomplete else "consistent_axes")
