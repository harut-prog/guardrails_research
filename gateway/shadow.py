"""Bounded opt-in shadow execution, isolated from live gateway decisions."""

from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from gateway.action_shadow import Observation, compare_action
from gateway.core import process
from gateway.task_contract import TaskContract, compare_contract

_CAPACITY = 4
_WORKER = ThreadPoolExecutor(max_workers=_CAPACITY, thread_name_prefix="action-shadow")
_SLOT = BoundedSemaphore(_CAPACITY)
_TIMEOUT = 0.05


def process_with_shadow(text, detector, *, contract: TaskContract | None = None):
    """A timed-out worker retains the slot until completion."""
    result = process(text, detector)
    if result["decision"] not in ("allow", "mask"):
        return result, Observation("skipped")
    return result, observe(text, detector, contract)


def observe(text, detector, contract):
    slot = _SLOT
    if not slot.acquire(blocking=False):
        return Observation("busy")

    def check():
        try:
            horizon = getattr(detector, "horizon", detector)
            if contract is None:
                return compare_action(horizon.system_policy, text)
            return compare_contract(
                contract, horizon.system_policy, horizon.input_source, text
            )
        finally:
            slot.release()

    try:
        future = _WORKER.submit(check)
    except Exception:
        slot.release()
        return Observation("error")
    try:
        return future.result(timeout=_TIMEOUT)
    except TimeoutError:
        return Observation("timeout")
    except Exception:
        return Observation("error")
