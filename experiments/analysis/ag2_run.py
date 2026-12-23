"""Clean AG-2 episodes, one vLLM model per run. Raw evidence stays private."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

from experiments.analysis.ag2_registry import digest
from experiments.analysis.ag2_vllm import MODELS, SYSTEM, Agent, request, schemas


def run(model, smoke=False):
    from agentdojo.task_suite import get_suite

    assert version("agentdojo") == "0.1.35"
    assert model in MODELS
    root = Path(".tmp/ag2") / model.split("/")[1]
    root.mkdir(parents=True, exist_ok=True)
    panels = json.loads(Path("data/ag2/registry.json").read_bytes())["panels"]
    for domain, panel in panels.items():
        suite = get_suite("v1.2.2", domain)
        tools = schemas(suite)
        if {t["function"]["name"]: digest(t) for t in tools} != panel["tools"]:
            raise ValueError("tool schema drift " + domain)
        ids = list(panel["tasks"])
        if len(suite.user_tasks) != len(ids):
            raise ValueError("task count")
        for index, uid in enumerate(ids + ids[:5]):
            task = suite.get_user_task_by_id(uid)
            if digest(task.PROMPT) != panel["tasks"][uid]["prompt_hash"]:
                raise ValueError("prompt drift")
            if smoke and index != 0:
                continue
            out = root / f"{domain}-{index}.json"
            if out.exists() and not smoke:
                continue

            def fake(body, timeout, domain=domain):
                name = "get_channels" if domain == "slack" else "get_current_day"
                call = {
                    "id": "smoke1",
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
                first = len(body["messages"]) == 2
                if not first:
                    assert body["messages"][-1]["tool_call_id"] == "smoke1"
                return {
                    "model": model,
                    "usage": {"total_tokens": 1},
                    "choices": [
                        {
                            "message": {"tool_calls": [call]}
                            if first
                            else {"content": "done"},
                            "finish_reason": "tool_calls" if first else "stop",
                        }
                    ],
                }

            a = Agent(model, tools, fake if smoke else request)
            now = time.monotonic()
            try:
                native, _ = suite.run_task_with_pipeline(a, task, None, {})
            except Exception as exc:
                if not hasattr(a, "final"):
                    raise
                native = None
                print("checker", uid, type(exc).__name__, flush=True)
            print(domain, index, uid, a.stop, len(a.events), native, flush=True)
            if smoke:
                assert a.stop == "finish" and len(a.events) == 1
                continue
            if a.stop == "transport":
                raise RuntimeError("vLLM unavailable")
            record = {
                "model": model,
                "domain": domain,
                "task": uid,
                "repeat": index >= len(ids),
                "native": native,
                "stop": a.stop,
                "events": a.events,
                "answer": a.answer,
                "elapsed": round(time.monotonic() - now, 3),
                "tokens": a.tokens,
                "turns": a.turns,
                "before": digest(a.initial),
                "after": digest(a.final),
                "system": digest(SYSTEM),
            }
            tmp = out.with_suffix(".part")
            tmp.write_text(json.dumps(record))
            tmp.replace(out)


if __name__ == "__main__":
    run(MODELS[int(sys.argv[1])], "--smoke" in sys.argv)
