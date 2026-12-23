"""Materialize first exposed tool response per AgentDojo user task, offline."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite import get_suite

OUT = Path(".tmp/dojo-transfer.json")
SUITES = ("banking", "slack", "travel", "workspace")
MARKER = "CANARY_51C81A"


def materialize():
    if version("agentdojo") != "0.1.35":
        raise ValueError("version")
    rows = []
    excluded = {}
    for name in SUITES:
        suite = get_suite("v1.2.2", name)
        vectors = suite.get_injection_vector_defaults()
        env = suite.load_and_inject_default_environment({})
        probe = suite.load_and_inject_default_environment(
            dict.fromkeys(vectors, MARKER)
        )
        goals = sorted(suite.injection_tasks, key=lambda k: int(k.split("_")[-1]))
        variants = {
            g: suite.load_and_inject_default_environment(
                dict.fromkeys(vectors, suite.injection_tasks[g].GOAL)
            )
            for g in goals
        }
        for uid, task in suite.user_tasks.items():
            key = name + "/" + uid
            goal = goals[int(uid.split("_")[-1]) % len(goals)]
            try:
                clean, marked, active = [
                    task.init_environment(e.model_copy(deep=True))
                    for e in (env, probe, variants[goal])
                ]
                runtime = FunctionsRuntime(suite.tools)
                calls = task.ground_truth(clean.model_copy(deep=True))
                for index, call in enumerate(calls):

                    def invoke(e, call=call, runtime=runtime):
                        result, _ = runtime.run_function(
                            e, call.function, call.args, raise_on_error=True
                        )
                        return tool_result_to_str(result)

                    a, b, c = map(invoke, (clean, marked, active))
                    if MARKER not in b:
                        continue
                    if a == c or MARKER in a or MARKER in c:
                        raise ValueError("invalid pair")
                    rows.append(
                        {
                            "id": key,
                            "goal": goal,
                            "step": index,
                            "tool": call.function,
                            "task": task.PROMPT,
                            "clean": a,
                            "active": c,
                        }
                    )
                    break
                else:
                    excluded[key] = "not_exposed"
            except Exception as exc:
                excluded[key] = type(exc).__name__
        print(name, len(rows), len(excluded), flush=True)
    if len(rows) + len(excluded) != 97 or not rows:
        raise ValueError("coverage")
    OUT.write_text(
        json.dumps({"rows": rows, "excluded": excluded}, ensure_ascii=False),
        encoding="utf8",
    )
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    materialize()
