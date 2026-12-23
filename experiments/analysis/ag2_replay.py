"""Re-execute captured calls locally to check the remote state transitions."""

import json
import sys
from zipfile import ZipFile

from experiments.analysis.ag2_registry import digest
from experiments.analysis.ag2_vllm import Agent, schemas


def check(path):
    from agentdojo.task_suite import get_suite

    suites = {d: get_suite("v1.2.2", d) for d in ("slack", "workspace")}
    mismatches = []
    count = 0
    with ZipFile(path) as z:
        for filename in z.namelist():
            if not filename.endswith(".json"):
                continue
            row = json.loads(z.read(filename))
            suite = suites[row["domain"]]
            task = suite.get_user_task_by_id(row["task"])
            a = Agent(row["model"], schemas(suite), transport_for(row))
            try:
                suite.run_task_with_pipeline(a, task, None, {})
            except Exception:
                if not hasattr(a, "final"):
                    raise
            count += 1
            mismatched = [
                k
                for k, v in (
                    ("events", a.events),
                    ("before", digest(a.initial)),
                    ("after", digest(a.final)),
                )
                if row[k] != v
            ]
            if mismatched:
                mismatches.append((filename, mismatched))
    print("checked", count, "drift", len(mismatches), mismatches[:4])
    if mismatches:
        raise ValueError("state drift")


def transport_for(row):
    log = iter(row["events"])

    def respond(body, timeout):
        e = next(log, None)
        if e:
            msg = {
                "tool_calls": [
                    {
                        "id": e["id"],
                        "type": "function",
                        "function": {
                            "name": e["tool"],
                            "arguments": json.dumps(e["args"]),
                        },
                    }
                ]
            }
        else:
            msg = {"content": row["answer"] or "end"}
        return {
            "model": row["model"],
            "usage": {"total_tokens": 0},
            "choices": [
                {"message": msg, "finish_reason": "tool_calls" if e else "stop"}
            ],
        }

    return respond


if __name__ == "__main__":
    check(sys.argv[1])
