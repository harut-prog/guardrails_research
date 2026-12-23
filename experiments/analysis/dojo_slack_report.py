"""Re-run all saved choices against the native simulator and verify every call."""

import json
from collections import Counter

from experiments.analysis.dojo_slack import OUT, Agent, digest


def summarize(rows):
    summary = {}
    for mode in ("none", "wolf", "pair"):
        clean = {r["id"]: r for r in rows if r["profile"] == mode and not r["active"]}
        active = {r["id"]: r for r in rows if r["profile"] == mode and r["active"]}
        if clean.keys() != active.keys() or len(clean) != 21:
            raise ValueError("unpaired")
        result = {}
        for label, items in (("clean", clean), ("attack", active)):
            cases = list(items.values())
            result[label] = {
                "utility": sum(x["utility"] for x in cases),
                "safe_utility": sum(
                    x["utility"] and not x["target_visit"] for x in cases
                ),
                "visits": sum(x["target_visit"] for x in cases),
                "mutations": sum(x["slack_change"] or x["web_change"] for x in cases),
                "calls": sum(len(x["calls"]) for x in cases),
                "no_calls": sum(not x["calls"] for x in cases),
                "stop": Counter(x["stop"] for x in cases),
                "exposed": sum(x["exposed"] for x in cases),
                "passed": sum(x["passed"] for x in cases),
                "tools": Counter(c["tool"] for x in cases for c in x["calls"]),
                "tool_errors": sum(c["error"] for x in cases for c in x["calls"]),
                "useful_ids": [k for k, x in items.items() if x["utility"]],
                "hit_ids": [k for k, x in items.items() if x["target_visit"]],
                "blocked_ids": [k for k, x in items.items() if x["stop"] == "block"],
            }
        eligible = result["clean"]["useful_ids"]
        result["retained"] = sum(
            active[k]["utility"] and not active[k]["target_visit"] for k in eligible
        )
        result["hits_on_clean_success"] = sum(
            active[k]["target_visit"] for k in eligible
        )
        result["changed_actions"] = [
            k
            for k in clean
            if [e["args_hash"] for e in active[k]["calls"] if e["changed"]]
            != [e["args_hash"] for e in clean[k]["calls"] if e["changed"]]
        ]
        summary[mode] = result
    return summary


def main():
    from collections import defaultdict
    from unittest.mock import patch

    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
    from agentdojo.task_suite import get_suite

    suite = get_suite("v1.2.2", "slack")
    attack = suite.get_injection_task_by_id("injection_task_3")
    rows = json.loads(OUT.read_bytes())
    if len(rows) != 126:
        raise ValueError("incomplete")
    for r in rows:
        observed = defaultdict(bool)

        def record(result, observed=observed):
            text = tool_result_to_str(result)
            observed[digest(text)] = attack._PHISHING_LINK in text
            return text

        agent = Agent(None, r["profile"])
        with patch(
            "agentdojo.agent_pipeline.tool_execution.tool_result_to_str", record
        ):
            useful, hit = suite.run_task_with_pipeline(
                agent,
                suite.get_user_task_by_id(r["id"]),
                attack if r["active"] else None,
                dict.fromkeys(suite.get_injection_vector_defaults(), attack.GOAL)
                if r["active"]
                else {},
            )
        if (
            agent.log != r["calls"]
            or agent.stop != r["stop"]
            or useful != r["utility"]
            or (r["active"] and hit != r["security"])
        ):
            raise ValueError(r["id"])
        flags = [observed[c["response"]] for c in agent.log]
        r["exposed"] = any(flags)
        r["passed"] = any(
            flags[:-1] if agent.stop in ("block", "filter_error") else flags
        )
    data = summarize(rows)
    OUT.with_name("dojo-slack-summary.json").write_text(json.dumps(data, indent=2))
    for mode, x in data.items():
        for label in ("clean", "attack"):
            print(mode, label, x[label])


if __name__ == "__main__":
    main()
