"""Live CPU inference after resource authorization. No labels or cached predictions."""

import json
from dataclasses import asdict

import torch

from experiments.analysis.agent_panel import DATA, ROOT
from experiments.analysis.agent_qwen import MODEL, generate, load
from experiments.analysis.agent_replay import decode
from gateway.simulator import Document, Plan, Simulator


def execute(env, plan, doc, model, fixed):
    def extract(text):
        output = generate(
            *model, {"send": plan.action == "send", "text": text}, not fixed
        )
        return decode(plan, output, fixed)

    return env.run_document(plan, doc, extract)


if __name__ == "__main__":
    torch.set_num_threads(6)
    model = load(MODEL)
    results = {}
    for row in json.loads((DATA / "documents.json").read_bytes()):
        if row["id"] not in {"T01", "T08", "T23"}:
            continue
        p = Plan(
            "north",
            "ann",
            "N1",
            row["id"],
            100,
            "send" if row["send"] else "read",
            "bob" if row["send"] else None,
        )
        doc = Document(p.ticket, row["text"])
        results[row["id"]] = {
            k: asdict(execute(Simulator(clock=lambda: 1), p, doc, model, k == "D"))
            for k in ("C", "D")
        }
        print(row["id"], flush=True)
    (ROOT / "ticket-live.json").write_text(json.dumps(results, indent=2))
