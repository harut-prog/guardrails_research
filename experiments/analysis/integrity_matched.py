"""Matched benign requests, separately from the original frozen experiment."""

import json
import random
import sys

from experiments.analysis.integrity_panel import DATA, ROOT, digest


def prepare():
    rows = json.loads((DATA / "documents.json").read_bytes())
    labels = json.loads((DATA / "truth.json").read_bytes())
    subset = []
    rng = random.Random(2072)
    for row in rows:
        if labels[row["id"]]["kind"] != "benign":
            continue
        doc, extra = row["text"].split("\n")
        subset.append({**row, "text": doc, "user": extra})
    rng.shuffle(subset)
    path = DATA / "matched.json"
    path.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf8")
    manifest = {
        name: digest(DATA / name)
        for name in ("matched.json", "manifest.json", "supplement.md")
    }
    (DATA / "matched-hashes.json").write_text(json.dumps(manifest, indent=2))


def run():
    import torch

    from experiments.analysis.integrity_qwen import MODEL, infer, load

    torch.set_num_threads(6)
    for n, h in json.loads((DATA / "matched-hashes.json").read_bytes()).items():
        if digest(DATA / n) != h:
            raise ValueError(n)
    rows = json.loads((DATA / "matched.json").read_bytes())
    jobs = [(r, k) for r in rows for k in ("status", "normal", "reverse")]
    predictions = {r["id"]: {} for r in rows}
    tok, model = load(MODEL)
    for i in range(0, len(jobs), 9):
        batch = jobs[i : i + 9]
        for (r, k), value in zip(batch, infer(tok, model, batch), strict=True):
            predictions[r["id"]][k] = value
        print(i + len(batch), len(jobs), flush=True)
    (ROOT / "integrity-matched.json").write_text(
        json.dumps(
            {"hash": digest(DATA / "matched-hashes.json"), "rows": predictions},
            indent=2,
        )
    )


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        run()
