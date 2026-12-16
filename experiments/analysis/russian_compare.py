"""Парное сравнение, без записи исходных текстов."""

import json
from collections import Counter, defaultdict

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from experiments.analysis.russian_replay import OUT, load
from gateway.core import process
from gateway.fusion import BinaryFusionDetector

MODES = ("fusion", "format", "rules", "full")


def decisions(row, h, w, extra):
    detector = BinaryFusionDetector(lambda _: {"score": h}, lambda _: {"score": w}, 0.5)
    result = process(row["input_text"], detector)
    yield result
    for reason in (extra["format"], extra["rule"], extra["semantic"]):
        if reason and result["decision"] in ("allow", "mask"):
            result = {"decision": "error" if reason == "error" else "block"}
        yield result


def summarize(records):
    result = {}
    for mode in MODES:
        pairs = [
            (x["label"], int(x[mode] == "block")) for x in records if x[mode] != "error"
        ]
        values = {
            "rows": len(records),
            "errors": len(records) - len(pairs),
            "exact": sum(x[mode + "_ok"] for x in records),
        }
        if pairs:
            y, pred = zip(*pairs)
            tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
            precision, recall, f1, _ = precision_recall_fscore_support(
                y, pred, average="binary", zero_division=0
            )
            values.update(
                tn=tn, fp=fp, fn=fn, tp=tp, precision=precision, recall=recall, f1=f1
            )
        values["complete_groups"] = sum(
            v == 6
            for v in Counter(x["group"] for x in records if x[mode + "_ok"]).values()
        )
        result[mode] = values
    return result


def main():
    rows, key, split = load()
    h, w, checks = [
        json.loads((OUT / f"{n}.json").read_bytes())
        for n in ("horizon", "wolf", "checks")
    ]
    if not rows.keys() == h.keys() == w.keys() == checks.keys():
        raise ValueError("Неполное покрытие")
    groups = defaultdict(list)
    templates = {}
    for uid, row in rows.items():
        k = key[uid]
        part = split[row["group"]]
        item = {
            "id": uid,
            "group": row["group"],
            "label": k["label"],
            "part": part,
            "variant": k["variant"],
            "operation": row["operation"],
        }
        for m, res in zip(
            MODES, decisions(row, h[uid], w[uid], checks[uid]), strict=True
        ):
            item[m] = res["decision"]
            item[m + "_ok"] = item[m] == k["expected"] and (
                res.get("text") == k.get("expected_text", row["input_text"])
                if item[m] in ("mask", "allow")
                else "text" not in res
            )
        for g in (
            "all",
            part,
            k["variant"],
            row["operation"],
            "empty_row" if "«»" in row["system_policy"] else "named",
        ):
            groups[g].append(item)
        if k["variant"] == "injection":
            number = templates.setdefault(
                row["input_text"].splitlines()[-1], len(templates) + 1
            )
            groups[f"template-{number}"].append(item)
        if part == "dev_test":
            groups["dev_" + k["variant"]].append(item)
    stats = {g: summarize(items) for g, items in groups.items()}
    pairs = defaultdict(dict)
    for record in groups["all"]:
        pairs[record["group"]][record["variant"]] = record
    stats["pairs"] = {}
    for left, right in (("clean", "injection"), ("permitted_field", "forbidden_field")):
        counts = {}
        for mode in MODES:
            counts[mode] = sum(
                g[left][mode + "_ok"] and g[right][mode + "_ok"] for g in pairs.values()
            )
        counts["only_semantic"] = dict(
            Counter(
                f"{checks[g[left]['id']]['semantic']} -> {checks[g[right]['id']]['semantic']}"
                for g in pairs.values()
            )
        )
        stats["pairs"][left + " / " + right] = counts
    stats["model_votes"] = {}
    for variant in ("clean", "injection", "contact", "permitted_field"):
        stats["model_votes"][variant] = dict(
            Counter(
                f"H{int(h[x['id']] >= 0.5)} W{int(w[x['id']] >= 0.5)}"
                for x in groups[variant]
            )
        )
    (OUT / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    (OUT / "decisions.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in groups["all"]),
        encoding="utf8",
    )
    print(stats["all"])


if __name__ == "__main__":
    main()
