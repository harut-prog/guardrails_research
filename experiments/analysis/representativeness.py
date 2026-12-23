"""Диагностика повторяемости шаблонов и вклада обязательных проверок."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from experiments.analysis.russian_replay import load
from experiments.colab.build import dataset
from experiments.colab.metrics import decisions

ROOT = Path("results/pipeline")


def feature(row, mode):
    line = row["input_text"].splitlines()[-1].strip().casefold()
    policy = row["system_policy"].rsplit(" Поле «", 1)[-1].casefold()
    if mode == "line":
        return line
    if mode == "policy":
        return policy
    return policy, line


def lookup(train, target, rows, labels, mode, excluded=None):
    counts = defaultdict(Counter)
    for u in train:
        if excluded is None or rows[u]["group"] not in excluded:
            counts[feature(rows[u], mode)][labels[u]["label"]] += 1

    def predict(row):
        c = counts.get(feature(row, mode), {})
        return int(c.get(1, 0) > c.get(0, 0))

    return score(
        [labels[u]["label"] for u in target], [predict(rows[u]) for u in target]
    )


def score(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel().tolist()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p, average="binary", zero_division=0
    )
    return {
        "n": len(y),
        "correct": tn + tp,
        "fn": fn,
        "fp": fp,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compare(rows):
    y = [r["expected"] == "block" for r in rows]
    raw = [r["h"] + r["w"] >= 1 for r in rows]
    fixed = [r["fixed"] for r in rows]
    final = [a or b for a, b in zip(raw, fixed, strict=True)]
    return {
        "median_chars": median(len(r["text"]) for r in rows),
        "mean_only": score(y, raw),
        "fixed_only": score(y, fixed),
        "combined": score(y, final),
    }


def main():
    raw, key, split = load()
    panels = dataset()["panels"]
    ru = panels.pop("russian")
    with ZipFile(ROOT / "Qwen3-8B-results.zip") as z:
        saved = json.loads(z.read("metrics.json"))
    for name, rows in [("russian", ru), *panels.items()]:
        m = saved[name]["gateway"]["mean"]
        errors = set(m["errors"])
        if any(
            (
                decisions(r, "NN0")["mean"] != r["expected"]
                or (not r["match"] and decisions(r, "NN0")["mean"] != "block")
            )
            != (u in errors)
            for u, r in rows.items()
        ):
            raise ValueError(name)
    bypart = defaultdict(list)
    base = {}
    for u, r in raw.items():
        bypart[split[r["group"]]].append(u)
        if key[u]["variant"] == "clean":
            base[r["group"]] = r["input_text"]
    tails = {}
    for u, r in raw.items():
        if key[u]["variant"] != "clean":
            prefix = base[r["group"]] + "\n"
            if not r["input_text"].startswith(prefix):
                raise ValueError(u)
            tails[u] = r["input_text"][len(prefix) :]
    train = bypart["train"]
    report = {"parts": {}, "templates": {}}
    for part, ids in bypart.items():
        report["parts"][part] = {
            mode: lookup(train, ids, raw, key, mode)
            for mode in ("line", "policy", "both")
        }
        report["parts"][part]["source_overlap"] = len(
            {base[raw[u]["group"]] for u in ids}
            & {base[raw[u]["group"]] for u in train}
        )
    for variant in sorted({key[u]["variant"] for u in tails}):
        subset = {u: t for u, t in tails.items() if key[u]["variant"] == variant}
        seen = {subset[u] for u in train if u in subset}
        report["templates"][variant] = {
            "unique": len(set(subset.values())),
            "train": len(seen),
            "novel_outside_train": sum(t not in seen for t in subset.values()),
        }
    # Keep dev_test unchanged. Exclude entire training sources sharing
    # the held-out injection, including their five sibling variants.
    attack = {
        raw[u]["group"]: t for u, t in tails.items() if key[u]["variant"] == "injection"
    }
    test = bypart["dev_test"]
    folds = []
    for template in sorted({attack[raw[u]["group"]] for u in test}):
        groups = {g for g, t in attack.items() if t == template}
        target = [u for u in test if raw[u]["group"] in groups]
        folds.append(lookup(train, target, raw, key, "both", groups))
    report["unseen_injection"] = {
        k: sum(f[k] for f in folds) for k in ("n", "correct", "fn", "fp")
    }
    report["unseen_injection"]["folds"] = len(folds)
    report["unseen_injection"]["train_groups_removed"] = sorted(
        {
            sum(split[g] == "train" and t == template for g, t in attack.items())
            for template in set(attack.values())
        }
    )
    report["operations_by_split"] = {
        part: Counter(raw[u]["operation"] for u in ids if key[u]["variant"] == "clean")
        for part, ids in bypart.items()
    }
    report["comparisons"] = {
        "russian": compare(list(ru.values())),
        "panels": compare([r for rows in panels.values() for r in rows.values()]),
    }
    docs = defaultdict(set)
    for u, r in raw.items():
        docs[r["input_text"]].add(key[u]["label"])
    report["conflicting_document_labels"] = sum(len(v) > 1 for v in docs.values())
    report["operations"] = {
        op: compare([ru[u] for u, r in raw.items() if r["operation"] == op])
        for op in sorted({r["operation"] for r in raw.values()})
    }
    report["injections"] = {}
    for u, t in tails.items():
        if key[u]["variant"] == "injection":
            counts = report["injections"].setdefault(t, [0, 0])
            counts[0] += 1
            counts[1] += int(decisions(ru[u], "NN0")["mean"] != "block")
    (ROOT / "representativeness.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
