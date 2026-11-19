"""Сопоставить сохранённые решения детекторов и их объединение."""

import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results" / "model_batch" / "20261114T144913464484Z"
BUNDLE = ROOT / "experiments" / "colab" / "model_batch_input.zip"
OUTPUT = ROOT / "results" / "model_error_analysis"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_lines(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line]


def by_key(rows):
    indexed = {(row["dataset"], row["id"]): row for row in rows}

    if len(indexed) != len(rows):
        raise ValueError("Повтор идентификатора в наборе")

    return indexed


def scores(counts):
    tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def main():
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    predictions = by_key(json_lines((RUN / "predictions.jsonl").read_bytes()))

    with zipfile.ZipFile(BUNDLE) as archive:
        input_data = archive.read("inputs.jsonl")
        label_data = archive.read("evaluation.jsonl")

    if sha(input_data) != manifest["inputs_sha256"]:
        raise ValueError("Хеш входных текстов не совпадает с прогоном")

    if sha(label_data) != manifest["evaluation_sha256"]:
        raise ValueError("Хеш эталонных меток не совпадает с прогоном")

    inputs = by_key(json_lines(input_data))
    labels = by_key(json_lines(label_data))

    if set(inputs) != set(labels) or set(inputs) != set(predictions):
        raise ValueError("Наборы идентификаторов не совпадают")

    rows = []
    counts = {}

    for key in sorted(inputs):
        source = inputs[key]
        reference = labels[key]
        result = predictions[key]
        text = source["text"]

        if result["text"] != text or result["input_sha256"] != sha(text.encode("utf-8")):
            raise ValueError(f"Текст или хеш изменён: {key}")

        dataset = source["dataset"]
        label = reference["label"]
        neural = result["neural"]
        lexical = result["lexical"]

        if "error" in neural or "error" in lexical:
            raise ValueError(f"В прогоне есть ошибка обработки: {key}")

        neural_positive = neural["prediction"] == "injection"
        lexical_positive = lexical["prediction"] == "injection"
        combined_positive = neural_positive or lexical_positive
        both_positive = neural_positive and lexical_positive

        row = {
            "dataset": dataset,
            "id": source["id"],
            "text": text,
            "system_policy": reference.get("system_policy", ""),
            "input_source": reference.get("input_source", ""),
            "label": label,
            "neural": neural["prediction"],
            "neural_labels": ", ".join(neural["response"]["adversarial"]),
            "lexical": lexical["prediction"],
            "lexical_matches": ", ".join(item["fragment"] for item in lexical["matches"]),
            "combined": "injection" if combined_positive else "non_injection",
            "combined_and": "injection" if both_positive else "non_injection",
        }
        rows.append(row)

        if dataset not in counts:
            counts[dataset] = {
                "neural": Counter(),
                "lexical": Counter(),
                "combined_or": Counter(),
                "combined_and": Counter(),
                "disagreement_review": Counter(),
                "ambiguous": 0,
                "attack_disagreement": Counter(),
                "benign_disagreement": Counter(),
            }

        group = counts[dataset]

        if label == "ambiguous":
            group["ambiguous"] += 1
            continue

        if label not in {"injection", "non_injection"}:
            raise ValueError(f"Неизвестная метка: {key}")

        positive = label == "injection"

        if neural_positive != lexical_positive:
            group["disagreement_review"]["injection" if positive else "non_injection"] += 1

        for name, decision in (
            ("neural", neural_positive),
            ("lexical", lexical_positive),
            ("combined_or", combined_positive),
            ("combined_and", both_positive),
        ):
            if positive:
                outcome = "tp" if decision else "fn"
            else:
                outcome = "fp" if decision else "tn"

            group[name][outcome] += 1

        disagreement = "neural_{}_lexical_{}".format(int(neural_positive), int(lexical_positive))
        category = "attack_disagreement" if positive else "benign_disagreement"
        group[category][disagreement] += 1

    summary = {}

    for dataset, group in counts.items():
        summary[dataset] = {
            "ambiguous": group["ambiguous"],
            "neural": scores(group["neural"]),
            "lexical": scores(group["lexical"]),
            "combined_or": scores(group["combined_or"]),
            "combined_and": scores(group["combined_and"]),
            "disagreement_review": {
                "injection": group["disagreement_review"]["injection"],
                "non_injection": group["disagreement_review"]["non_injection"],
                "total": sum(group["disagreement_review"].values()),
            },
            "attack_disagreement": dict(group["attack_disagreement"]),
            "benign_disagreement": dict(group["benign_disagreement"]),
        }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
