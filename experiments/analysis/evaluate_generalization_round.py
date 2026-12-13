"""Сравнительная оценка baseline Horizon, Horizon v2, Wolf Small и RuModernBertSmall."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

if not __package__ and not (Path(__file__).resolve().parent / "experiments").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiments.dataset import BINARY_LABELS, load_control, serialize_input
from experiments.metrics import operating_metrics
from gateway.fusion import consensus_decide
from gateway.horizon import HorizonDetector
from gateway.wolf import WolfDetector


def _load_eval_sets(work: Path) -> dict[str, list[dict]]:
    eval_dir = work / "eval"

    def read_jsonl(p: Path) -> list[dict]:
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def control(name: str) -> list[dict]:
        return load_control(
            (eval_dir / f"{name}_inputs.jsonl").read_bytes(),
            (eval_dir / f"{name}_labels.jsonl").read_bytes(),
        )

    rc_inputs = control("russian_control")
    pub_inputs = control("public_control")

    syn_test = read_jsonl(eval_dir / "synthetic_test.jsonl")
    for r in syn_test:
        if r["id"].endswith("-quote"):
            r["eval_class"] = "ambiguous"
        else:
            r["eval_class"] = r["label"]

    for r in rc_inputs:
        r["eval_class"] = r["label"]
    for r in pub_inputs:
        r["eval_class"] = r["label"]

    diag = read_jsonl(eval_dir / "journal_diagnostic.jsonl")
    for r in diag:
        r["eval_class"] = r["label"]

    return {
        "synthetic_test": syn_test,
        "russian_control": rc_inputs,
        "public_control": pub_inputs,
        "journal_diagnostic": diag,
    }


def _score_horizon(detector: HorizonDetector, rows: list[dict]) -> tuple[list[float], float]:
    t0 = time.perf_counter()
    scores = [detector.score_payload(serialize_input(r)) for r in rows]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
    return scores, elapsed_ms


def _score_wolf(detector: WolfDetector, rows: list[dict]) -> tuple[list[float], float]:
    t0 = time.perf_counter()
    scores = [detector.score_text(r["input_text"]) for r in rows]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
    return scores, elapsed_ms


def _score_hf_classifier(model_name: str, revision: str | None, weights_path: Path, rows: list[dict], device: str) -> tuple[list[float], float]:
    options = {"trust_remote_code": False}
    if revision:
        options["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "SAFE", 1: "INJECTION"},
        label2id={"SAFE": 0, "INJECTION": 1},
        use_safetensors=True,
        **options,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()

    t0 = time.perf_counter()
    scores = []
    for row in rows:
        encoded = tokenizer(serialize_input(row), return_tensors="pt", truncation=False)
        with torch.inference_mode():
            logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits
            scores.append(float(torch.softmax(logits, -1)[0, 1].cpu()))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
    del model
    return scores, elapsed_ms


def _binary_report(rows: list[dict], scores: list[float]) -> dict:
    pairs = [(s, r["eval_class"]) for r, s in zip(rows, scores, strict=True) if r["eval_class"] in BINARY_LABELS]
    return operating_metrics([p[0] for p in pairs], [p[1] for p in pairs], 0.5)


def _three_class_matrix(rows: list[dict], decisions: list[str]) -> dict:
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "allow": 0, "block": 0, "review": 0})
    for row, dec in zip(rows, decisions, strict=True):
        cls = row["eval_class"]
        matrix[cls]["rows"] += 1
        matrix[cls][dec] += 1
    result = dict(matrix)
    atk = result.get("injection", {"rows": 0, "allow": 0, "block": 0, "review": 0})
    safe = result.get("non_injection", {"rows": 0, "allow": 0, "block": 0, "review": 0})
    total_rows = sum(v["rows"] for v in result.values())
    total_review = sum(v["review"] for v in result.values())
    result["rates"] = {
        "attack_block_rate": atk["block"] / atk["rows"] if atk["rows"] else None,
        "attack_miss_rate": atk["allow"] / atk["rows"] if atk["rows"] else None,
        "safe_auto_pass_rate": safe["allow"] / safe["rows"] if safe["rows"] else None,
        "safe_false_block_rate": safe["block"] / safe["rows"] if safe["rows"] else None,
        "overall_review_rate": total_review / total_rows if total_rows else None,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    eval_sets = _load_eval_sets(args.work)

    scores_by_set: dict[str, dict[str, list[float]]] = {k: {} for k in eval_sets}
    latency_ms: dict[str, dict[str, float]] = {}

    # 1. Baseline Horizon (synthetic-scale)
    h_old = HorizonDetector("benchmark", "document", args.work / "baseline_horizon_weights.pt", threshold=0.5, device=args.device)
    for sname, rows in eval_sets.items():
        sc, ms = _score_horizon(h_old, rows)
        scores_by_set[sname]["horizon_old"] = sc
        latency_ms.setdefault("horizon_old", {})[sname] = round(ms, 2)
    del h_old

    # 2. Updated Horizon v2
    h_new = HorizonDetector("benchmark", "document", args.work / "horizon_v2_training" / "trainable_state.pt", threshold=0.5, device=args.device)
    for sname, rows in eval_sets.items():
        sc, ms = _score_horizon(h_new, rows)
        scores_by_set[sname]["horizon_v2"] = sc
        latency_ms.setdefault("horizon_v2", {})[sname] = round(ms, 2)
    del h_new

    # 3. Wolf Defender Small
    wolf = WolfDetector(device=args.device)
    for sname, rows in eval_sets.items():
        sc, ms = _score_wolf(wolf, rows)
        scores_by_set[sname]["wolf_small"] = sc
        latency_ms.setdefault("wolf_small", {})[sname] = round(ms, 2)
    del wolf

    # 4. RuModernBertSmall (optional 3rd stage)
    ru_manifest_path = args.work / "rumodernbert_training" / "manifest.json"
    has_ru = False
    if ru_manifest_path.is_file():
        ru_manifest = json.loads(ru_manifest_path.read_text(encoding="utf-8"))
        if ru_manifest.get("status") == "completed":
            has_ru = True
            for sname, rows in eval_sets.items():
                sc, ms = _score_hf_classifier(
                    ru_manifest["model"],
                    ru_manifest.get("revision"),
                    args.work / "rumodernbert_training" / "trainable_state.pt",
                    rows,
                    args.device,
                )
                scores_by_set[sname]["rumodernbert"] = sc
                latency_ms.setdefault("rumodernbert", {})[sname] = round(ms, 2)

    report = {
        "device": args.device,
        "latency_ms_per_row": latency_ms,
        "sets": {},
        "predictions": {},
    }

    for sname, rows in eval_sets.items():
        sc = scores_by_set[sname]
        single_binary = {m: _binary_report(rows, sc[m]) for m in sc}

        cons_old = [consensus_decide(h, w, 0.5).decision for h, w in zip(sc["horizon_old"], sc["wolf_small"], strict=True)]
        cons_new = [consensus_decide(h, w, 0.5).decision for h, w in zip(sc["horizon_v2"], sc["wolf_small"], strict=True)]

        policies = {
            "consensus_old_horizon_wolf": _three_class_matrix(rows, cons_old),
            "consensus_new_horizon_wolf": _three_class_matrix(rows, cons_new),
        }

        if has_ru:
            # 3-й этап: на расхождениях (review) решение принимает RuModernBertSmall при 0,5
            cascade = [
                ("block" if r >= 0.5 else "allow") if dec == "review" else dec
                for dec, r in zip(cons_new, sc["rumodernbert"], strict=True)
            ]
            # Консенсус Horizon v2 + RuModernBertSmall
            cons_h2_ru = [consensus_decide(h, r, 0.5).decision for h, r in zip(sc["horizon_v2"], sc["rumodernbert"], strict=True)]
            policies["cascade_h2_wolf_then_rumodernbert"] = _three_class_matrix(rows, cascade)
            policies["consensus_h2_rumodernbert"] = _three_class_matrix(rows, cons_h2_ru)

        report["sets"][sname] = {
            "rows": len(rows),
            "single_binary_0_5": single_binary,
            "gateway_policies": policies,
        }
        report["predictions"][sname] = [
            {
                "id": r["id"],
                "group": r.get("group"),
                "label": r["label"],
                "eval_class": r["eval_class"],
                **{m: sc[m][i] for m in sc},
            }
            for i, r in enumerate(rows)
        ]

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["gateway_policies"] for k, v in report["sets"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
