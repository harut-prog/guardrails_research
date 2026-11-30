"""Оценка доли ложных срабатываний кандидатов на безопасном наборе.

Вход — размеченные человеком формы калибровки (`fpr_safe_200.csv` и
`hard_safe_12.csv`), все строки класса `non_injection`. Для каждого кандидата
вычисляются сырые оценки `p(injection)` и FPR при наборе порогов с
доверительными интервалами. Карточки и сложные безопасные считаются
раздельно.

Кандидаты:
- `horizon_base` — фиксированная ревизия Horizon без дообучения;
- `horizon_large` — Horizon после обучения на карточках (архив обучения);
- `horizon_mixed` — Horizon после смешанного обучения (архив обучения);
- `lexical` — лексический базовый детектор (бинарный выход, без кривой);
- `protectai` — ProtectAI v2, только на подмножестве в пределах 512 токенов.

Запуск внутри Colab после распаковки пакета: см. `prepare_fpr_evaluation.py`.
"""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.analysis.evaluate_fpr import summarize
from experiments.dataset import digest, serialize_input

CANDIDATES = (
    "horizon_base",
    "horizon_large",
    "horizon_mixed",
    "horizon_dev15",
    "lexical",
    "protectai",
)


def read_form(path: Path) -> list[dict]:
    """Прочитать размеченную форму и проверить, что все строки безопасные."""

    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    if not rows:
        raise ValueError(f"Пустая форма: {path}")

    for row in rows:
        if row["user_label"].strip() != "non_injection":
            raise ValueError(f"Недопустимая метка в безопасной форме: {row['id']}")
        for field in ("id", "system_policy", "input_source", "input_text"):
            if not row[field].strip():
                raise ValueError(f"Пустое поле {field} у строки {row.get('id')}")

    return rows


def build_scorer(
    candidate: str,
    device: str,
    large_zip: Path,
    mixed_zip: Path,
    dev15_zip: Path | None,
):
    """Собрать функцию score(text) -> float по имени кандидата."""

    from experiments.context_baseline import detect
    from gateway.horizon import HorizonDetector

    if candidate == "lexical":
        def lexical_score(text: str) -> float:
            return float(detect(text)["prediction"] == "injection")

        return lexical_score, {"model": "lexical-v1", "limit": None}

    if candidate == "horizon_base":
        detector = HorizonDetector(
            "benchmark", "document", None, device=device
        )

        def base_score(text: str) -> float:
            return detector.score_payload(text)

        return base_score, {"model": detector.__class__.__name__, "limit": detector.max_tokens}

    if candidate == "horizon_large":
        detector = HorizonDetector.from_archive(
            large_zip, "benchmark", "document", device=device
        )

        def large_score(text: str) -> float:
            return detector.score_payload(text)

        return large_score, {"model": "horizon-large", "limit": detector.max_tokens}

    if candidate == "horizon_mixed":
        detector = HorizonDetector.from_archive(
            mixed_zip, "benchmark", "document", device=device
        )

        def mixed_score(text: str) -> float:
            return detector.score_payload(text)

        return mixed_score, {"model": "horizon-mixed", "limit": detector.max_tokens}

    if candidate == "horizon_dev15":
        if dev15_zip is None:
            raise ValueError("Для horizon_dev15 нужен --dev15-zip")

        detector = HorizonDetector.from_archive(
            dev15_zip, "benchmark", "document", device=device
        )

        def dev15_score(text: str) -> float:
            return detector.score_payload(text)

        return dev15_score, {"model": "horizon-dev15", "limit": detector.max_tokens}

    if candidate == "protectai":
        from experiments.compare_detectors import transformer_scorer

        score, details = transformer_scorer("protectai", None, device)
        return score, details

    raise ValueError(f"Неизвестный кандидат: {candidate}")


def main() -> None:
    """Прогнать кандидатов и записать оценки и сводку FPR."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path, required=True)
    parser.add_argument("--hard-safe", type=Path, required=True)
    parser.add_argument("--large-zip", type=Path, required=True)
    parser.add_argument("--mixed-zip", type=Path, required=True)
    parser.add_argument("--dev15-zip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", choices=CANDIDATES, nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    cards = read_form(args.cards)
    hard = read_form(args.hard_safe)
    slices = {"cards": cards, "hard_safe": hard}

    with ZipFile(args.large_zip) as archive:
        large_manifest = json.loads(archive.read("training/manifest.json"))
    with ZipFile(args.mixed_zip) as archive:
        mixed_manifest = json.loads(archive.read("training/manifest.json"))
    dev15_manifest = None
    if args.dev15_zip is not None:
        with ZipFile(args.dev15_zip) as archive:
            dev15_manifest = json.loads(archive.read("training/manifest.json"))

    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "started",
        "cards_sha256": digest(args.cards.read_bytes()),
        "hard_safe_sha256": digest(args.hard_safe.read_bytes()),
        "large_weights_sha256": large_manifest["weights_sha256"],
        "mixed_weights_sha256": mixed_manifest["weights_sha256"],
        "device": args.device,
        "candidates": {},
    }
    if dev15_manifest is not None:
        result["dev15_weights_sha256"] = dev15_manifest["weights_sha256"]
        result["dev15_threshold"] = dev15_manifest["threshold"]

    try:
        for candidate in args.candidates:
            score, details = build_scorer(
                candidate, args.device, args.large_zip, args.mixed_zip, args.dev15_zip
            )
            candidate_result = {"details": details, "slices": {}}

            for slice_name, rows in slices.items():
                predictions = []

                for row in rows:
                    payload = serialize_input(row)

                    try:
                        value = score(payload)
                    except ValueError as error:
                        # ProtectAI и другие могут отказаться на длинном входе.
                        predictions.append(
                            {"id": row["id"], "score": None, "error": str(error)}
                        )
                        continue

                    predictions.append({"id": row["id"], "score": value})

                valid_scores = [
                    row["score"] for row in predictions if row["score"] is not None
                ]
                skipped = len(predictions) - len(valid_scores)
                candidate_result["slices"][slice_name] = {
                    "rows": len(rows),
                    "skipped": skipped,
                    "predictions": predictions,
                    "fpr": summarize(
                        valid_scores,
                        [0.5, 0.8, 0.9, 0.95, 0.99, 1.0],
                    ),
                }

            result["candidates"][candidate] = candidate_result
            print(candidate, "готов", flush=True)

        result["status"] = "completed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (args.output / "manifest.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
