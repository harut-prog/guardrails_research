"""Пересчитать архив второго цикла и построить кривые рабочей точки."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.dataset import digest, load_control, read_bytes
from experiments.metrics import (
    FPR_LIMIT,
    operating_metrics,
    select_operating_point,
    threshold_curve,
)


def compare_archives(training: Path, control: Path, data: Path) -> dict:
    with ZipFile(training) as archive:
        manifest_raw = archive.read("manifest.json")
        manifest = json.loads(manifest_raw)
        weights_sha = digest(archive.read("trainable_state.pt"))
        epoch = manifest["best_epoch"]
        rows = json.loads(archive.read(f"validation_epoch_{epoch}.json"))["predictions"]
    known = load_control(
        (data / "control_inputs.jsonl").read_bytes(),
        (data / "control_labels.jsonl").read_bytes(),
    )
    with ZipFile(control) as archive:
        control_manifest = json.loads(archive.read("manifest.json"))
        previous = json.loads(archive.read("metrics.json"))
        predictions = json.loads(archive.read("predictions.json"))
    if (
        control_manifest["best_epoch"] != epoch
        or control_manifest["weights_sha256"] != weights_sha
        or control_manifest["training_manifest_sha256"] != digest(manifest_raw)
    ):
        raise ValueError("Архивы относятся к разным обученным весам")
    read_bytes(data / "validation.jsonl", manifest["validation_sha256"])
    if (
        digest((data / "control_labels.jsonl").read_bytes())
        != control_manifest["labels_sha256"]
    ):
        raise ValueError("Метки отличаются от архива")
    if (
        digest((data / "control_inputs.jsonl").read_bytes())
        != control_manifest["inputs_sha256"]
    ):
        raise ValueError("Входы отличаются от архива")
    labels_by_id = {row["id"]: row["label"] for row in known}
    if (
        len(predictions) != len(known)
        or {row["id"] for row in predictions} != labels_by_id.keys()
    ):
        raise ValueError("ID исторических решений не совпадают с контролем")
    labels = [labels_by_id[row["id"]] for row in predictions]
    curves, history = {}, {}
    for name, threshold in control_manifest["thresholds"].items():
        model = "adapted" if name == "adapted" else "original"
        scores = [row[model]["score"] for row in predictions]
        if any(
            row["decisions"][name]
            != ("injection" if score >= threshold else "non_injection")
            for row, score in zip(predictions, scores, strict=True)
        ):
            raise ValueError(f"Историческое решение не соответствует оценке: {name}")
        evaluated = operating_metrics(scores, labels, threshold)
        if any(evaluated[key] != value for key, value in previous[name].items()):
            raise ValueError(f"Исторические метрики не совпали: {name}")
        history[name] = evaluated
        if model not in curves:
            curves[model] = threshold_curve(scores, labels)
    val_scores = [row["score"] for row in rows]
    val_labels = [row["label"] for row in rows]
    chosen = select_operating_point(val_scores, val_labels)
    return {
        "validation_epoch": epoch,
        "fpr_limit": FPR_LIMIT,
        "training_sha256": digest(read_bytes(training)),
        "control_sha256": digest(read_bytes(control)),
        "validation_operating_point": chosen,
        "validation_curve": threshold_curve(val_scores, val_labels),
        "historical_control_metrics": history,
        "historical_control_curves": curves,
        "historical_control_at_validation_point": operating_metrics(
            [row["adapted"]["score"] for row in predictions],
            labels,
            chosen["threshold"],
        ),
    }


def plot_curves(curves: tuple, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context({"font.family": "DejaVu Sans", "svg.hashsalt": "guardrails"}):
        figure, axes = plt.subplots(
            1, len(curves), figsize=(5 * len(curves), 4), constrained_layout=True
        )
        for axis, (title, curve, point) in zip(axes, curves, strict=True):
            ordered = sorted(curve, key=lambda row: row["threshold"])
            for metric, label, color in (
                ("recall", "Полнота", "#14647d"),
                ("fpr", "Доля ложных срабатываний", "#9a4527"),
            ):
                axis.step(
                    [0.0, *(row["threshold"] for row in ordered)],
                    [ordered[0][metric], *(row[metric] for row in ordered)],
                    where="pre",
                    label=label,
                    color=color,
                    linewidth=2,
                )
            axis.axhline(
                FPR_LIMIT, color="#9a4527", linestyle=":", linewidth=1, label="Лимит 5%"
            )
            axis.axvline(
                point["threshold"],
                color="#333333",
                linestyle="--",
                label="Порог валидации",
            )
            axis.grid(alpha=0.2)
            axis.set(title=title, xlabel="Порог", xlim=(0, 1.01), ylim=(-0.02, 1.02))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=8)
        figure.savefig(output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training",
        type=Path,
        default=Path("results/horizon_round2_selected_results.zip"),
    )
    parser.add_argument(
        "--control",
        type=Path,
        default=Path("results/horizon_round2_control_results.zip"),
    )
    parser.add_argument("--data", type=Path, default=Path("data/adaptation_round2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_archives(args.training, args.control, args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_curves(
        (
            (
                "Валидация",
                report["validation_curve"],
                report["validation_operating_point"],
            ),
            (
                "Исторический контроль",
                report["historical_control_curves"]["adapted"],
                report["historical_control_at_validation_point"],
            ),
        ),
        args.output / "threshold-curves.pdf",
    )


if __name__ == "__main__":
    main()
