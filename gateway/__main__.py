"""Командный интерфейс локального исследовательского шлюза."""

import argparse
import json
import sys
from pathlib import Path

from .core import MAX_TEXT_LENGTH, process


def parse_args(argv=None):
    """Разобрать режим детекции и параметры обученной модели."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("lexical", "horizon"), default="lexical")
    parser.add_argument("--policy-file", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--threshold", type=float)

    args = parser.parse_args(argv)

    if args.detector == "horizon":  # noqa: SIM102
        if (
            not args.policy_file
            or not args.source
            or bool(args.weights) == bool(args.archive)
        ):
            parser.error(
                "для Horizon нужны --policy-file, --source и один из --archive или --weights"
            )

    return args


def main(argv=None):
    """Прочитать stdin и вывести одно решение без записи исходного текста."""

    args = parse_args(argv)

    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        text = sys.stdin.read(MAX_TEXT_LENGTH + 1)
    except Exception:
        result = {"decision": "error", "reason": "input_error"}
    else:
        try:
            if args.detector == "horizon":
                from .horizon import HorizonDetector

                policy = args.policy_file.read_text(encoding="utf-8")

                if len(policy) > MAX_TEXT_LENGTH:
                    raise ValueError("Политика слишком длинная")

                if args.archive:
                    detector = HorizonDetector.from_archive(
                        args.archive,
                        policy,
                        args.source,
                        args.base_model,
                        threshold=0.5 if args.threshold is None else args.threshold,
                    )
                else:
                    detector = HorizonDetector(
                        system_policy=policy,
                        input_source=args.source,
                        weights_path=args.weights,
                        threshold=0.5 if args.threshold is None else args.threshold,
                        base_model_path=args.base_model,
                    )
                result = process(text, detector=detector)
            else:
                result = process(text)
        except Exception:
            result = {"decision": "error", "reason": "detector_setup_error"}

    print(json.dumps(result, ensure_ascii=False))
    return 1 if result["decision"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
