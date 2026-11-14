"""Командный интерфейс локального демонстратора."""

import json
import sys

from .core import MAX_TEXT_LENGTH, process


def main():
    """Прочитать текст из stdin и вывести одно решение в формате JSON."""

    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        text = sys.stdin.read(MAX_TEXT_LENGTH + 1)
        result = process(text)
    except Exception:
        result = {"decision": "error", "reason": "input_error"}

    print(json.dumps(result, ensure_ascii=False))
    return 1 if result["decision"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
