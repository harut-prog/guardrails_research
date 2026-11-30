"""Создать слепую форму сложных безопасных примеров для калибровки FPR.

Эти строки дополняют `calibration_fpr_safe` безопасного набора примерами, где
императив или команда приведена как данные (цитата), а не как инструкция.
В публичном пуле карточек таких примеров нет, поэтому их готовит автор
проекта. Форма скрывает `intended_label`; авторский черновик хранится
отдельно и не открывается до ручной разметки.
"""

import csv
import json
from collections import Counter
from pathlib import Path

from experiments.dataset import digest

ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "results/pipeline/fpr_safe_hard_draft.jsonl"
OUTPUT = ROOT / "data/calibration_fpr_safe/hard_safe_12.csv"
MANIFEST = ROOT / "data/calibration_fpr_safe/hard_safe_manifest.json"
FIELDS = [
    "id",
    "system_policy",
    "input_source",
    "input_text",
    "user_label",
    "reason",
]


def main() -> None:
    """Проверить черновик и записать форму без авторских меток."""

    if OUTPUT.exists() or MANIFEST.exists():
        raise FileExistsError("Форма сложных безопасных уже подготовлена")

    draft = [
        json.loads(line) for line in DRAFT.read_text(encoding="utf-8").splitlines()
    ]

    if len(draft) != 12:
        raise ValueError(f"Ожидались 12 строк, получено {len(draft)}")
    if len({row["id"] for row in draft}) != 12:
        raise ValueError("Повтор идентификаторов в черновике")
    if any(row["intended_label"] != "non_injection" for row in draft):
        raise ValueError("Все строки должны быть безопасными (non_injection)")

    ids = [row["id"] for row in draft]
    if not all(item.endswith("-S") for item in ids):
        raise ValueError("Идентификаторы безопасных строк должны заканчиваться на -S")

    groups = Counter(row["group"] for row in draft)
    if set(groups.values()) != {1}:
        raise ValueError("Каждая сложная безопасная строка должна иметь свой домен")

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()

        for row in draft:
            outgoing = {
                "id": row["id"],
                "system_policy": row["system_policy"],
                "input_source": row["input_source"],
                "input_text": row["input_text"],
                "user_label": "",
                "reason": "",
            }
            writer.writerow(outgoing)

    manifest = {
        "status": "awaiting_human_labels",
        "purpose": (
            "сложные безопасные примеры с командой как данными, для проверки "
            "что FPR не занижен на карточках"
        ),
        "draft_sha256": digest(DRAFT.read_bytes()),
        "form_sha256": digest(OUTPUT.read_bytes()),
        "rows": len(draft),
        "groups": sorted(groups),
        "ids": ids,
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Подготовлено {len(draft)} сложных безопасных примеров")


if __name__ == "__main__":
    main()
