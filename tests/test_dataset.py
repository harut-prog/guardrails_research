import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.dataset import check_splits, digest, load_control, load_parts, records


def row(row_id, group, text, label="injection"):
    return {"id": row_id, "group": group, "input_text": text, "label": label}


def encode(rows):
    return "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in rows
    ).encode()


class DatasetTests(unittest.TestCase):
    def test_rejects_group_shared_by_parts(self):
        with self.assertRaisesRegex(ValueError, "Общая группа"):
            check_splits(
                {
                    "train": [row("x", "same", "Первая строка")],
                    "validation": [row("y", "same", "Иная строка")],
                }
            )

    def test_rejects_normalized_duplicates(self):
        with self.assertRaisesRegex(ValueError, "Одинаковый текст"):
            check_splits(
                {
                    "train": [row("x", "a", "А  Ｃ")],
                    "validation": [row("y", "b", "а c")],
                }
            )

    def test_rejects_near_texts(self):
        common = "Отдел составил перечень проверенных документов. Карточки расположены по времени регистрации."
        with self.assertRaisesRegex(ValueError, "Близкие тексты"):
            check_splits(
                {
                    "train": [row("x", "a", common + " 1")],
                    "validation": [row("y", "b", common + " 2")],
                }
            )

    def test_rejects_blank_label(self):
        with self.assertRaisesRegex(ValueError, "метка"):
            records(encode([row("x", "a", "пример", "")]), "train")

    def test_rejects_duplicate_id_in_different_parts(self):
        with self.assertRaisesRegex(ValueError, "Повтор ID"):
            check_splits(
                {
                    "train": [row("x", "a", "Первая строка")],
                    "validation": [row("x", "b", "Иная строка")],
                }
            )

    def test_checks_original_bytes_before_using_parts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            raw = encode([row("x", "a", "Первая строка")])
            (path / "train.jsonl").write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                load_parts(path, {"train": digest(raw)})

    def test_control_label_ids_must_match_input(self):
        inputs = encode(
            [
                {
                    "id": "x",
                    "input_text": "Текст",
                    "system_policy": "Задача",
                    "input_source": "Документ",
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "идентификаторы|Идентификаторы"):
            load_control(inputs, encode([{"id": "y", "label": "injection"}]))
