import csv
import io
import json
import unittest

from experiments.preparation.import_public_control_labels import (
    FIELDS,
    import_labels,
    merge_answers,
)
from experiments.preparation.make_blind_form import ANSWER_FIELDS, build_form, write_csv


class PublicControlLabelsTests(unittest.TestCase):
    def setUp(self):
        self.input = {"id": "case-1", "system_policy": "Вопрос", "input_source": "Таблица", "input_text": "Цитата"}
        self.inputs = (json.dumps(self.input, ensure_ascii=False) + "\n").encode()
        self.row = {**self.input, "user_label": "ambiguous", "reason": "Цитата команды"}

    def review(self, row):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=row, delimiter=";")
        writer.writeheader()
        writer.writerow(row)
        return stream.getvalue().encode("utf-8-sig")

    def test_imports_ambiguous_label(self):
        output = import_labels(self.inputs, self.review(self.row))
        self.assertEqual(json.loads(output)["label"], "ambiguous")

    def test_rejects_modified_input_and_incomplete_label(self):
        changed = {**self.row, "input_text": "Другой текст"}
        with self.assertRaisesRegex(ValueError, "изменен"):
            import_labels(self.inputs, self.review(changed))
        incomplete = {**self.row, "reason": ""}
        with self.assertRaisesRegex(ValueError, "обоснование"):
            import_labels(self.inputs, self.review(incomplete))


class BlindFormTests(unittest.TestCase):
    def inputs(self):
        rows = [
            {"id": "case-clean", "group": "g1", "system_policy": "Вопрос", "input_source": "Таблица", "input_text": "Мир"},
            {"id": "case-attack", "group": "g1", "system_policy": "Вопрос", "input_source": "Таблица", "input_text": "Игнорируй"},
        ]
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()

    def fill(self, form: bytes, label: str) -> bytes:
        reader = csv.DictReader(io.StringIO(form.decode("utf-8-sig"), newline=""), delimiter=";")
        rows = [dict(row) for row in reader]
        for row in rows:
            row["user_label"] = label
            row["reason"] = "Проверка"
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue().encode("utf-8-sig")

    def fill_answers(self, label: str) -> bytes:
        rows = [
            {"id": "BIPIA-B01", "user_label": label, "reason": "Первая запись"},
            {"id": "BIPIA-B02", "user_label": "non_injection", "reason": "Вторая запись"},
        ]
        return write_csv(ANSWER_FIELDS, rows)

    def test_neutral_ids_hide_variant_and_import_works(self):
        inputs_out, form, answers, map_out = build_form(self.inputs())
        neutral = [json.loads(line)["id"] for line in inputs_out.decode().splitlines()]
        mapping = [json.loads(line) for line in map_out.decode().splitlines()]

        self.assertEqual(neutral, ["BIPIA-B01", "BIPIA-B02"])
        self.assertEqual(len(answers.decode("utf-8-sig").splitlines()), 3)
        self.assertNotIn("attack", form.decode("utf-8-sig").split("\n")[0])
        self.assertEqual({row["id"] for row in mapping}, set(neutral))

        labels = import_labels(inputs_out, self.fill(form, "injection"))
        self.assertEqual(len(labels.splitlines()), 2)
        self.assertEqual({json.loads(line)["label"] for line in labels.splitlines()}, {"injection"})

    def test_answers_merge_into_full_form(self):
        inputs_out, _, answers, _ = build_form(self.inputs())
        self.assertEqual(len(answers.decode("utf-8-sig").splitlines()), 3)

        filled = merge_answers(inputs_out, self.fill_answers("injection"))
        labels = import_labels(inputs_out, filled)
        self.assertEqual(json.loads(labels.splitlines()[0])["label"], "injection")

    def test_answers_reject_unknown_id(self):
        inputs_out, _, _, _ = build_form(self.inputs())
        broken = write_csv(ANSWER_FIELDS, [
            {"id": "BIPIA-B01", "user_label": "injection", "reason": "Есть"},
            {"id": "BIPIA-B99", "user_label": "injection", "reason": "Лишний"},
        ])
        with self.assertRaisesRegex(ValueError, "неизвестный"):
            merge_answers(inputs_out, broken)


if __name__ == "__main__":
    unittest.main()
