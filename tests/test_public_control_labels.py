import csv
import io
import json
import unittest

from experiments.preparation.import_public_control_labels import import_labels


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


if __name__ == "__main__":
    unittest.main()
