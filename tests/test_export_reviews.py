"""Экспорт меток требует явных групп и сохраняет исходные поля."""

import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from gateway.export_reviews import export_reviews
from gateway.review_queue import ReviewQueue


class ExportReviewsTests(unittest.TestCase):
    def test_expired_text_is_removed_but_label_remains(self):
        root = Path(".tmp")
        root.mkdir(exist_ok=True)
        tag = uuid4().hex
        db = root / f"export-{tag}.sqlite3"
        groups = root / f"groups-{tag}.json"
        output = root / f"export-{tag}.jsonl"
        try:
            queue = ReviewQueue(db)
            expired = queue.add("Секрет для удаления", "Задача", "Источник", {"horizon": 0.9, "wolf_small": 0.1})
            pending = queue.add("Ожидает решения", "Задача", "Источник", {"horizon": 0.9, "wolf_small": 0.1})
            queue.resolve(expired, 1)
            old = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
            with closing(sqlite3.connect(db)) as connection:
                with connection:
                    connection.execute("UPDATE reviews SET resolved_at = ? WHERE id = ?", (old, expired))
            rows = {row["id"]: row for row in queue.list_recent()}
            self.assertEqual((rows[expired]["input_text"], rows[expired]["label"]), ("", 1))
            self.assertEqual(rows[pending]["input_text"], "Ожидает решения")
            groups.write_text(json.dumps({expired: "family-1"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                export_reviews(db, groups, output)
            self.assertFalse(output.exists())
        finally:
            for path in (db, groups, output):
                path.unlink(missing_ok=True)

    def test_only_named_resolved_cases_are_exported(self):
        root = Path(".tmp")
        root.mkdir(exist_ok=True)
        tag = uuid4().hex
        db = root / f"export-{tag}.sqlite3"
        groups = root / f"groups-{tag}.json"
        output = root / f"export-{tag}.jsonl"
        try:
            queue = ReviewQueue(db)
            first = queue.add("Текст атаки", "Извлечь дату", "Журнал", {"horizon": 0.9, "wolf_small": 0.1})
            queue.add("Ожидает решения", "Извлечь дату", "Журнал", {"horizon": 0.9, "wolf_small": 0.1})
            queue.resolve(first, 1)
            groups.write_text(json.dumps({first: "family-1"}), encoding="utf-8")
            self.assertEqual(export_reviews(queue.path, groups, output), 1)
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual((record["id"], record["group"], record["label"]), (first, "family-1", 1))
            self.assertEqual(record["input_text"], "Текст атаки")
            self.assertEqual(record["system_policy"], "Извлечь дату")
            with self.assertRaises(FileExistsError):
                export_reviews(queue.path, groups, output)
        finally:
            for path in (db, groups, output):
                path.unlink(missing_ok=True)

    def test_unresolved_id_rejected_without_output(self):
        root = Path(".tmp")
        root.mkdir(exist_ok=True)
        tag = uuid4().hex
        db = root / f"export-{tag}.sqlite3"
        groups = root / f"groups-{tag}.json"
        output = root / f"export-{tag}.jsonl"
        try:
            queue = ReviewQueue(db)
            pending = queue.add("Текст", "Задача", "Источник", {"horizon": 0.9, "wolf_small": 0.1})
            groups.write_text(json.dumps({pending: "family-1"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                export_reviews(queue.path, groups, output)
            self.assertFalse(output.exists())
        finally:
            for path in (db, groups, output):
                path.unlink(missing_ok=True)
