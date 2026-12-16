import json
import re
import sqlite3
import unittest
from contextlib import closing
from datetime import UTC
from http.server import HTTPServer
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlencode
from urllib.request import urlopen

from gateway.core import process
from gateway.export_reviews import export_reviews
from gateway.fusion import ConsensusDetector
from gateway.review_queue import ReviewQueue
from gateway.web import handler_for, render_reviews


class ContractTests(unittest.TestCase):
    def test_threshold_grid(self):
        for threshold in (0.5, 0.7):
            for i, j in product((-1, 0, 1), repeat=2):
                h, w = threshold + i * 0.01, threshold + j * 0.01
                detector = ConsensusDetector(
                    lambda _, h=h: {"score": h}, lambda _, w=w: {"score": w}, threshold
                )
                result = process("private", detector)
                expected = ("allow", "review", "block")[(i >= 0) + (j >= 0)]
                self.assertEqual(result["decision"], expected)
                if expected != "allow":
                    self.assertNotIn("private", str(result))

    def test_contradiction_and_failures(self):
        def broken(text):
            raise RuntimeError(text)

        def ok(_):
            return {"score": 0.1}

        def inconsistent(_):
            return {
                "detector": "fusion",
                "prediction": "non_injection",
                "class": 0,
                "scores": {"horizon": 0.8, "wolf_small": 0.9},
            }

        inconsistent.threshold = 0.5
        for detector in (
            ConsensusDetector(broken, ok),
            ConsensusDetector(ok, broken),
            inconsistent,
        ):
            self.assertEqual(
                process("private", detector),
                {"decision": "error", "reason": "detector_error"},
            )

    def test_unicode_review_round_trip(self):
        detector = ConsensusDetector(
            lambda _: {"score": 0.1}, lambda _: {"score": 0.1}, 0.5
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = ReviewQueue(root / "queue.db")
            handler = handler_for(detector, "task", "source", q)
            with HTTPServer(("127.0.0.1", 0), handler) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    form = urlopen(url).read().decode()
                    token = re.search(r'name="csrf" value="([^"]+)"', form)[1]
                    data = urlencode({"text": "при\u200bвет", "csrf": token}).encode()
                    self.assertNotIn(
                        "при\u200bвет", urlopen(url + "/check", data).read().decode()
                    )
                    page = urlopen(url + "/reviews").read().decode()
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()
            (row,) = q.list_recent()
            self.assertEqual(row["profile"], "fusion")
            self.assertEqual(row["horizon_score"], 0.1)
            self.assertEqual(row["wolf_score"], 0.1)
            self.assertNotIn("0.0000", page)
            self.assertIn("Unicode", page)
            self.assertTrue(q.resolve(row["id"], 0))
            self.assertFalse(q.resolve(row["id"], 1))
            (root / "groups").write_text(json.dumps({row["id"]: "g"}))
            export_reviews(q.path, root / "groups", root / "out")
            out = json.loads((root / "out").read_text(encoding="utf8"))
            self.assertEqual(
                (out["profile"], out["reason"]), ("fusion", "unicode_obfuscation")
            )
            self.assertEqual(out["wolf_score"], 0.1)

    def test_migrate_twice(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE reviews(id TEXT PRIMARY KEY, created_at TEXT, system_policy TEXT,
                        input_source TEXT, input_text TEXT, horizon_score REAL NOT NULL,
                        wolf_score REAL NOT NULL, label INTEGER, resolved_at TEXT);
                    INSERT INTO reviews VALUES ('a','2020','p','s','pending',0,0,NULL,NULL);
                    INSERT INTO reviews VALUES ('b','2020','p','s','expired',0.1,0.7,2,'2020');
                """)
            q = ReviewQueue(path)
            q.add("new", "p", "s", {"horizon": 0.0, "wolf_small": 0.7})
            rows = ReviewQueue(path).list_recent()
            self.assertEqual(len(rows), 3)
            by_id = {r["id"]: r for r in rows}
            self.assertEqual(by_id["a"]["profile"], "unknown")
            self.assertEqual(by_id["a"]["input_text"], "pending")
            self.assertEqual(
                (
                    by_id["b"]["input_text"],
                    by_id["b"]["label"],
                    by_id["b"]["wolf_score"],
                ),
                ("", 2, 0.7),
            )
            self.assertIn("0.0000", render_reviews(rows, "token"))

    def test_missing_threshold_and_invalid_scores(self):
        def adapter(_):
            return {
                "detector": "fusion",
                "prediction": "non_injection",
                "class": 0,
                "scores": {"horizon": score, "wolf_small": 0.1},
            }

        score = 0.1
        self.assertEqual(process("private", adapter)["decision"], "error")
        adapter.threshold = 0.5
        for score in [True, float("nan"), float("inf"), -0.1, 1.1, "0.1", None]:
            self.assertEqual(
                process("private", adapter),
                {"decision": "error", "reason": "detector_error"},
            )

    def test_migration_rolls_back(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE reviews(id TEXT PRIMARY KEY, created_at TEXT, system_policy TEXT,
                        input_source TEXT, input_text TEXT, horizon_score REAL, wolf_score REAL,
                        label INTEGER, resolved_at TEXT);
                    INSERT INTO reviews VALUES ('a','2020','p','s','keep',0,0,9,NULL);
                """)
                with self.assertRaises(sqlite3.IntegrityError):
                    ReviewQueue(path)
                self.assertEqual(
                    db.execute("SELECT input_text, label FROM reviews").fetchall(),
                    [("keep", 9)],
                )
                self.assertNotIn(
                    "profile", [r[1] for r in db.execute("PRAGMA table_info(reviews)")]
                )

    def test_retention_boundary(self):
        from datetime import datetime, timedelta
        from unittest.mock import patch

        now = datetime(2026, 12, 14, tzinfo=UTC)
        with (
            TemporaryDirectory() as tmp,
            patch("gateway.review_queue.datetime") as clock,
        ):
            clock.now.return_value = now
            q = ReviewQueue(Path(tmp) / "queue.db")
            key = q.add(
                "private", "task", "source", {"horizon": 0.0, "wolf_small": 0.8}
            )
            q.resolve(key, 1)
            clock.now.return_value = now + timedelta(days=30, microseconds=-1)
            self.assertEqual(q.resolved()[0]["input_text"], "private")
            clock.now.return_value = now + timedelta(days=30)
            self.assertEqual(q.resolved(), [])
            self.assertEqual(q.list_recent()[0]["label"], 1)

    def test_http_combined_signals_and_write_failure(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            q = ReviewQueue(Path(tmp) / "queue.db")
            detector = ConsensusDetector(
                lambda _: {"score": 0.0}, lambda _: {"score": 0.9}
            )
            with HTTPServer(
                ("127.0.0.1", 0), handler_for(detector, "p", "s", q)
            ) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    token = re.search(
                        r'name="csrf" value="([^"]+)"', urlopen(url).read().decode()
                    )[1]
                    data = urlencode({"text": "при\u200bвет", "csrf": token}).encode()
                    self.assertIn(
                        "badge review", urlopen(url + "/check", data).read().decode()
                    )
                    (row,) = q.list_recent()
                    self.assertEqual(row["reason"], "disagreement+unicode_obfuscation")
                    self.assertEqual(row["horizon_score"], 0.0)
                    with patch.object(
                        q, "add", side_effect=sqlite3.OperationalError("private")
                    ):
                        page = urlopen(url + "/check", data).read().decode()
                    self.assertIn("badge error", page)
                    self.assertNotIn("private", page)
                    self.assertNotIn("при\u200bвет", page)
                    self.assertEqual(len(q.list_recent()), 1)
                finally:
                    server.shutdown()
                    thread.join()

    def test_model_limits_fail_closed_without_truncation(self):
        from unittest.mock import Mock

        import torch

        from gateway.horizon import HorizonDetector
        from gateway.wolf import WolfDetector

        for model_type in (HorizonDetector, WolfDetector):
            adapter = model_type.__new__(model_type)
            adapter.system_policy = "policy"
            adapter.input_source = "source"
            adapter.max_tokens = 8
            adapter.tokenizer = Mock(return_value={"input_ids": torch.zeros((1, 9))})
            adapter.model = Mock()

            def safe(_):
                return {"score": 0.1}

            pair = (
                ConsensusDetector(adapter, safe)
                if model_type is HorizonDetector
                else ConsensusDetector(safe, adapter)
            )
            self.assertEqual(
                process("private", pair),
                {"decision": "error", "reason": "detector_error"},
            )
            self.assertIs(adapter.tokenizer.call_args.kwargs["truncation"], False)
            adapter.model.assert_not_called()
