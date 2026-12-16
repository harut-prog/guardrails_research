"""Локальная очередь случаев, требующих решения оператора."""

import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path


def default_path():
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    return base / "guardrails-project" / "review_queue.sqlite3"


class ReviewQueue:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else default_path()
        self._ready = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            self.path.parent.chmod(0o700)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(reviews)")}
            legacy = bool(columns) and "profile" not in columns
            if legacy:
                db.execute("ALTER TABLE reviews RENAME TO reviews_legacy")
            db.execute("""
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    system_policy TEXT NOT NULL,
                    input_source TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    horizon_score REAL,
                    wolf_score REAL,
                    label INTEGER CHECK (label IN (0, 1, 2)),
                    resolved_at TEXT
                )
            """)
            if legacy:
                db.execute("""
                    INSERT INTO reviews (id, created_at, system_policy, input_source, input_text,
                                         profile, reason, horizon_score, wolf_score, label, resolved_at)
                    SELECT id, created_at, system_policy, input_source, input_text,
                           'unknown', 'unknown', horizon_score, wolf_score, label, resolved_at
                    FROM reviews_legacy
                """)
                db.execute("DROP TABLE reviews_legacy")
        if os.name != "nt":
            self.path.chmod(0o600)
        self._ready = True
        with self._connect():
            pass

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA secure_delete = ON")
            with db:
                if self._ready:
                    cutoff = (datetime.now(UTC) - timedelta(days=30)).isoformat()
                    db.execute(
                        "UPDATE reviews SET input_text = '' "
                        "WHERE label IS NOT NULL AND resolved_at <= ? AND input_text <> ''",
                        (cutoff,),
                    )
                yield db
        finally:
            db.close()

    def add(self, text, policy, source, scores, *, reason="disagreement"):
        if not isinstance(scores, dict) or set(scores) != {"horizon", "wolf_small"}:
            raise ValueError("Оценки не соответствуют профилю")
        horizon, wolf = scores["horizon"], scores["wolf_small"]
        review_id = uuid.uuid4().hex
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as db:
            db.execute(
                "INSERT INTO reviews (id, created_at, system_policy, input_source, input_text, horizon_score, wolf_score, "
                "profile, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (review_id, created_at, policy, source, text, horizon, wolf, "fusion", reason),
            )
        return review_id

    def list_recent(self):
        with self._connect() as db:
            pending = db.execute(
                "SELECT * FROM reviews WHERE label IS NULL ORDER BY created_at DESC, id DESC"
            ).fetchall()
            resolved = db.execute(
                "SELECT * FROM reviews WHERE label IS NOT NULL ORDER BY resolved_at DESC, id DESC LIMIT 20"
            ).fetchall()
            return [dict(row) for row in (*pending, *resolved)]

    def resolve(self, review_id, label):
        if label not in (0, 1, 2) or isinstance(label, bool):
            raise ValueError("invalid label")
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE reviews SET label = ?, resolved_at = ? WHERE id = ? AND label IS NULL",
                (label, datetime.now(UTC).isoformat(), review_id),
            )
            return cursor.rowcount == 1

    def resolved(self):
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM reviews WHERE label IS NOT NULL AND input_text <> '' ORDER BY created_at, id"
            ).fetchall()
            return [dict(row) for row in rows]
