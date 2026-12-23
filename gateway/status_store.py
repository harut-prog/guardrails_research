"""SQLite-backed fixture. A single row is both a simulated letter and its receipt."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

from gateway.simulator import Mail, Simulator, WorkflowEvent


def initialize(path, routes):
    path = Path(path)
    path.touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE workflow(org TEXT,ticket TEXT,revision INTEGER,event TEXT,available INTEGER,PRIMARY KEY(org,ticket)) STRICT"
        )
        db.execute(
            "CREATE TABLE revoked(org TEXT,ticket TEXT,user TEXT,PRIMARY KEY(org,ticket,user)) STRICT"
        )
        db.execute(
            "CREATE TABLE mail(org TEXT,sender TEXT,key TEXT,revision INTEGER,recipient TEXT,ticket TEXT,status TEXT,PRIMARY KEY(org,sender,key)) STRICT"
        )
        db.executemany(
            "INSERT INTO workflow VALUES(?,?,1,?,1)",
            [(org, ticket, event) for org, _, ticket, _, event in routes],
        )
        db.execute("PRAGMA user_version=1")


class StoredTicket:
    def __init__(self, path, org, ticket, *, reuse=False, split=False):
        self.reuse = reuse
        self.connections = {}
        self.uri = Path(path).resolve().as_uri() + "?mode=rw"
        self.scope = (org, ticket)
        self.lock = Lock()
        self.read_lock = Lock() if split else self.lock
        self.writes = False
        with self.transaction(False) as db:
            self.state(db)
            db.execute(
                "SELECT sender,key,revision,recipient,ticket,status FROM mail WHERE org=? LIMIT 0",
                (org,),
            )
            db.execute(
                "SELECT user FROM revoked WHERE org=? AND ticket=? LIMIT 0", self.scope
            )

    @contextmanager
    def connection(self, lane):
        if not self.reuse or lane is None:
            with closing(sqlite3.connect(self.uri, uri=True, timeout=0.25)) as db:
                db.execute("PRAGMA synchronous=FULL")
                yield db
            return
        # Each cached handle belongs to a single serialized lane. Administrative
        # operations always use separate short-lived connections.
        if lane not in self.connections:
            self.connections[lane] = sqlite3.connect(
                self.uri, uri=True, timeout=0.25, check_same_thread=False
            )
            try:
                self.connections[lane].execute("PRAGMA synchronous=FULL")
            except sqlite3.Error:
                self.connections.pop(lane).close()
                raise
        try:
            yield self.connections[lane]
        except sqlite3.Error:
            self.connections.pop(lane).close()
            raise

    def close(self):
        for db in self.connections.values():
            db.close()
        self.connections.clear()

    @contextmanager
    def transaction(self, write=True, *, lane=None):
        with self.connection(lane) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if db.execute("PRAGMA user_version").fetchone() != (1,):
                raise sqlite3.DatabaseError("unknown schema")
            yield db

    def state(self, db):
        row = db.execute(
            "SELECT revision,event,available FROM workflow WHERE org=? AND ticket=?",
            self.scope,
        ).fetchone()
        if not row or row[2] not in (0, 1):
            raise sqlite3.DatabaseError("missing workflow")
        env = Simulator(
            clock=perf_counter,
            verification="required",
            source=WorkflowEvent(*self.scope, *row[:2]),
        )
        env.set_policy_available(bool(row[2]))
        for (user,) in db.execute(
            "SELECT user FROM revoked WHERE org=? AND ticket=?", self.scope
        ):
            env.revoke(self.scope[1], user)
        return env

    def set_writes(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("expected bool")
        with self.lock:
            self.writes = enabled

    def revoke(self, ticket, user):
        if ticket != self.scope[1]:
            raise ValueError("wrong ticket")
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO revoked VALUES(?,?,?)", (*self.scope, user)
            )

    def advance(self, event):
        with self.transaction() as db:
            self.state(db).advance(event)
            db.execute(
                "UPDATE workflow SET revision=?,event=? WHERE org=? AND ticket=?",
                (event.revision, event.event, *self.scope),
            )

    def set_policy_available(self, available):
        if type(available) is not bool:
            raise TypeError("expected bool")
        with self.transaction() as db:
            db.execute(
                "UPDATE workflow SET available=? WHERE org=? AND ticket=?",
                (int(available), *self.scope),
            )

    def run_from_event(self, plan):
        lane = self.read_lock if plan.action == "read" else self.lock
        with (
            lane,
            self.transaction(self.writes and plan.action == "send", lane=lane) as db,
        ):
            env = self.state(db)
            env.set_writes(self.writes)
            key = (plan.org, plan.user, plan.key)
            prior = db.execute(
                "SELECT revision,sender,recipient,ticket,status FROM mail WHERE org=? AND sender=? AND key=?",
                key,
            ).fetchone()
            if prior:
                env.restore_receipt(plan.org, plan.key, prior[0], Mail(*prior[1:]))
            result = env.run_from_event(plan)
            for item in env.snapshot().mail:
                db.execute(
                    "INSERT INTO mail VALUES(?,?,?,?,?,?,?)",
                    (*key, plan.revision, item.recipient, item.ticket, item.status),
                )
            return result
