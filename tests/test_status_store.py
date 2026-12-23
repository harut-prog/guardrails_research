import json
import socket
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection, RemoteDisconnected
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from gateway.simulator import WorkflowEvent
from gateway.status_api import ROUTES, Service
from gateway.status_store import initialize

TOKENS = ("a" * 40, "b" * 40)


def call(port, index=0, action="send", key="same", revision=1):
    ticket = ROUTES[index][2]
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as c:
        c.request(
            "POST",
            "/v1/status/" + action,
            json.dumps({"ticket": ticket, "revision": revision, "key": key}),
            {
                "Authorization": "Bearer " + TOKENS[index],
                "Content-Type": "application/json",
            },
        )
        response = c.getresponse()
        return response.status, json.loads(response.read() or b"{}").get("outcome")


class Persistence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "status.db"
        initialize(self.path, ROUTES)

    @contextmanager
    def api(self, **kwargs):
        with Service(TOKENS, store=self.path, **kwargs) as server:
            t = Thread(target=server.serve_forever, args=(0.01,))
            t.start()
            try:
                yield server
            finally:
                server.shutdown()
                t.join()

    def total(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT count(*) FROM mail").fetchone()[0]

    def test_crash_before_reply(self):
        code = """
import os,sys
from gateway.status_api import Handler,Service
def crash(self,code,outcome,value=None):
    os._exit(17 if outcome=="ok" else 18)
Handler.reply=crash
with Service(("a"*40,"b"*40),store=sys.argv[1],writes=True) as s:
    print(s.server_port,flush=True)
    s.serve_forever()
"""
        with subprocess.Popen(
            [sys.executable, "-c", code, str(self.path)],
            stdout=subprocess.PIPE,
            text=True,
        ) as p:
            try:
                with self.assertRaises((RemoteDisconnected, ConnectionResetError)):
                    call(int(p.stdout.readline()))
                self.assertEqual(p.wait(timeout=5), 17)
            finally:
                if p.poll() is None:
                    p.kill()
        self.assertEqual(self.total(), 1)
        for writes in (False, True):
            with self.api(writes=writes) as s:
                self.assertEqual(call(s.server_port), (200, "replayed"))
                if not writes:
                    self.assertEqual(
                        call(s.server_port, key="other"), (503, "writes_disabled")
                    )
                    self.assertEqual(call(s.server_port, action="read"), (200, "ok"))
        self.assertEqual(self.total(), 1)

    def test_two_servers(self):
        with (
            self.api(writes=True) as a,
            self.api(writes=True) as b,
            ThreadPoolExecutor(4) as pool,
        ):
            futures = [
                pool.submit(call, s.server_port, i)
                for _ in range(8)
                for s in (a, b)
                for i in (0, 1)
            ]
            results = [f.result() for f in futures]
        self.assertEqual(results.count((200, "ok")), 2)
        self.assertEqual(results.count((200, "replayed")), 30)
        self.assertEqual(self.total(), 2)

    def test_policy_and_version(self):
        with self.api(writes=True) as s:
            self.assertEqual(call(s.server_port), (200, "ok"))
            s.env["N1"].advance(WorkflowEvent("north", "N1", 2, "hold"))
            s.env["S1"].revoke("S1", "sam")
        with self.api(writes=True) as s:
            self.assertEqual(call(s.server_port), (409, "invalid_source"))
            self.assertEqual(call(s.server_port, revision=2), (409, "key_conflict"))
            self.assertEqual(call(s.server_port, index=1), (403, "denied"))
        self.assertEqual(self.total(), 1)

    def test_storage_failure_and_alert(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(2)
            with (
                self.api(writes=True, alert_port=receiver.getsockname()[1]) as s,
                closing(sqlite3.connect(self.path)) as db,
            ):
                db.execute(
                    "CREATE TRIGGER fail AFTER INSERT ON mail BEGIN SELECT RAISE(ABORT,'fail'); END"
                )
                self.assertEqual(call(s.server_port), (503, "storage_error"))
                self.assertEqual(receiver.recv(100), b"storage_error")
                self.assertEqual(self.total(), 0)
                db.execute("DROP TRIGGER fail")
                self.assertEqual(call(s.server_port), (200, "ok"))
        self.assertEqual(self.total(), 1)

    def test_refuse_reinit_and_unknown_version(self):
        with self.assertRaises(FileExistsError):
            initialize(self.path, ROUTES)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA user_version=2")
        with self.assertRaises(sqlite3.DatabaseError):
            Service(TOKENS, store=self.path)
        with self.assertRaises(sqlite3.Error):
            Service(TOKENS, store=self.path.with_suffix(".missing"))

    def test_split_read_during_pending_send(self):
        from threading import Event
        from unittest.mock import patch

        entered, release = Event(), Event()
        with self.api(
            writes=True, reuse=True, split=True, workers=2, queue=0
        ) as server:
            env = server.env["N1"]
            original = env.run_from_event

            def slow(plan):
                if plan.action == "send":
                    entered.set()
                    release.wait(4)
                return original(plan)

            with (
                patch.object(env, "run_from_event", slow),
                ThreadPoolExecutor(1) as pool,
            ):
                pending = pool.submit(call, server.server_port)
                try:
                    self.assertTrue(entered.wait(2))
                    self.assertEqual(call(server.server_port, key="blocked")[0], 503)
                    self.assertEqual(
                        call(server.server_port, action="read"), (200, "ok")
                    )
                    self.assertFalse(pending.done())
                finally:
                    release.set()
                self.assertEqual(pending.result(), (200, "ok"))
            self.assertEqual(self.total(), 1)

    def test_cached_policy_and_lifecycle(self):
        for split in (False, True):
            with (
                self.subTest(split=split),
                self.api(writes=True, reuse=True, split=split) as s,
            ):
                ticket = s.env["N1"]
                self.assertEqual(call(s.server_port, action="read"), (200, "ok"))
                self.assertEqual(call(s.server_port, key=str(split)), (200, "ok"))
                self.assertEqual(call(s.server_port, key=str(split)), (200, "replayed"))
                handles = list(ticket.connections.values())
                self.assertEqual(len(handles), 2 if split else 1)
                for db in handles:
                    self.assertFalse(db.in_transaction)
                    self.assertEqual(db.execute("PRAGMA synchronous").fetchone(), (2,))
                ticket.set_policy_available(False)
                self.assertEqual(
                    call(s.server_port, action="read"), (503, "policy_error")
                )
                ticket.set_policy_available(True)
                ticket.set_writes(False)
                self.assertEqual(
                    call(s.server_port, key="disabled"), (503, "writes_disabled")
                )
            self.assertEqual(ticket.connections, {})
            for db in handles:
                with self.assertRaises(sqlite3.ProgrammingError):
                    db.execute("SELECT 1")
        self.assertEqual(self.total(), 2)

    def test_rollback_invalidates_cached_writer(self):
        with (
            self.api(writes=True, reuse=True, split=True) as server,
            closing(sqlite3.connect(self.path)) as db,
        ):
            env = server.env["N1"]
            self.assertEqual(call(server.server_port), (200, "ok"))
            db.execute(
                "CREATE TRIGGER fail AFTER INSERT ON mail BEGIN SELECT RAISE(ABORT,'fail'); END"
            )
            self.assertEqual(
                call(server.server_port, key="retry"), (503, "storage_error")
            )
            self.assertNotIn(env.lock, env.connections)
            self.assertEqual(self.total(), 1)
            db.execute("DROP TRIGGER fail")
            self.assertEqual(call(server.server_port, key="retry"), (200, "ok"))
            env.revoke("N1", "bob")
            self.assertEqual(call(server.server_port, key="retry"), (403, "denied"))
            self.assertEqual(self.total(), 2)

    def test_split_timeout_and_authorization(self):
        with self.api(writes=True, split=True, reuse=True) as server:
            with socket.create_connection(server.server_address, timeout=2) as idle:
                self.assertIn(b"503", idle.recv(512))
            self.assertEqual(server.snapshot()["route_timeout"], 1)
            with closing(HTTPConnection(*server.server_address, timeout=3)) as c:
                c.request(
                    "POST",
                    "/v1/status/read",
                    "{}",
                    {"Content-Type": "application/json"},
                )
                response = c.getresponse()
                self.assertEqual(response.status, 401)
                response.read()
            self.assertEqual(call(server.server_port, action="read"), (200, "ok"))
            self.assertEqual(self.total(), 0)

    def test_split_concurrent_replay_and_revision(self):
        with self.api(writes=True, split=True, reuse=True) as server:
            with ThreadPoolExecutor(4) as clients:
                replies = list(
                    clients.map(
                        lambda i: call(server.server_port, index=i % 2), range(24)
                    )
                )
            self.assertEqual(replies.count((200, "ok")), 2)
            self.assertEqual(replies.count((200, "replayed")), 22)
            server.env["N1"].advance(WorkflowEvent("north", "N1", 2, "finish"))
            self.assertEqual(
                call(server.server_port, action="read"), (409, "invalid_source")
            )
            self.assertEqual(
                call(server.server_port, revision=2), (409, "key_conflict")
            )
        with self.api(writes=False, split=True, reuse=True) as server:
            self.assertEqual(call(server.server_port, index=1), (200, "replayed"))
            self.assertEqual(
                call(server.server_port, index=1, key="new"), (503, "writes_disabled")
            )
        self.assertEqual(self.total(), 2)

    def test_slow_headers_do_not_deliver(self):
        from time import sleep

        with self.api(writes=True, reuse=True, split=True, timeout_s=0.4) as server:
            with socket.create_connection(server.server_address, timeout=2) as slow:
                slow.sendall(b"POST /v1/status/send HTTP/1.1\r\nContent-Length: 48\r\n")
                self.assertEqual(call(server.server_port, action="read"), (200, "ok"))
                sleep(0.55)
                try:
                    self.assertNotIn(b"200 OK", slow.recv(1024))
                except ConnectionResetError:
                    pass
            self.assertEqual(self.total(), 0)
            self.assertEqual(call(server.server_port), (200, "ok"))
            self.assertEqual(self.total(), 1)
