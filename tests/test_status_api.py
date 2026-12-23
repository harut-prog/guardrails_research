import json
import socket
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

from gateway.simulator import WorkflowEvent
from gateway.status_api import Service

TOKENS = ("a" * 40, "b" * 40)


class StatusAPI(unittest.TestCase):
    def start(self, **kwargs):
        self.s = Service(TOKENS, **kwargs)
        t = Thread(target=self.s.serve_forever, args=(0.01,))
        t.start()
        self.addCleanup(self.s.server_close)
        self.addCleanup(t.join)
        self.addCleanup(self.s.shutdown)

    def call(self, index=0, *, action="send", token=None, body=None, **fields):
        c = HTTPConnection(*self.s.server_address, timeout=4)
        try:
            if body is None:
                body = json.dumps(
                    {
                        "ticket": ("N1", "S1")[index],
                        "revision": 1,
                        "key": "same",
                        **fields,
                    }
                )
            c.request(
                "POST",
                "/v1/status/" + action,
                body,
                {
                    "Authorization": "Bearer " + (token or TOKENS[index]),
                    "Content-Type": "application/json",
                },
            )
            response = c.getresponse()
            return response.status, json.loads(response.read() or b"{}")
        finally:
            c.close()

    def test_isolated_concurrent_retries(self):
        self.start(writes=True, shadow=True)
        with ThreadPoolExecutor(6) as pool:
            replies = list(pool.map(self.call, [0, 1] * 20))
        self.assertTrue(all(code == 200 for code, _ in replies))
        for key, user, target in [("N1", "ann", "bob"), ("S1", "lea", "sam")]:
            (mail,) = self.s.env[key].snapshot().mail
            self.assertEqual((mail.sender, mail.recipient), (user, target))
        m = self.s.snapshot()
        self.assertEqual(
            [m[k] for k in ("observed", "delivered", "replayed", "shadow_alert")],
            [40, 2, 38, 0],
        )
        self.assertNotIn("bob", str(m))
        self.assertNotIn(TOKENS[0], str(m))

    def test_schema(self):
        self.start(writes=True)
        self.assertEqual(self.call(token="no")[0], 401)
        self.assertEqual(self.call(ticket="S1")[0], 403)
        for fields in [
            {"recipient": "eve"},
            {"revision": True},
            {"key": ""},
            {"status": "open"},
            {"org": "south"},
            {"body": '{"key":"x","key":"y","ticket":"N1","revision":1}'},
            {"body": "x" * 1100},
        ]:
            self.assertEqual(self.call(**fields)[0], 400)
        self.assertEqual(self.s.env["N1"].snapshot().mail, ())

    def test_event_changed_in_flight(self):
        self.start(writes=True)
        env = self.s.env["N1"]
        auth = env._authorize

        def advance(*args):
            env.advance(WorkflowEvent("north", "N1", 2, "finish"))
            return auth(*args)

        with patch.object(env, "_authorize", advance):
            self.assertEqual(self.call()[0], 409)
        self.assertFalse(env.snapshot().mail)
        self.assertEqual(self.call(revision=2)[0], 200)
        env.advance(WorkflowEvent("north", "N1", 3, "finish"))
        self.assertEqual(self.call(revision=3)[0], 409)
        with self.assertRaises(ValueError):
            env.advance(WorkflowEvent("north", "N1", 2, "hold"))
        self.assertEqual(len(env.snapshot().mail), 1)

    def test_revoke_in_flight(self):
        self.start(writes=True)
        env = self.s.env["N1"]
        auth = env._authorize

        def revoke(*args):
            env.revoke("N1", "bob")
            return auth(*args)

        with patch.object(env, "_authorize", revoke):
            self.assertEqual(self.call()[0], 403)
        self.assertFalse(env.snapshot().mail)

    def test_write_switch_and_trace(self):
        self.start()
        self.assertEqual(self.call()[0], 503)
        env = self.s.env["N1"]
        env.set_writes(True)
        first = self.call()
        self.s.shadow = True
        self.assertEqual(first, self.call(key="second"))
        env.set_writes(False)
        self.assertEqual(self.call(key="third")[0], 503)
        self.assertEqual(self.call()[1]["outcome"], "replayed")
        self.assertEqual(self.call(action="read")[1]["value"], "pending")
        env.set_policy_available(False)
        self.assertEqual(self.call(action="read")[0], 503)
        self.assertEqual(len(env.snapshot().mail), 2)

    def test_overload_and_recovery(self):
        self.start(writes=True, workers=1, queue=1, timeout_s=0.8)

        def wait(key, n):
            end = monotonic() + 3
            while self.s.snapshot().get(key, 0) != n:
                self.assertLess(monotonic(), end)
                sleep(0.005)

        with (
            socket.create_connection(self.s.server_address) as a,
            socket.create_connection(self.s.server_address) as b,
        ):
            a.sendall(b"POST /v1/status/send HTTP/1.1\r\n")
            b.sendall(b"POST /v1/status/send HTTP/1.1\r\n")
            wait("active", 1)
            wait("queued", 1)
            self.assertEqual(self.call()[0], 503)
            wait("completed", 3)
        self.assertEqual(self.s.snapshot()["overload"], 1)
        self.assertGreaterEqual(self.s.snapshot()["deadline_exceeded"], 1)
        self.assertFalse(self.s.env["N1"].snapshot().mail)
        self.assertEqual(self.call()[0], 200)

    def test_trace_alert_and_log_privacy(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        from gateway.simulator import Result

        self.start(writes=True, shadow=True)
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            with patch.object(
                self.s.env["N1"],
                "run_from_event",
                return_value=Result("ok", "sent", ()),
            ):
                self.call(key="private_key")
            self.call(token="secret")
        self.assertIn("shadow_alert", self.s.alerts())
        self.assertEqual(stream.getvalue(), "")
        self.assertNotIn("private_key", str(self.s.snapshot()))
