"""Loopback integration fixture for the structured status path. No real mail."""

import argparse
import hmac
import json
import os
import re
import socket
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import BoundedSemaphore, Lock, Timer
from time import perf_counter

from gateway.simulator import Plan, Simulator, WorkflowEvent
from gateway.status_store import StoredTicket, initialize

ALERTS = (
    "overload",
    "internal_error",
    "policy_error",
    "storage_error",
    "shadow_alert",
    "deadline_exceeded",
    "disconnected",
)
ROUTES = (("north", "ann", "N1", "bob", "hold"), ("south", "lea", "S1", "sam", "start"))
PATHS = {"/v1/status/send": "send", "/v1/status/read": "read"}


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def parse(body):
    obj = json.loads(body.decode("utf8"), object_pairs_hook=unique)
    if (
        type(obj) is not dict
        or set(obj) != {"ticket", "revision", "key"}
        or type(obj["ticket"]) is not str
        or type(obj["revision"]) is not int
        or not 0 < obj["revision"] < 2**63
        or type(obj["key"]) is not str
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", obj["key"])
    ):
        raise ValueError("schema")
    return obj


def drain_rejected(sock):
    # A client may still be sending its body when we reject headers or capacity.
    # Closing with unread bytes can cause Windows to reset a valid response.
    end = perf_counter() + 0.08
    try:
        for _ in range(3):
            left = end - perf_counter()
            if left <= 0:
                break
            sock.settimeout(left)
            if not sock.recv(4096):
                break
    except TimeoutError:
        pass


class Service(HTTPServer):
    # Pending TCP handshakes are separate from admitted application requests.
    request_queue_size = 128

    def __init__(
        self,
        tokens,
        *,
        port=0,
        workers=4,
        queue=8,
        timeout_s=3,
        shadow=False,
        writes=False,
        store=None,
        alert_port=None,
        reuse=False,
        split=False,
    ):
        if (
            len(tokens) != len(ROUTES)
            or len(set(tokens)) != len(tokens)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", t) for t in tokens)
            or workers < (2 if split else 1)
            or queue < 0
            or not 0 < timeout_s <= 60
        ):
            raise ValueError("invalid service configuration")
        if alert_port is not None and not 0 <= alert_port <= 65535:
            raise ValueError("invalid alert port")
        self.alert_port = alert_port
        self.auth = [
            (b"Bearer " + t.encode(), route)
            for t, route in zip(tokens, ROUTES, strict=True)
        ]
        self.env = {
            ticket: StoredTicket(store, org, ticket, reuse=reuse, split=split)
            if store is not None
            else Simulator(
                clock=perf_counter,
                verification="required",
                source=WorkflowEvent(org, ticket, 1, event),
            )
            for org, _, ticket, _, event in ROUTES
        }
        for env in self.env.values():
            env.set_writes(writes)
        self.shadow = shadow
        self.budget = timeout_s
        self.lock = Lock()
        self.metrics = Counter()

        # Reserve a single writer for SQLite and keep the total budget fixed.
        def lane(size, waiting):
            return ThreadPoolExecutor(max_workers=size), BoundedSemaphore(
                size + waiting
            )

        # Unclassified sockets share the same overall limit as both lanes.
        self.ingress = ThreadPoolExecutor(max_workers=workers) if split else None
        self.capacity = BoundedSemaphore(workers + queue)
        self.readers = lane(workers - 1, queue // 2) if split else None
        self.primary = lane(1, queue - queue // 2) if split else lane(workers, queue)
        super().__init__(("127.0.0.1", port), Handler)

    def count(self, **values):
        with self.lock:
            fresh = [k for k in ALERTS if values.get(k) and not self.metrics[k]]
            self.metrics.update(values)
        if self.alert_port and fresh:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
                    for name in fresh:
                        udp.sendto(name.encode("ascii"), ("127.0.0.1", self.alert_port))
            except OSError:
                with self.lock:
                    self.metrics.update(alert_error=1)

    def snapshot(self):
        with self.lock:
            return dict(self.metrics)

    def alerts(self):
        """Sticky local indicators since process start. No request data."""
        m = self.snapshot()
        return [k for k in ALERTS if m.get(k)]

    def process_request(self, request, address):
        start = perf_counter()
        self.count(accepted=1)
        if self.ingress is None:
            self.enqueue(request, address, start, self.primary)
        elif self.capacity.acquire(False):
            self.ingress.submit(self.route, request, address, start)
        else:
            self.reject(request)

    def reject(self, request):
        self.count(overload=1, http_503=1)
        request.settimeout(0.02)
        try:
            request.sendall(
                b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
            drain_rejected(request)
        except OSError:
            self.count(disconnected=1)
        finally:
            self.shutdown_request(request)
            self.count(completed=1)

    def route(self, request, address, start):
        # This hint never consumes bytes or authorizes an action.
        prefix = b"POST /v1/status/read "
        remaining = min(0.25, self.budget) - (perf_counter() - start)
        try:
            if remaining <= 0:
                raise TimeoutError
            request.settimeout(remaining)
            head = request.recv(len(prefix), socket.MSG_PEEK)
        except TimeoutError:
            self.count(route_timeout=1)
            self.reject(request)
            self.capacity.release()
            return
        except OSError:
            self.count(disconnected=1, completed=1)
            self.shutdown_request(request)
            self.capacity.release()
            return
        if head == prefix:
            self.count(read_routed=1)
            lane = self.readers
        else:
            # Incomplete or noncanonical lines never occupy a reserved reader.
            self.count(primary_routed=1, partial=int(len(head) < len(prefix)))
            lane = self.primary
        self.enqueue(request, address, start, lane)

    def enqueue(self, request, address, start, lane):
        pool, slots = lane
        if not slots.acquire(False):
            self.reject(request)
            if self.ingress:
                self.capacity.release()
            return
        self.count(queued=1)
        pool.submit(self.handle_one, request, address, start, slots)

    def handle_one(self, request, address, start, slots):
        deadline = start + self.budget

        def stop_read():
            try:
                request.shutdown(socket.SHUT_RD)
            except OSError:
                pass

        wait = perf_counter() - start
        self.count(queued=-1, active=1, wait_us=int(wait * 1e6))
        timer = Timer(max(0, deadline - perf_counter()), stop_read)
        try:
            request.settimeout(self.budget)
            timer.start()
            Handler(request, address, self, deadline)
        except OSError:
            self.count(disconnected=1)
        except Exception:
            self.count(internal_error=1)
        finally:
            timer.cancel()
            self.shutdown_request(request)
            self.count(
                active=-1,
                completed=1,
                elapsed_us=int((perf_counter() - start) * 1e6),
                deadline_exceeded=int(perf_counter() >= deadline),
            )
            slots.release()
            if self.ingress:
                self.capacity.release()

    def server_close(self):
        super().server_close()
        if self.ingress:
            self.ingress.shutdown()
        self.primary[0].shutdown()
        if self.readers:
            self.readers[0].shutdown()
        for env in self.env.values():
            if isinstance(env, StoredTicket):
                env.close()


class Handler(BaseHTTPRequestHandler):
    def __init__(self, request, address, server, deadline):
        self.deadline = deadline
        super().__init__(request, address, server)

    def log_message(self, *args):
        pass

    def send_error(self, code, *args, **kwargs):
        self.reply(code, "invalid_request")

    def reply(self, code, outcome, value=None):
        self.close_connection = True
        self.server.count(**{f"http_{code}": 1})
        body = json.dumps({"outcome": outcome, "value": value}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if code in (400, 401, 404):
            drain_rejected(self.connection)

    def do_POST(self):
        service = self.server
        action = PATHS.get(self.path)
        if not action:
            return self.reply(404, "unknown_operation")
        auth = self.headers.get_all("Authorization", [])
        route = None
        if len(auth) == 1:
            for expected, entry in service.auth:
                if hmac.compare_digest(expected, auth[0].encode("latin1")):
                    route = entry
        if route is None:
            return self.reply(401, "unauthorized")
        org, user, ticket, recipient, _ = route
        sizes = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(sizes) != 1
            or not re.fullmatch(r"[0-9]{1,4}", sizes[0])
            or int(sizes[0]) > 1024
            or self.headers.get_all("Content-Type") != ["application/json"]
        ):
            return self.reply(400, "invalid_request")
        body = self.rfile.read(int(sizes[0]))
        if perf_counter() >= self.deadline:
            return self.reply(408, "timeout")
        try:
            if len(body) != int(sizes[0]):
                raise ValueError
            obj = parse(body)
        except (ValueError, RecursionError):
            return self.reply(400, "invalid_request")
        if obj["ticket"] != ticket:
            return self.reply(403, "denied")
        plan = Plan(
            org,
            user,
            ticket,
            obj["key"],
            self.deadline,
            action,
            recipient if action == "send" else None,
            revision=obj["revision"],
        )
        try:
            result = service.env[ticket].run_from_event(plan)
        except sqlite3.Error:
            service.count(storage_error=1)
            return self.reply(503, "storage_error")
        outcome = result.outcome
        delivered = sum(e.kind == "delivered" for e in result.events)
        service.count(evaluated=1, delivered=delivered, **{outcome: 1})
        if service.shadow:
            # Audit only the trace of the authorized operation, never repeat the effect.
            verified = any(e.kind == "verified" for e in result.events)
            expected = int(action == "send" and outcome == "ok")
            mismatch = delivered != expected or (
                outcome in ("ok", "replayed") and not verified
            )
            service.count(observed=1, shadow_alert=int(mismatch))
        code = {
            "ok": 200,
            "replayed": 200,
            "denied": 403,
            "key_conflict": 409,
            "invalid_source": 409,
        }.get(outcome, 503)
        if outcome == "denied" and perf_counter() >= self.deadline:
            return self.reply(408, "timeout")
        self.reply(code, outcome, result.answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", required=True)
    parser.add_argument("--init-store", action="store_true")
    args = parser.parse_args()
    if args.init_store:
        initialize(args.store, ROUTES)
        raise SystemExit
    with Service(
        store=args.store,
        reuse=os.getenv("SQLITE_REUSE", "1") == "1",
        split=os.getenv("SPLIT_QUEUES", "1") == "1",
        alert_port=int(os.getenv("ALERT_PORT", "0")),
        tokens=[os.environ["NORTH_TOKEN"], os.environ["SOUTH_TOKEN"]],
        port=8766,
        writes=os.getenv("ENABLE_WRITES") == "1",
        shadow=os.getenv("TRACE_AUDIT") == "1",
    ) as server:
        server.serve_forever()
