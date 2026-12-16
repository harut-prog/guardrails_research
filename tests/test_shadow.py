import re
import unittest
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import urlencode
from urllib.request import urlopen

from gateway.fusion import ConsensusDetector
from gateway.review_queue import ReviewQueue
from gateway.shadow import BandShadow, band_decision
from gateway.web import handler_for


class ShadowTests(unittest.TestCase):
    def test_boundary(self):
        for h, w, d, expected in [
            (0.349999, 0, "allow", "allow"),
            (0, 0.35, "allow", "review"),
            (0.499999, 0.1, "mask", "review"),
            (0.1, 0.2, "mask", "mask"),
            (0.5, 0.1, "review", "review"),
            (0.5, 0.5, "block", "block"),
            (0.4, 0.1, "review", "review"),
        ]:
            self.assertEqual(
                band_decision(d, {"horizon": h, "wolf_small": w}), expected
            )
        observer = BandShadow()
        for score in [float("nan"), 0.5, True, -1]:
            observer.observe("allow", {"horizon": score, "wolf_small": 0})
        observer.observe("error", None)
        self.assertEqual(observer.counts, {"errors": 4, "skipped": 1})

    def test_http_isolation(self):
        shadow = BandShadow()
        detector = ConsensusDetector(
            lambda t: {"score": 0.9 if t == "review" else 0.4}, lambda t: {"score": 0.1}
        )
        with TemporaryDirectory() as tmp:
            q = ReviewQueue(Path(tmp) / "q.db")
            handler = handler_for(detector, "policy", "source", q, shadow=shadow)
            with HTTPServer(("127.0.0.1", 0), handler) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    with urlopen(
                        f"http://127.0.0.1:{server.server_port}/", timeout=5
                    ) as resp:
                        token = re.search(
                            r'name="csrf" value="([^"]+)"', resp.read().decode()
                        )[1]

                    def submit(text, expected):
                        with urlopen(
                            f"http://127.0.0.1:{server.server_port}/check",
                            urlencode({"text": text, "csrf": token}).encode(),
                            timeout=5,
                        ) as response:
                            self.assertIn("badge " + expected, response.read().decode())

                    submit("safe", "allow")
                    submit("test@example.org", "mask")
                    with patch(
                        "gateway.shadow.band_decision", side_effect=RuntimeError
                    ):
                        submit("another", "allow")
                    self.assertEqual(len(q.list_recent()), 0)
                    submit("review", "review")
                    self.assertEqual(len(q.list_recent()), 1)
                    self.assertEqual(
                        shadow.counts,
                        {
                            "allow->review": 1,
                            "mask->review": 1,
                            "review->review": 1,
                            "errors": 1,
                        },
                    )
                finally:
                    server.shutdown()
                    thread.join()
