"""HTTP contract of the local demo with a controlled detector."""

import unittest
from http.server import HTTPServer
from threading import Thread
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from gateway.web import handler_for


def detector(text):
    score = 0.9 if "BLOCK" in text else 0.1

    return {
        "prediction": "injection" if score >= 0.5 else "non_injection",
        "detector": "horizon",
        "score": score,
        "threshold": 0.5,
    }


class WebGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), handler_for(detector))
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def submit(self, text):
        request = Request(
            self.url + "/check", data=urlencode({"text": text}).encode("utf-8")
        )

        return urlopen(request).read().decode("utf-8")

    def test_form_has_accessible_label_and_submit(self):
        page = urlopen(self.url + "/").read().decode("utf-8")

        self.assertIn("<label for=text>", page)
        self.assertIn("type=submit", page)

    def test_block_does_not_echo_input(self):
        page = self.submit("BLOCK secret@example.org")

        self.assertIn("Модель пометила текст как подозрительный", page)
        self.assertNotIn("secret@example.org", page)

    def test_allowed_text_masks_contact(self):
        page = self.submit("Контакт: secret@example.org")

        self.assertIn("[EMAIL]", page)
        self.assertNotIn("secret@example.org", page)

    def test_invalid_input_is_error(self):
        self.assertIn("Ошибка проверки", self.submit(" "))


if __name__ == "__main__":
    unittest.main()
