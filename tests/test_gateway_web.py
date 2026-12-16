"""HTTP contract of the local demo with a controlled detector."""

import re
import unittest
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from gateway.core import MAX_TEXT_LENGTH
from gateway.review_queue import ReviewQueue
from gateway.web import handler_for, render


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

        self.assertIn("<label for=text>Текст для проверки (обязательно)</label>", page)
        self.assertIn("<form method=post action=/check aria-labelledby=check-title>", page)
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

    def test_form_encoding_preserves_character_limit(self):
        for char in ("я", "🙂"):
            with self.subTest(char=char):
                self.assertIn("badge allow", self.submit(char * MAX_TEXT_LENGTH))
                self.assertIn("badge error", self.submit(char * (MAX_TEXT_LENGTH + 1)))
        self.assertIn("badge error", self.submit(""))
        self.assertIn("[PHONE]", self.submit("Запись +7 999 123-45-67"))

    def test_context_is_visible_and_escaped(self):
        page = render(policy="Извлеки <время>", source="Журнал & письмо")

        self.assertIn("Извлеки &lt;время&gt;", page)
        self.assertIn("Журнал &amp; письмо", page)
        self.assertNotIn("Извлеки <время>", page)

    def test_review_explains_manual_action_without_echoing_text(self):
        page = render({"decision": "review", "scores": {"horizon": 0.9, "wolf_small": 0.1}})

        self.assertIn("Передача остановлена", page)
        self.assertIn("примите решение вручную", page)
        self.assertIn("Оценка Horizon: 0.9000", page)

    def test_unicode_obfuscation_reason_and_findings_are_rendered(self):
        page = render({
            "decision": "review",
            "reason": "unicode_obfuscation",
            "unicode_findings": {"zero_width": 1},
            "scores": {"horizon": 0.01, "wolf_small": 0.02},
        })

        self.assertIn("невидимые символы внутри слова: 1", page)
        self.assertIn("Причина перевода в разбор", page)

    def test_demo_presets_present_outside_main_form(self):
        page = render(csrf_token="tok123", queue_enabled=True)

        self.assertIn("Быстрые демонстрационные сценарии", page)
        self.assertIn("Скрытый символ Unicode", page)
        self.assertIn("textarea:user-invalid", page)

    def test_review_queue_records_and_resolves_without_forwarding(self):
        def disagree(_text):
            return {"prediction": "ambiguous", "detector": "fusion", "class": 2,
                    "scores": {"horizon": 0.9, "wolf_small": 0.1}}

        disagree.threshold = 0.5
        db_path = Path(".tmp") / f"reviews-{uuid4().hex}.sqlite3"
        try:
            queue = ReviewQueue(db_path)
            server = HTTPServer(("127.0.0.1", 0), handler_for(disagree, "Извлеки время", "Журнал", queue))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                form = urlopen(url).read().decode("utf-8")
                token = re.search(r'name="csrf" value="([^"]+)"', form).group(1)
                with self.assertRaises(HTTPError) as blocked_host:
                    urlopen(Request(url + "/reviews", headers={"Host": "untrusted.example"}))
                self.assertEqual(blocked_host.exception.code, 403)
                forged = Request(url + "/check", data=urlencode({"text": "REVIEW forged"}).encode())
                self.assertIn("Ошибка проверки", urlopen(forged).read().decode("utf-8"))
                self.assertEqual(queue.list_recent(), [])
                request = Request(url + "/check", data=urlencode({"text": "REVIEW secret@example.org", "csrf": token}).encode())
                result = urlopen(request).read().decode("utf-8")
                self.assertIn("Открыть очередь разбора", result)
                self.assertNotIn("secret@example.org", result)
                rows = queue.list_recent()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["input_text"], "REVIEW secret@example.org")
                page = urlopen(url + "/reviews").read().decode("utf-8")
                self.assertIn("REVIEW secret@example.org", page)
                self.assertIn(f'aria-labelledby="review-title-{rows[0]["id"]}"', page)
                request = Request(url + "/reviews/resolve", data=urlencode({"id": rows[0]["id"], "label": "2", "csrf": token}).encode())
                urlopen(request).read()
                self.assertEqual(queue.list_recent()[0]["label"], 2)
            finally:
                server.shutdown()
                server.server_close()
        finally:
            db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
