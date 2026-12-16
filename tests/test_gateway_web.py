"""Проверки HTTP-контракта локального интерфейса с управляемым детектором."""

import re
import unittest
from http.server import HTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from gateway.core import MAX_TEXT_LENGTH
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

    def test_block_and_unicode_reason_are_rendered(self):
        page = render(
            {
                "decision": "block",
                "reason": "unicode_obfuscation",
                "class": 1,
                "unicode_findings": {"zero_width": 1},
                "scores": {"horizon": 0.01, "wolf_small": 0.02},
                "fused_score": 0.015,
            }
        )
        self.assertIn("badge block", page)
        self.assertIn("невидимые символы внутри слова: 1", page)
        self.assertIn("Причина блокировки", page)
        self.assertIn("Оценка Horizon: 0.0100", page)

    def test_demo_presets_present_outside_main_form(self):
        page = render()

        self.assertIn("Быстрые демонстрационные сценарии", page)
        self.assertIn("Скрытый символ Unicode", page)
        self.assertIn("textarea:user-invalid", page)

    def test_host_check_and_missing_page(self):
        with self.assertRaises(HTTPError) as blocked_host:
            urlopen(Request(self.url + "/", headers={"Host": "untrusted.example"}))
        self.assertEqual(blocked_host.exception.code, 403)
        with self.assertRaises(HTTPError) as missing:
            urlopen(self.url + "/missing")
        self.assertEqual(missing.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
