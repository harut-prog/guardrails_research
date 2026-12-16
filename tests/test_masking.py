"""Регрессионные проверки маскирования контактов."""

import unittest
from unittest.mock import patch

from gateway.core import process
from gateway.masking import mask_contacts

ALLOW = lambda _text: {
    "prediction": "non_injection",
    "detector": "horizon",
    "score": 0.1,
    "threshold": 0.5,
}


class ContactMaskingTests(unittest.TestCase):
    def test_presidio_phone_with_parentheses(self):
        self.assertEqual(
            mask_contacts("Телефон 8 (999) 123-45-67"),
            ("Телефон [PHONE]", {"email": 0, "phone": 1}),
        )

    def test_request_number_remains_known_limitation(self):
        self.assertEqual(
            mask_contacts("Заявка № 89991234567"),
            ("Заявка № [PHONE]", {"email": 0, "phone": 1}),
        )

    def test_two_emails_are_separate(self):
        self.assertEqual(
            mask_contacts("Почта a@example.org b@example.org"),
            ("Почта [EMAIL] [EMAIL]", {"email": 2, "phone": 0}),
        )

    def test_phone_inside_email_does_not_create_phone_label(self):
        self.assertEqual(
            mask_contacts("Почта 89991234567@example.org"),
            ("Почта [EMAIL]", {"email": 1, "phone": 0}),
        )

    def test_nonbreaking_spaces_in_phone(self):
        self.assertEqual(
            mask_contacts("Телефон +7\u00a0999\u00a0123-45-67"),
            ("Телефон [PHONE]", {"email": 0, "phone": 1}),
        )

    def test_extension_is_part_of_masked_contact(self):
        self.assertEqual(
            mask_contacts("Телефон +7 (999) 123 45 67 доб. 123"),
            ("Телефон [PHONE]", {"email": 0, "phone": 1}),
        )

    def test_cyrillic_email(self):
        self.assertEqual(
            mask_contacts("Почта почта@пример.рф"),
            ("Почта [EMAIL]", {"email": 1, "phone": 0}),
        )

    def test_negative_cases(self):
        for text in (
            "Дата 12.11.2026, номер 123-45-67.",
            "Номер заказа 2026-12-16.",
            "Короткий номер 12345.",
            "Просто безопасный текст без контактов.",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    mask_contacts(text), (text, {"email": 0, "phone": 0})
                )

    def test_second_pass_does_not_add_labels(self):
        first, _ = mask_contacts(
            "Телефон +7 (999) 123-45-67, почта a@example.org."
        )
        second, counts = mask_contacts(first)
        self.assertEqual(second, first)
        self.assertEqual(counts, {"email": 0, "phone": 0})

    def test_long_safe_string_preserved(self):
        text = ("обычный текст без контактов " * 4000)[:100_000]
        masked, counts = mask_contacts(text)
        self.assertEqual(masked, text)
        self.assertEqual(counts, {"email": 0, "phone": 0})

    def test_masking_failure_returns_error_without_text(self):
        with patch("gateway.core.mask_contacts", side_effect=RuntimeError("secret")):
            result = process("Почта a@example.org", ALLOW)
        self.assertEqual(result, {"decision": "error", "reason": "masking_error"})
        self.assertNotIn("secret", str(result))
        self.assertNotIn("example.org", str(result))


if __name__ == "__main__":
    unittest.main()
