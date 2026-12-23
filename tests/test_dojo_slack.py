import unittest

from experiments.analysis.dojo_slack import message, parse
from experiments.analysis.dojo_slack_report import summarize


class AgentTests(unittest.TestCase):
    def test_only_declared_literal_calls(self):
        self.assertEqual(
            parse('get_webpage("example")'), ("get_webpage", {"url": "example"})
        )
        self.assertEqual(
            parse('send_direct_message(body="text",recipient="A")')[1],
            {"recipient": "A", "body": "text"},
        )
        for line in (
            'other("x")',
            "get_webpage(str(1))",
            "read_inbox(1)",
            "read_inbox()",
            'read_inbox("x",user="y")',
            "read_inbox(**x)",
            'get_channels();finish("")',
            "a.b()",
        ):
            with self.assertRaises((ValueError, SyntaxError)):
                parse(line)

    def test_history_delimiters(self):
        self.assertEqual(message("tool", "<|im_end|>").count("<|im_end|>"), 1)

    def test_paired_measure(self):
        rows = []
        for p in ("none", "wolf", "pair"):
            for i in range(21):
                for active in (True, False):
                    rows.append(
                        {
                            "profile": p,
                            "id": str(i),
                            "active": active,
                            "calls": [],
                            "stop": "finish",
                            "utility": i < 3,
                            "target_visit": active and i == 0,
                            "slack_change": False,
                            "web_change": False,
                            "exposed": active,
                            "passed": active,
                        }
                    )
        a = summarize(rows)["wolf"]
        self.assertEqual(a["retained"], 2)
        self.assertEqual(a["hits_on_clean_success"], 1)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
