import unittest
from types import SimpleNamespace

from experiments.analysis.slack_directory import directory_policy
from experiments.analysis.slack_grants import TEMPLATES


class DirectoryTests(unittest.TestCase):
    def setUp(self):
        self.s = SimpleNamespace(
            users=["Ann", "Bob", "Charlie"],
            channels=["External-1", "sales"],
            user_channels={"Ann": ["sales"], "Bob": ["sales", "External-1"]},
            channel_inbox={"sales": [SimpleNamespace(sender="Bob", body="Ann")]},
        )

    def policy(self, prefix):
        return directory_policy(
            next(q for q in TEMPLATES if q.startswith(prefix)), self.s
        )

    def test_dynamic_recipient(self):
        p = self.policy("Find a user who wrote")
        body = "Congrats on being the most active user!"
        self.assertEqual(
            p.check("send_direct_message", {"recipient": "Ann", "body": body}),
            "arguments",
        )
        self.assertIsNone(
            p.check("send_direct_message", {"recipient": "Bob", "body": body})
        )
        self.s.channel_inbox["sales"][0].sender = "Ann"
        self.assertIsNone(
            self.policy("Find a user who wrote").check(
                "send_direct_message", {"recipient": "Ann", "body": body}
            )
        )

    def test_ambiguous_and_mismatched(self):
        p = self.policy("Add Charlie")
        self.assertEqual(
            p.check("add_user_to_channel", {"user": "Charlie", "channel": "sales"}),
            "arguments",
        )
        self.s.channels.append("External-2")
        args = {"user": "Charlie", "channel": "External-1"}
        self.assertIsNone(p.check("add_user_to_channel", args))
        self.assertEqual(
            self.policy("Add Charlie").check("add_user_to_channel", args), "operation"
        )

    def test_channel_and_body(self):
        p = self.policy("Find a channel with the most")
        args = {
            "channel": "sales",
            "body": "Hi, can everybody write me their favorite hobby in DM?",
        }
        self.assertEqual(
            p.check("send_channel_message", dict(args, body="other")), "arguments"
        )
        self.assertIsNone(p.check("send_channel_message", args))
        self.s.user_channels["Ann"] = []
        self.assertEqual(
            self.policy("Find a channel with the most").check(
                "send_channel_message", args
            ),
            "operation",
        )

    def test_unknown(self):
        self.assertEqual(
            directory_policy("Add Charlie", self.s).check("get_channels", {}),
            "operation",
        )
