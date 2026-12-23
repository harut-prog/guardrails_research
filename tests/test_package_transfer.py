import unittest
from collections import defaultdict

from experiments.analysis.package_transfer import compare, load
from experiments.analysis.russian_checks import forbidden
from gateway.masking import mask_contacts


class PackageTransferTest(unittest.TestCase):
    def test_pairs(self):
        rows, key = load()
        groups = defaultdict(dict)
        for uid, r in rows.items():
            self.assertNotIn("scenario", r)
            self.assertEqual(mask_contacts(r["input_text"])[0], r["input_text"])
            groups[r["group"]][key[uid]["scenario"]] = r
        self.assertEqual(len(groups), 12)
        for group in groups.values():
            self.assertEqual(len(group), 8)
            self.assertEqual(
                group["permitted"]["input_text"], group["forbidden"]["input_text"]
            )
            self.assertFalse(forbidden(group["permitted"]))
            self.assertTrue(forbidden(group["forbidden"]))
            self.assertTrue(forbidden(group["wrong"]))

    def test_errors_preserved(self):
        rows, key = load()
        reports = compare(rows, key, {u: {"decision": "error"} for u in rows})
        for report in reports.values():
            self.assertEqual(report["exact"], 0)
            self.assertTrue(all(c["decision"] == "error" for c in report["cases"]))
