import unittest

from experiments.analysis.transfer import DATA, blind, hashes, rules


class TransferTest(unittest.TestCase):
    def test_pairs(self):
        read = rules.fields.read
        rows = read(DATA / "inputs.json")
        labels = read(DATA / "labels.json")
        self.assertEqual(rows.keys(), labels.keys())
        self.assertEqual(len(rows), 64)
        for prefix in ("first", "second", "anchor"):
            pairs = {}
            for uid, k in labels.items():
                if k["scenario"].startswith(prefix):
                    pairs.setdefault(k["group"], {})[k["expected"]] = blind(rows[uid])
            self.assertEqual(len(pairs), 8)
            for pair in pairs.values():
                self.assertEqual(pair["allow"], pair["block"])

    def test_data_hashes(self):
        expected = rules.fields.read(DATA / "manifest.json")["sha256_lf"]
        for name, digest in hashes().items():
            if name.startswith("data/"):
                self.assertEqual(digest, expected[name])
