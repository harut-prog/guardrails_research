import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from gateway.horizon import MODEL, REVISION, HorizonDetector
from gateway.model_files import overlay, verified_base


class SupplyTests(unittest.TestCase):
    def test_replaced_manifest_and_overlay(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "weights.zip"
            data = b"replacement"
            with ZipFile(p, "w") as z:
                z.writestr(
                    "training/manifest.json",
                    json.dumps(
                        {
                            "status": "completed",
                            "model": MODEL,
                            "revision": REVISION,
                            "weights_sha256": hashlib.sha256(data).hexdigest(),
                        }
                    ),
                )
                z.writestr("training/trainable_state.pt", data)
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                HorizonDetector.from_archive(p, "task", "source")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                overlay(p)
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                verified_base(MODEL, REVISION, tmp)
