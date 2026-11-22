"""Минимальная проверка логики отбора на фиктивных оценках."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "preparation" / "select_round2.py"
SPEC = importlib.util.spec_from_file_location("select_round2", SCRIPT)
select_round2 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(select_round2)


class SelectionTest(unittest.TestCase):
    def test_uncertainty_order_and_group_diversity(self) -> None:
        rows = [
            {"id": "A1", "group": "A", "score": 0.49},
            {"id": "A2", "group": "A", "score": 0.51},
            {"id": "A3", "group": "A", "score": 0.90},
            {"id": "B1", "group": "B", "score": 0.48},
            {"id": "B2", "group": "B", "score": 0.20},
            {"id": "C1", "group": "C", "score": 0.52},
            {"id": "C2", "group": "C", "score": 0.80},
        ]

        selected = select_round2.choose_candidates(rows, set(), count=5)

        self.assertEqual([row["id"] for row in selected[:3]], ["A1", "B1", "C1"])
        self.assertEqual([row["id"] for row in selected[3:]], ["A2", "B2"])
        self.assertEqual(len({row["group"] for row in selected[:3]}), 3)


if __name__ == "__main__":
    unittest.main()
