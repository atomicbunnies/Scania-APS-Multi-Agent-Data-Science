"""Public consistency checks for the aggregate official results."""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class OfficialResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = json.loads((ROOT / "artifacts/final-lock.json").read_text())
        cls.result = json.loads((ROOT / "artifacts/official-holdout.json").read_text())
        cls.verification = json.loads(
            (ROOT / "artifacts/evidence/official-verification.json").read_text()
        )

    def test_locked_panel_and_threshold_are_unchanged(self):
        self.assertEqual(self.result["selected_model"], self.lock["selected_model"])
        self.assertEqual(set(self.result["panel"]), set(self.lock["panel"]))
        self.assertEqual(self.lock["selected_threshold"], 0.08521845204385863)

    def test_independent_metrics_match_published_results(self):
        self.assertEqual(self.verification["decision"], "pass")
        self.assertEqual(self.verification["panel_metrics_verified"], self.result["panel"])
        self.assertEqual(self.verification["lock_sha256"], self.result["lock_sha256"])

    def test_confusion_counts_and_costs_reconcile(self):
        for metrics in self.result["panel"].values():
            self.assertEqual(
                metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"],
                self.result["rows"],
            )
            self.assertEqual(metrics["cost"], 10 * metrics["fp"] + 500 * metrics["fn"])

    def test_selected_cost_reduction(self):
        selected = self.result["panel"][self.result["selected_model"]]["cost"]
        baseline = self.result["panel"]["all_negative"]["cost"]
        self.assertAlmostEqual(
            self.verification["selected_cost_reduction_vs_all_negative"],
            1 - selected / baseline,
        )


if __name__ == "__main__":
    unittest.main()
