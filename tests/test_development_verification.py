"""Controlled negative tests for the development-stage checks."""

import copy
import unittest

import numpy as np
import pandas as pd

from src.modeling import make_pipeline
from src.verify_development import (
    assert_features, independent_threshold, reconstruct_metrics, verify_candidate_metrics,
    verify_partition, verify_winner,
)


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([0, 1, 0, 1])
        self.rows = np.arange(4)
        self.fit = np.array([0, 1])
        self.validation = np.array([2, 3])

    def check(self, fit, validation, groups):
        return verify_partition(self.labels, fit, validation, self.rows, groups, tolerance=0)

    def test_cover_and_stratify(self):
        counts = self.check(self.fit, self.validation, self.rows)
        self.assertEqual(counts["fit"]["positive_prevalence"], 0.5)
        self.assertEqual(counts["validation"]["positive_prevalence"], 0.5)

    def test_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "rows overlap"):
            self.check(self.fit, np.array([1, 2, 3]), self.rows)

    def test_repeated_or_missing_row_rejected(self):
        with self.assertRaisesRegex(ValueError, "repeats a row ID"):
            self.check(np.array([0, 0, 1]), self.validation, self.rows)
        with self.assertRaisesRegex(ValueError, "loses rows"):
            self.check(self.fit, np.array([2]), self.rows)

    def test_duplicate_predictor_group_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "predictor groups overlap"):
            self.check(self.fit, self.validation, np.array([0, 1, 0, 2]))

    def test_absent_class_rejected(self):
        with self.assertRaisesRegex(ValueError, "class support or prevalence"):
            self.check(np.array([0, 2]), np.array([1, 3]), self.rows)


class FitPolicyTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"sensor": [1.0, 2.0, 3.0, 4.0]})
        self.y = pd.Series([0, 1, 0, 1], name="class")

    def test_target_column_rejected(self):
        features = self.X.assign(**{"class": self.y})
        with self.assertRaisesRegex(ValueError, "target column"):
            assert_features(features, self.y, ["sensor"])

    def test_out_of_scope_pipeline_fit_rejected_before_imputation(self):
        pipeline = make_pipeline(
            "logistic_balanced",
            {"class_weight": "balanced", "C": 1.0, "max_iter": 600, "add_indicator": False},
            allowed_ids=[0, 1], feature_names=self.X.columns, seed=255,
        )
        with self.assertRaisesRegex(ValueError, "fit rows disagree"):
            pipeline.fit(self.X, self.y)
        self.assertFalse(hasattr(pipeline.named_steps["imputer"], "statistics_"))
        pipeline.fit(self.X.iloc[:2], self.y.iloc[:2])
        self.assertEqual(pipeline.named_steps["imputer"].statistics_[0], 1.5)


class MetricReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1])
        self.scores = np.array([0.1, 0.65, 0.6, 0.8])
        self.optimum = {"threshold": 0.6, "fp": 1, "fn": 0, "tp": 2, "cost": 10}
        self.report = {
            "threshold": 0.6,
            "tuned": reconstruct_metrics(self.y, self.scores, 0.6),
            "default": reconstruct_metrics(self.y, self.scores, 0.5),
            "sweep": {"boundaries": 6, "minimum_unrestricted": self.optimum},
        }

    def test_cost_and_threshold_reconstructed(self):
        self.assertEqual(independent_threshold(self.y, self.scores), self.optimum)
        self.assertEqual(verify_candidate_metrics("hist_balanced", self.report, self.y, self.scores), 10)

    def test_equal_cost_prefers_fewer_false_negatives_even_with_tied_scores(self):
        labels = np.array([0] * 50 + [1])
        scores = np.full(51, 0.4)
        self.assertEqual(independent_threshold(labels, scores), {
            "threshold": 0.4, "fp": 50, "fn": 0, "tp": 1, "cost": 500,
        })

    def test_incorrect_cost_rejected(self):
        altered = copy.deepcopy(self.report)
        altered["tuned"]["cost"] = 0
        with self.assertRaisesRegex(ValueError, r"tuned\.cost"):
            verify_candidate_metrics("hist_balanced", altered, self.y, self.scores)

    def test_altered_optimum_rejected(self):
        altered = copy.deepcopy(self.report)
        altered["threshold"] = 0.8
        with self.assertRaisesRegex(ValueError, "threshold"):
            verify_candidate_metrics("hist_balanced", altered, self.y, self.scores)

    def test_nonminimum_candidate_rejected(self):
        with self.assertRaisesRegex(ValueError, "minimum-cost candidate"):
            verify_winner("negative", {"negative": 1000, "boosted": 10}, ["negative", "boosted"])


if __name__ == "__main__":
    unittest.main()
