import unittest

import numpy as np
import pandas as pd

from src.common import PROTOCOL_PATH, read_json
from src.data import feature_groups, make_splits, parse_aps_csv, partition_summary


def example_payload(token):
    preamble = b"source preamble\r\n" * 20
    header = ("class," + ",".join(f"aa_{i:03}" for i in range(170)) + "\r\n").encode()
    return preamble + header + b"pos," + token + b"," + b"1," * 168 + b"2\r\n"


class DataAuditTests(unittest.TestCase):
    def test_parser_accepts_lowercase_na_and_preserves_position(self):
        X, y, preamble = parse_aps_csv(example_payload(b"na"), 1)
        self.assertEqual((X.shape, X.index.tolist(), y.tolist(), preamble), ((1, 170), [0], [1], 20))
        self.assertEqual(X.isna().sum().sum(), 1)

    def test_parser_rejects_unexpected_missing_token(self):
        with self.assertRaisesRegex(ValueError, "Unexpected APS predictor token"):
            parse_aps_csv(example_payload(b"N/A"), 1)

    def test_parser_preserves_short_official_header_suffixes(self):
        revised = example_payload(b"1").replace(b"aa_000,aa_001", b"am_0,ec_00")
        X, _, _ = parse_aps_csv(revised, 1)
        self.assertEqual(X.columns[:2].tolist(), ["am_0", "ec_00"])

    def test_conflicting_duplicate_stays_in_one_split_with_prevalence_tolerance(self):
        X = pd.DataFrame({"a": np.arange(2500), "b": np.arange(2500, dtype=float)})
        X.loc[:1, "a"] = 0
        X.loc[:1, "b"] = [0.0, -0.0]
        y = np.zeros(2500, dtype=np.int8)
        y[::25] = 1
        groups = feature_groups(X)
        self.assertEqual(len(np.unique(groups)), 2499)
        self.assertEqual(groups[0], groups[1])
        splits, info = make_splits(y, groups, read_json(PROTOCOL_PATH))
        self.assertEqual(len(splits), 12)
        self.assertEqual(info["strategy"], "StratifiedGroupKFold")
        self.assertTrue(all(info["checks"].values()))
        self.assertEqual(np.isin([0, 1], splits["fit"]).sum() % 2, 0)

    def test_overlapping_split_is_rejected(self):
        rows = np.arange(100)
        with self.assertRaisesRegex(ValueError, "overlap"):
            partition_summary(rows % 2, rows[:80], rows[79:], rows, rows, 0.003)

    def test_group_concentrating_all_positives_is_rejected(self):
        rows = np.arange(500)
        groups = rows.copy()
        groups[:25] = 0
        with self.assertRaisesRegex(ValueError, "No prespecified outer split passes"):
            make_splits(rows < 25, groups, read_json(PROTOCOL_PATH))
