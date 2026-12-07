"""Synthetic-only tests of the release controls."""

import tempfile
import unittest
from pathlib import Path

from src.common import sha256, write_json
from src.final_evaluation import claim_attempt, verify_release


class FinalGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.lock = self.root / "lock.json"
        self.approval = self.root / "approval.json"
        self.review = self.root / "review.json"
        write_json(self.review, {"decision": "pass"})
        write_json(self.lock, {
            "schema": 1,
            "inputs": {"review.json": sha256(self.review)},
            "review": "review.json",
        })
        write_json(self.approval, {
            "authorization": "official-holdout-evaluation",
            "lock_sha256": sha256(self.lock),
            "approval_reference": "synthetic test only",
        })

    def test_valid_synthetic_release(self):
        _, digest = verify_release(self.lock, self.approval, self.root)
        self.assertEqual(digest, sha256(self.lock))

    def test_rejects_approval_without_lock_identity(self):
        write_json(self.approval, {"authorization": "official-holdout-evaluation"})
        with self.assertRaises(PermissionError):
            verify_release(self.lock, self.approval, self.root)

    def test_rejects_changed_input(self):
        write_json(self.review, {"decision": "revise"})
        with self.assertRaises(ValueError):
            verify_release(self.lock, self.approval, self.root)

    def test_claim_is_exclusive(self):
        marker = self.root / "attempt.json"
        claim_attempt(marker, sha256(self.lock))
        with self.assertRaises(FileExistsError):
            claim_attempt(marker, sha256(self.lock))


if __name__ == "__main__":
    unittest.main()
