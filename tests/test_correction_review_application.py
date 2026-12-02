import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from preprocessing.correction_review_application import (
    load_correction_review_decisions,
)
from preprocessing.viewers.correction_review_viewer.correction_review_viewer import (
    _json_bytes,
)


class LoadCorrectionReviewDecisionsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

        snapshot = {
            "title": "Review",
            "base_revision": "annotations-v1",
            "images": {},
            "cases": [{"review_id": "review-1"}],
        }
        self.bundle = {
            **snapshot,
            "snapshot_id": hashlib.sha256(_json_bytes(snapshot)).hexdigest(),
            "session_id": "session-1",
        }
        self.bundle_path = self.root / "bundle.json"
        self.bundle_path.write_text(json.dumps(self.bundle), encoding="utf-8")

        self.document = {
            "schema": "correction-review-decisions",
            "schema_version": 1,
            "base_revision": "annotations-v1",
            "viewer_snapshot_id": self.bundle["snapshot_id"],
            "session_id": "session-1",
            "decisions": [{
                "decision_id": "decision-1",
                "review_id": "review-1",
                "base_artifact_ref": "annotations-v1",
                "outcome": "accept",
                "actor": "reviewer",
                "payload_ref": None,
                "reason": "Confirmed.",
            }],
        }
        self.decisions_path = self.root / "decisions.json"
        self.write_decisions()

    def write_decisions(self):
        self.decisions_path.write_text(
            json.dumps(self.document), encoding="utf-8"
        )

    def test_loads_decisions_for_matching_bundle(self):
        decisions = load_correction_review_decisions(
            self.bundle_path,
            self.decisions_path,
            expected_base_annotations_ref="annotations-v1",
        )

        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].review_id, "review-1")
        self.assertEqual(decisions[0].outcome, "accept")
    
    def test_loads_edit_decision_for_matching_bundle(self):
        self.document["decisions"][0]["outcome"] = "edit"
        self.write_decisions()

        decisions = load_correction_review_decisions(
            self.bundle_path,
            self.decisions_path,
            expected_base_annotations_ref="annotations-v1",
        )

        self.assertEqual(decisions[0].outcome, "edit")

    def test_rejects_decisions_for_another_snapshot(self):
        self.document["viewer_snapshot_id"] = "0" * 64
        self.write_decisions()

        with self.assertRaisesRegex(ValueError, "do not match"):
            load_correction_review_decisions(
                self.bundle_path,
                self.decisions_path,
                expected_base_annotations_ref="annotations-v1",
            )


if __name__ == "__main__":
    unittest.main()