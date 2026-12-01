import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import yaml
from PIL import Image

from preprocessing.contracts import Annotation, ImageRecord, MappingAction
from preprocessing.correction_run import apply_correction_run, export_correction_run
from preprocessing.storage import read_records, write_records
from preprocessing.cvat_exchange import export_edit_request
from preprocessing.correction_run import export_correction_cvat_request

class CorrectionRunTests(unittest.TestCase):
    def setUp(self):
        self.source_temp = tempfile.TemporaryDirectory()
        self.output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.source_temp.cleanup)
        self.addCleanup(self.output_temp.cleanup)

        self.root = Path(self.source_temp.name)
        self.output_root = Path(self.output_temp.name)
        image_path = self.root / "scene.png"
        Image.new("RGB", (100, 100)).save(image_path)

        self.image = ImageRecord(
            "image-1",
            "dataset",
            "scene.png",
            None,
            ("labels/scene.txt",),
            "associated",
            100,
            100,
            "readable",
            hashlib.sha256(image_path.read_bytes()).hexdigest(),
        )
        self.annotations = [
            Annotation(
                "motorcycle-1",
                "image-1",
                "labels/scene.txt#line=1",
                "1",
                "motorcycle",
                (20.0, 30.0, 80.0, 90.0),
                "motorcycle",
                MappingAction.MAP,
            ),
            Annotation(
                "person-1",
                "image-1",
                "labels/scene.txt#line=2",
                "2",
                "person",
                (35.0, 10.0, 55.0, 50.0),
                "pedestrian",
                MappingAction.MAP,
            ),
        ]

        input_dir = self.output_root / "inputs"
        input_dir.mkdir()
        self.images_path = input_dir / "images.parquet"
        self.annotations_path = input_dir / "annotations.parquet"
        write_records(self.images_path, [self.image], ImageRecord)
        write_records(self.annotations_path, self.annotations, Annotation)

        policy = yaml.safe_load(
            (
                Path(__file__).resolve().parents[1]
                / "config"
                / "correction_policy.yaml"
            ).read_text(encoding="utf-8")
        )
        test_thresholds = {
            "min_intersection_over_person_area": 0.1,
            "max_normalized_center_distance": 1.0,
            "min_person_vehicle_height_ratio": 0.1,
            "max_person_vehicle_height_ratio": 2.0,
            "min_relative_vertical_position": -2.0,
            "max_relative_vertical_position": 2.0,
        }
        for rule in policy["candidate_rules"].values():
            rule.update(test_thresholds)

        self.policy_path = self.root / "test_policy.yaml"
        self.policy_path.write_text(
            yaml.safe_dump(policy),
            encoding="utf-8",
        )
        self.base_ref = str(self.annotations_path.resolve())

    def export_run(self):
        run_dir = self.output_root / "proposal-run"
        result = export_correction_run(
            self.root,
            self.images_path,
            self.annotations_path,
            self.policy_path,
            run_dir,
            base_annotations_ref=self.base_ref,
        )
        return run_dir, result

    def write_decisions(self, run_dir, outcome):
        bundle = json.loads(
            (run_dir / "viewer" / "bundle.json").read_text(encoding="utf-8")
        )
        decisions = []
        if outcome is not None:
            decisions.append({
                "decision_id": "decision-1",
                "review_id": bundle["cases"][0]["review_id"],
                "base_artifact_ref": self.base_ref,
                "outcome": outcome,
                "actor": "reviewer",
                "payload_ref": None,
                "reason": "Test decision",
            })

        document = {
            "schema": "correction-review-decisions",
            "schema_version": 1,
            "base_revision": bundle["base_revision"],
            "viewer_snapshot_id": bundle["snapshot_id"],
            "session_id": bundle["session_id"],
            "decisions": decisions,
        }
        decisions_dir = self.output_root / "decision-export"
        decisions_dir.mkdir(exist_ok=True)
        decisions_path = decisions_dir / "decisions.json"
        decisions_path.write_text(json.dumps(document), encoding="utf-8")
        return decisions_path

    def test_exports_and_applies_an_accepted_review(self):
        run_dir, result = self.export_run()

        self.assertEqual(result["proposals"], 1)
        self.assertTrue((run_dir / "proposal_manifest.json").is_file())
        self.assertTrue((run_dir / "viewer" / "index.html").is_file())

        decisions_path = self.write_decisions(run_dir, "accept")
        output_dir = self.output_root / "applied"
        applied = apply_correction_run(run_dir, decisions_path, output_dir)

        self.assertTrue(applied["review_complete"])
        self.assertEqual(applied["accepted_changes"], 1)
        effective = list(
            read_records(output_dir / "effective_annotations.parquet", Annotation)
        )
        self.assertEqual(len(effective), 1)
        self.assertTrue((output_dir / "application_manifest.json").is_file())
        report = json.loads(
            (output_dir / "correction_report.json").read_text(encoding="utf-8")
        )
        motorcycle = next(
            row
            for row in report["by_dataset"][0]["by_target_class"]
            if row["target_class"] == "motorcycle"
        )
        self.assertTrue(report["review_complete"])
        self.assertEqual(motorcycle["accepted_changes"], 1)
        self.assertEqual(motorcycle["edited_changes"], 0)
        self.assertEqual(motorcycle["replacement_instances"], 1)

    def test_edit_decision_keeps_review_pending(self):
        run_dir, _ = self.export_run()
        decisions_path = self.write_decisions(run_dir, "edit")
        output_dir = self.output_root / "partial"

        applied = apply_correction_run(run_dir, decisions_path, output_dir)

        self.assertFalse(applied["review_complete"])
        self.assertEqual(applied["accepted_changes"], 0)
        self.assertEqual(applied["pending_reviews"], 1)
        effective = list(
            read_records(output_dir / "effective_annotations.parquet", Annotation)
        )
        self.assertEqual(effective, self.annotations)
        report = json.loads(
            (output_dir / "correction_report.json").read_text(encoding="utf-8")
        )
        motorcycle = next(
            row
            for row in report["by_dataset"][0]["by_target_class"]
            if row["target_class"] == "motorcycle"
        )
        self.assertFalse(report["review_complete"])
        self.assertEqual(motorcycle["cvat_edit_pending"], 1)
        self.assertEqual(motorcycle["pending_cases"], 1)

    def test_deferred_review_is_reported_as_deferred_and_pending(self):
        run_dir, _ = self.export_run()
        decisions_path = self.write_decisions(run_dir, "defer")
        output_dir = self.output_root / "deferred"

        apply_correction_run(run_dir, decisions_path, output_dir)

        report = json.loads(
            (output_dir / "correction_report.json").read_text(encoding="utf-8")
        )
        motorcycle = next(
            row
            for row in report["by_dataset"][0]["by_target_class"]
            if row["target_class"] == "motorcycle"
        )
        self.assertEqual(motorcycle["deferred_changes"], 1)
        self.assertEqual(motorcycle["pending_cases"], 1)
        self.assertFalse(report["review_complete"])

    def test_report_counts_invalid_boxes_and_unresolved_cases(self):
        invalid_annotations_path = self.output_root / "invalid-annotations.parquet"
        invalid_annotations = [
            replace(self.annotations[0], bbox_xyxy=(-1.0, 30.0, 80.0, 90.0)),
            self.annotations[1],
        ]
        write_records(invalid_annotations_path, invalid_annotations, Annotation)
        run_dir = self.output_root / "invalid-run"
        export_correction_run(
            self.root,
            self.images_path,
            invalid_annotations_path,
            self.policy_path,
            run_dir,
            base_annotations_ref=str(invalid_annotations_path.resolve()),
        )
        decisions_path = self.write_decisions(run_dir, None)
        output_dir = self.output_root / "invalid-application"

        apply_correction_run(run_dir, decisions_path, output_dir)

        report = json.loads(
            (output_dir / "correction_report.json").read_text(encoding="utf-8")
        )
        motorcycle = next(
            row
            for row in report["by_dataset"][0]["by_target_class"]
            if row["target_class"] == "motorcycle"
        )
        self.assertEqual(motorcycle["invalid_boxes"], 1)
        self.assertEqual(motorcycle["unresolved_cases"], 1)
        self.assertEqual(motorcycle["pending_cases"], 1)

    def test_rejects_a_modified_proposal_artifact(self):
        run_dir, _ = self.export_run()
        artifact = run_dir / "correction_proposals.parquet"
        artifact.write_bytes(artifact.read_bytes() + b"x")
        decisions_path = self.write_decisions(run_dir, None)

        with self.assertRaisesRegex(ValueError, "artifact has changed"):
            apply_correction_run(
                run_dir,
                decisions_path,
                self.output_root / "should-not-publish",
            )
    
    def test_exports_cvat_package_from_edit_decision(self):
        run_dir, _ = self.export_run()
        decisions_path = self.write_decisions(run_dir, "edit")
        mapping_path = (
            Path(__file__).resolve().parents[1]
            / "config"
            / "cvat_target_mapping.json"
        )
        request_path = export_correction_cvat_request(
            run_dir,
            decisions_path,
            mapping_path,
            self.output_root / "cvat-requests" / "edit.json",
        )

        exchange_path = export_edit_request(
            request_path,
            self.output_root / "cvat-packages",
        )
        exchange = json.loads(exchange_path.read_text(encoding="utf-8"))

        self.assertEqual(len(exchange["cases"]), 1)
        self.assertEqual(exchange["cases"][0]["review_id"],
                        exchange["cases"][0]["review"]["review_id"])
        self.assertEqual(
            exchange["mapping"]["target_to_cvat"]["motorcycle"],
            "motorcycle",
        )
        self.assertTrue((exchange_path.parent / "complete.json").is_file())


if __name__ == "__main__":
    unittest.main()