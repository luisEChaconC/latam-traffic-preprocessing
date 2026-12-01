import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml
from PIL import Image

from preprocessing.contracts import Annotation, ImageRecord, MappingAction
from preprocessing.correction_run import (
    apply_correction_cvat_return_review,
    export_correction_cvat_request,
    export_correction_run,
    export_correction_cvat_return_review,
    invalidate_correction_downstream,
    restore_correction_application,
)
from preprocessing.cvat_exchange import (
    export_edit_request,
    import_edited_annotations,
)
from preprocessing.storage import read_records, write_records


class CorrectionCvatRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.source_temp = tempfile.TemporaryDirectory()
        self.output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.source_temp.cleanup)
        self.addCleanup(self.output_temp.cleanup)

        self.source_root = Path(self.source_temp.name)
        self.output_root = Path(self.output_temp.name)

        image_path = self.source_root / "scene.png"
        Image.new("RGB", (100, 100)).save(image_path)

        image = ImageRecord(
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
        annotations = [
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
        write_records(self.images_path, [image], ImageRecord)
        write_records(self.annotations_path, annotations, Annotation)
        self.base_ref = str(self.annotations_path.resolve())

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

        self.policy_path = self.source_root / "test_policy.yaml"
        self.policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")

    def test_cvat_return_is_validated_and_remains_pending(self):
        run_dir = self.output_root / "proposal-run"
        export_correction_run(
            self.source_root,
            self.images_path,
            self.annotations_path,
            self.policy_path,
            run_dir,
            base_annotations_ref=self.base_ref,
        )

        bundle = json.loads(
            (run_dir / "viewer" / "bundle.json").read_text(encoding="utf-8")
        )
        decisions_dir = self.output_root / "decisions"
        decisions_dir.mkdir()
        decisions_path = decisions_dir / "decisions.json"
        decisions_path.write_text(
            json.dumps({
                "schema": "correction-review-decisions",
                "schema_version": 1,
                "base_revision": bundle["base_revision"],
                "viewer_snapshot_id": bundle["snapshot_id"],
                "session_id": bundle["session_id"],
                "decisions": [{
                    "decision_id": "decision-edit-1",
                    "review_id": bundle["cases"][0]["review_id"],
                    "base_artifact_ref": self.base_ref,
                    "outcome": "edit",
                    "actor": "reviewer",
                    "payload_ref": None,
                    "reason": "Send the case to CVAT",
                }],
            }),
            encoding="utf-8",
        )

        mapping_path = (
            Path(__file__).resolve().parents[1]
            / "config"
            / "cvat_target_mapping.json"
        )
        request_path = export_correction_cvat_request(
            run_dir,
            decisions_path,
            mapping_path,
            self.output_root / "requests" / "edit.json",
        )
        exchange_path = export_edit_request(
            request_path,
            self.output_root / "cvat-packages",
        )
        exchange = json.loads(exchange_path.read_text(encoding="utf-8"))
        case = exchange["cases"][0]
        proposal_box = case["proposal_boxes"][0]

        xml_root = ET.Element("annotations")
        ET.SubElement(xml_root, "version").text = "1.1"
        image_element = ET.SubElement(
            xml_root,
            "image",
            id="0",
            name=case["name"],
            width=str(case["width"]),
            height=str(case["height"]),
        )
        target_class = proposal_box["target_class"]
        label = exchange["mapping"]["target_to_cvat"][target_class]
        coordinates = proposal_box["bbox_xyxy"]
        ET.SubElement(
            image_element,
            "box",
            label=label,
            xtl=format(coordinates[0], ".17g"),
            ytl=format(coordinates[1], ".17g"),
            xbr=format(coordinates[2], ".17g"),
            ybr=format(coordinates[3], ".17g"),
            occluded="0",
            source="manual",
            z_order="0",
        )
        xml_bytes = ET.tostring(
            xml_root,
            encoding="utf-8",
            xml_declaration=True,
        )

        return_dir = self.output_root / "return"
        return_dir.mkdir()
        return_zip = return_dir / "annotations.zip"
        with zipfile.ZipFile(return_zip, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("annotations.xml", xml_bytes)

        import_root = self.output_root / "imports"
        validated_path = import_edited_annotations(
            return_zip,
            exchange_path,
            exchange["base_annotations_ref"],
            import_root,
        )
        validated_edit = json.loads(validated_path.read_text(encoding="utf-8"))
        imported_case = validated_edit["cases"][0]

        self.assertEqual(validated_edit["state"], "pending_acceptance")
        self.assertEqual(imported_case["review_id"], case["review_id"])
        self.assertEqual(
            {box["annotation_id"] for box in imported_case["removed_boxes"]},
            set(case["parent_annotation_ids"]),
        )
        self.assertEqual(len(imported_case["added_boxes"]), 1)
        self.assertEqual(
            imported_case["added_boxes"][0]["target_class"],
            target_class,
        )
        self.assertTrue((validated_path.parent / "complete.json").is_file())
        self.assertFalse((import_root / "effective_annotations.parquet").exists())
        return_review_dir = self.output_root / "return-review"
        review_result = export_correction_cvat_return_review(
            run_dir,
            validated_path,
            return_review_dir,
        )

        self.assertEqual(review_result["state"], "review_ready")
        self.assertEqual(review_result["reviewable_cases"], 1)
        self.assertEqual(review_result["held_cases"], 0)

        return_bundle = json.loads(
            (return_review_dir / "viewer" / "bundle.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            return_bundle["cases"][0]["bbox_xyxy"],
            proposal_box["bbox_xyxy"],
        )
        self.assertFalse(return_bundle["cases"][0]["allow_cvat_edit"])

        return_decisions_dir = self.output_root / "return-decisions"
        return_decisions_dir.mkdir()
        return_decisions_path = return_decisions_dir / "decisions.json"
        return_decisions_path.write_text(
            json.dumps({
                "schema": "correction-review-decisions",
                "schema_version": 1,
                "base_revision": return_bundle["base_revision"],
                "viewer_snapshot_id": return_bundle["snapshot_id"],
                "session_id": return_bundle["session_id"],
                "decisions": [{
                    "decision_id": "cvat-return-accept-1",
                    "review_id": return_bundle["cases"][0]["review_id"],
                    "base_artifact_ref": self.base_ref,
                    "outcome": "accept",
                    "actor": "reviewer",
                    "payload_ref": None,
                    "reason": "Accept the validated CVAT box",
                }],
            }),
            encoding="utf-8",
        )

        applied_dir = self.output_root / "accepted-cvat-return"
        applied = apply_correction_cvat_return_review(
            return_review_dir,
            return_decisions_path,
            applied_dir,
        )

        self.assertEqual(applied["accepted_changes"], 1)
        self.assertTrue(applied["review_complete"])
        effective = list(
            read_records(applied_dir / "effective_annotations.parquet", Annotation)
        )
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].bbox_xyxy, tuple(proposal_box["bbox_xyxy"]))
        correction_report = json.loads(
            (applied_dir / "correction_report.json").read_text(encoding="utf-8")
        )
        report_classes = {
            row["target_class"]: row
            for row in correction_report["by_dataset"][0]["by_target_class"]
        }
        self.assertEqual(report_classes["motorcycle"]["edited_changes"], 1)
        self.assertEqual(report_classes["motorcycle"]["accepted_changes"], 0)
        self.assertEqual(report_classes["motorcycle"]["candidate_pairs"], 1)
        self.assertEqual(report_classes["motorcycle"]["replacement_instances"], 1)
        self.assertEqual(report_classes["pedestrian"]["final_annotations"], 0)

        application_manifest = json.loads(
            (applied_dir / "application_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        base_snapshot = list(
            read_records(applied_dir / "base_annotations.parquet", Annotation)
        )
        original_annotations = list(
            read_records(self.annotations_path, Annotation)
        )
        self.assertEqual(base_snapshot, original_annotations)
        self.assertEqual(
            application_manifest["artifacts"]["base_annotations.parquet"]["records"],
            len(base_snapshot),
        )
        self.assertEqual(
            application_manifest["base_annotations_input_ref"],
            {
                "path": str(self.annotations_path.resolve()),
                "sha256": hashlib.sha256(
                    self.annotations_path.read_bytes()
                ).hexdigest(),
            },
        )
        self.assertEqual(
            application_manifest["artifacts"]["correction_report.json"][
                "sha256"
            ],
            hashlib.sha256(
                (applied_dir / "correction_report.json").read_bytes()
            ).hexdigest(),
        )
        expected_edit_ref = {
            "path": str(validated_path.resolve()),
            "sha256": hashlib.sha256(validated_path.read_bytes()).hexdigest(),
        }
        self.assertEqual(
            application_manifest["lineage"]["validated_edit_ref"],
            expected_edit_ref,
        )

        def create_downstream(name, annotation_path, annotation_sha, manifest_name):
            downstream_dir = self.output_root / name
            downstream_dir.mkdir()
            selection_path = downstream_dir / "selection.json"
            selection_path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "provisional": True,
                    "mapped_annotations_ref": {
                        "path": str(annotation_path.resolve()),
                        "sha256": annotation_sha,
                    },
                }),
                encoding="utf-8",
            )
            if manifest_name == "selection.json":
                return selection_path

            manifest_path = downstream_dir / manifest_name
            manifest_path.write_text(
                json.dumps({
                    "selection_ref": {
                        "path": str(selection_path.resolve()),
                        "sha256": hashlib.sha256(
                            selection_path.read_bytes()
                        ).hexdigest(),
                    },
                }),
                encoding="utf-8",
            )
            return downstream_dir

        input_annotations_sha = hashlib.sha256(
            self.annotations_path.read_bytes()
        ).hexdigest()
        downstream_run = create_downstream(
            "downstream-run",
            self.annotations_path,
            input_annotations_sha,
            "run.json",
        )
        downstream_selection = create_downstream(
            "downstream-selection",
            self.annotations_path,
            input_annotations_sha,
            "selection.json",
        )
        invalidation = invalidate_correction_downstream(
            applied_dir,
            [downstream_run, downstream_selection],
        )
        application_marker = Path(invalidation["invalidated"][0]["marker"])
        self.assertEqual(invalidation["invalidated"][0]["state"], "stale")
        self.assertEqual(
            json.loads(application_marker.read_text(encoding="utf-8"))["state"],
            "stale",
        )
        self.assertTrue(Path(invalidation["invalidated"][1]["marker"]).is_file())
        self.assertEqual(
            invalidate_correction_downstream(applied_dir, [downstream_run])[
                "invalidated"
            ][0]["state"],
            "already_stale",
        )

        unrelated_selection = create_downstream(
            "unrelated-downstream",
            self.annotations_path,
            "0" * 64,
            "selection.json",
        )
        with self.assertRaisesRegex(ValueError, "does not depend on"):
            invalidate_correction_downstream(applied_dir, [unrelated_selection])
        self.assertFalse(
            list(unrelated_selection.parent.glob("*.stale.*.json"))
        )

        protected_root = self.source_root / "raw"
        protected_root.mkdir()
        protected_selection = protected_root / "selection.json"
        protected_selection.write_text(
            json.dumps({
                "schema_version": 1,
                "provisional": True,
                "mapped_annotations_ref": application_manifest[
                    "base_annotations_input_ref"
                ],
            }),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "outside source and correction roots"):
            invalidate_correction_downstream(applied_dir, [protected_selection])
        self.assertFalse(
            list(protected_root.glob("*.stale.*.json"))
        )

        restored_dir = self.output_root / "restored-cvat-return"
        restored = restore_correction_application(
            applied_dir,
            restored_dir,
            actor="reviewer",
            reason="Undo the accepted CVAT correction",
        )
        self.assertEqual(restored["state"], "restored")
        restored_annotations = list(
            read_records(
                restored_dir / "effective_annotations.parquet",
                Annotation,
            )
        )
        self.assertEqual(restored_annotations, original_annotations)

        restoration_manifest = json.loads(
            (restored_dir / "restoration_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(restoration_manifest["actor"], "reviewer")
        self.assertEqual(
            restoration_manifest["reason"],
            "Undo the accepted CVAT correction",
        )
        self.assertEqual(
            restoration_manifest["source_application_revision"],
            application_manifest["revision"],
        )
        self.assertEqual(
            restoration_manifest["superseded_annotations_ref"]["path"],
            str((applied_dir / "effective_annotations.parquet").resolve()),
        )
        restoration_report = json.loads(
            (restored_dir / "correction_report.json").read_text(
                encoding="utf-8"
            )
        )
        restoration_classes = {
            row["target_class"]: row
            for row in restoration_report["by_dataset"][0]["by_target_class"]
        }
        self.assertEqual(restoration_report["state"], "restored")
        self.assertEqual(
            restoration_classes["motorcycle"]["restored_corrections"], 1
        )
        self.assertEqual(
            restoration_classes["motorcycle"]["final_annotations"], 1
        )
        self.assertEqual(
            restoration_classes["pedestrian"]["final_annotations"], 1
        )
        self.assertEqual(restoration_manifest["counts"]["restored_corrections"], 1)
        downstream_export = create_downstream(
            "downstream-export",
            applied_dir / "effective_annotations.parquet",
            application_manifest["artifacts"]["effective_annotations.parquet"][
                "sha256"
            ],
            "export.json",
        )
        restore_invalidation = invalidate_correction_downstream(
            restored_dir,
            [downstream_export],
        )
        restore_marker = Path(restore_invalidation["invalidated"][0]["marker"])
        self.assertTrue(restore_marker.is_file())

        protected_output = self.source_root / "restore-must-not-write-here"
        with self.assertRaisesRegex(ValueError, "outside the application and image roots"):
            restore_correction_application(
                applied_dir,
                protected_output,
                actor="reviewer",
                reason="Test source-root protection",
            )
        self.assertFalse(protected_output.exists())

        rejected_decisions_dir = self.output_root / "rejected-return-decisions"
        rejected_decisions_dir.mkdir()
        rejected_decisions_path = rejected_decisions_dir / "decisions.json"
        rejected_decisions_path.write_text(
            json.dumps({
                "schema": "correction-review-decisions",
                "schema_version": 1,
                "base_revision": return_bundle["base_revision"],
                "viewer_snapshot_id": return_bundle["snapshot_id"],
                "session_id": return_bundle["session_id"],
                "decisions": [{
                    "decision_id": "cvat-return-reject-1",
                    "review_id": return_bundle["cases"][0]["review_id"],
                    "base_artifact_ref": self.base_ref,
                    "outcome": "reject",
                    "actor": "reviewer",
                    "payload_ref": None,
                    "reason": "Reject the CVAT edit",
                }],
            }),
            encoding="utf-8",
        )
        rejected_dir = self.output_root / "rejected-cvat-return"
        rejected = apply_correction_cvat_return_review(
            return_review_dir,
            rejected_decisions_path,
            rejected_dir,
        )

        self.assertEqual(rejected["accepted_changes"], 0)
        self.assertTrue(rejected["review_complete"])
        rejected_report = json.loads(
            (rejected_dir / "correction_report.json").read_text(encoding="utf-8")
        )
        rejected_motorcycle = next(
            row
            for row in rejected_report["by_dataset"][0]["by_target_class"]
            if row["target_class"] == "motorcycle"
        )
        self.assertTrue(rejected_report["review_complete"])
        self.assertEqual(rejected_motorcycle["rejected_changes"], 1)
        self.assertEqual(
            list(read_records(rejected_dir / "effective_annotations.parquet", Annotation)),
            list(read_records(self.annotations_path, Annotation)),
        )
        with self.assertRaisesRegex(ValueError, "no accepted changes"):
            restore_correction_application(
                rejected_dir,
                self.output_root / "restore-rejected-return",
                actor="reviewer",
                reason="No accepted correction to restore",
            )


if __name__ == "__main__":
    unittest.main()