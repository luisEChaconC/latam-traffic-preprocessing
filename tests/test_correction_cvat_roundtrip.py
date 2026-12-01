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
    export_correction_cvat_request,
    export_correction_run,
    export_correction_cvat_return_review
)
from preprocessing.cvat_exchange import (
    export_edit_request,
    import_edited_annotations,
)
from preprocessing.storage import write_records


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
                "person",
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


if __name__ == "__main__":
    unittest.main()