import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml
from PIL import Image

from preprocessing.correction_archives import load_correction_archive_records
from preprocessing.correction_run import (
    apply_correction_run,
    export_correction_archive_run,
    export_correction_cvat_request,
)
from preprocessing.cvat_exchange import export_edit_request


class CorrectionArchiveTests(unittest.TestCase):
    def setUp(self):
        self.source_temp = tempfile.TemporaryDirectory()
        self.output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.source_temp.cleanup)
        self.addCleanup(self.output_temp.cleanup)
        self.root = Path(self.source_temp.name)
        self.output_root = Path(self.output_temp.name)
        self.archive_path = self.root / "test.zip"

        image_buffer = tempfile.SpooledTemporaryFile()
        Image.new("RGB", (100, 100)).save(image_buffer, format="PNG")
        image_buffer.seek(0)
        image_bytes = image_buffer.read()
        image_buffer.close()

        with zipfile.ZipFile(self.archive_path, "w") as archive:
            archive.writestr(
                "dataset/data.yaml",
                yaml.safe_dump(
                    {
                        "names": {
                            0: "car",
                            1: "motorcycle",
                            2: "truck",
                            3: "bus",
                            4: "person",
                        }
                    }
                ),
            )
            archive.writestr("dataset/images/train/scene.png", image_bytes)
            archive.writestr(
                "dataset/labels/train/scene.txt",
                "1 0.5 0.65 0.6 0.5\n4 0.5 0.4 0.2 0.5\n",
            )
            archive.writestr("dataset/images/train/unlabeled.png", image_bytes)

        self.sources_path = self.root / "sources.yaml"
        self.sources_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "datasets": [
                        {
                            "dataset_id": "test_zip",
                            "archive": "test.zip",
                            "archive_root": "dataset",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.mapping_path = self.root / "mapping.yaml"
        self.mapping_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "datasets": {
                        "test_zip": {
                            "classes": {
                                str(class_id): {
                                    "original_name": name,
                                    "action": "map",
                                    "target_class": target,
                                }
                                for class_id, name, target in (
                                    (0, "car", "car"),
                                    (1, "motorcycle", "motorcycle"),
                                    (2, "truck", "truck"),
                                    (3, "bus", "bus"),
                                    (4, "person", "pedestrian"),
                                )
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        project = Path(__file__).resolve().parents[1]
        self.taxonomy_path = project / "config" / "taxonomy.yaml"
        self.policy_path = project / "config" / "correction_policy.yaml"

    def test_reads_yolo_records_from_zip_and_keeps_missing_labels_explicit(self):
        loaded = load_correction_archive_records(
            self.root,
            self.sources_path,
            self.mapping_path,
            self.taxonomy_path,
        )

        self.assertEqual(len(loaded.images), 2)
        self.assertTrue(all(image.decode_state == "readable" for image in loaded.images))
        missing = next(
            image
            for image in loaded.images
            if image.image_path.endswith("unlabeled.png")
        )
        self.assertEqual(missing.association_state, "missing")
        self.assertEqual(missing.annotation_refs, ())
        self.assertEqual(
            {annotation.target_class for annotation in loaded.annotations},
            {"motorcycle", "pedestrian"},
        )
        self.assertEqual(loaded.preflight["datasets"][0]["missing_annotation_images"], 1)

    def test_archive_review_export_uses_zip_images_without_extraction(self):
        output = self.output_root / "review-run"
        result = export_correction_archive_run(
            self.root,
            self.sources_path,
            self.mapping_path,
            self.taxonomy_path,
            self.policy_path,
            output,
        )

        self.assertEqual(result["state"], "review_ready")
        self.assertEqual(result["reviews"], 1)
        self.assertTrue((output / "viewer" / "previews").is_dir())
        manifest = json.loads(
            (output / "proposal_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(manifest["source_archives"]), 1)
        self.assertTrue((output / "inputs" / "images.parquet").is_file())
        self.assertEqual(
            json.loads((output / "source_preflight.json").read_text(encoding="utf-8"))[
                "datasets"
            ][0]["missing_annotation_images"],
            1,
        )
        bundle = json.loads(
            (output / "viewer" / "bundle.json").read_text(encoding="utf-8")
        )
        decisions_dir = self.output_root / "decision-export"
        decisions_dir.mkdir()
        decisions_path = decisions_dir / "acceptance.json"
        decisions_path.write_text(
            json.dumps(
                {
                    "schema": "correction-review-decisions",
                    "schema_version": 1,
                    "base_revision": bundle["base_revision"],
                    "viewer_snapshot_id": bundle["snapshot_id"],
                    "session_id": bundle["session_id"],
                    "decisions": [
                        {
                            "decision_id": "accept-1",
                            "review_id": bundle["cases"][0]["review_id"],
                            "base_artifact_ref": bundle["base_revision"],
                            "outcome": "accept",
                            "actor": "reviewer",
                            "payload_ref": None,
                            "reason": "Confirmed the motorcycle and rider box.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        applied = apply_correction_run(
            output,
            decisions_path,
            self.output_root / "applied",
        )
        self.assertEqual(applied["accepted_changes"], 1)

    def test_cvat_export_reads_the_pinned_image_from_the_zip(self):
        run_dir = self.output_root / "review-run"
        export_correction_archive_run(
            self.root,
            self.sources_path,
            self.mapping_path,
            self.taxonomy_path,
            self.policy_path,
            run_dir,
        )
        bundle = json.loads(
            (run_dir / "viewer" / "bundle.json").read_text(encoding="utf-8")
        )
        decisions_dir = self.output_root / "decision-export"
        decisions_dir.mkdir()
        decisions_path = decisions_dir / "decisions.json"
        decisions_path.write_text(
            json.dumps(
                {
                    "schema": "correction-review-decisions",
                    "schema_version": 1,
                    "base_revision": bundle["base_revision"],
                    "viewer_snapshot_id": bundle["snapshot_id"],
                    "session_id": bundle["session_id"],
                    "decisions": [
                        {
                            "decision_id": "edit-1",
                            "review_id": bundle["cases"][0]["review_id"],
                            "base_artifact_ref": bundle["base_revision"],
                            "outcome": "edit",
                            "actor": "reviewer",
                            "payload_ref": None,
                            "reason": "Inspect the joint box in CVAT.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        project = Path(__file__).resolve().parents[1]
        request = export_correction_cvat_request(
            run_dir,
            decisions_path,
            project / "config" / "cvat_target_mapping.json",
            self.output_root / "cvat-requests" / "edit.json",
        )

        exchange_path = export_edit_request(
            request,
            self.output_root / "cvat-packages",
        )
        with zipfile.ZipFile(exchange_path.parent / "images.zip") as archive:
            self.assertEqual(len(archive.namelist()), 1)
            self.assertEqual(archive.testzip(), None)

    def test_archive_change_invalidates_the_exported_review_run(self):
        output = self.output_root / "review-run"
        export_correction_archive_run(
            self.root,
            self.sources_path,
            self.mapping_path,
            self.taxonomy_path,
            self.policy_path,
            output,
        )
        self.archive_path.write_bytes(self.archive_path.read_bytes() + b"changed")

        with self.assertRaisesRegex(ValueError, "Pinned correction archive has changed"):
            apply_correction_run(
                output,
                self.output_root / "missing-decisions.json",
                self.output_root / "application",
            )

    def test_rejects_unsafe_zip_member_paths(self):
        with zipfile.ZipFile(self.archive_path, "a") as archive:
            archive.writestr("../outside.txt", "not safe")

        with self.assertRaisesRegex(ValueError, "Unsafe or unsupported ZIP member"):
            load_correction_archive_records(
                self.root,
                self.sources_path,
                self.mapping_path,
                self.taxonomy_path,
            )


if __name__ == "__main__":
    unittest.main()
