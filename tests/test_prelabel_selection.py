import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PIL import Image

from preprocessing.contracts import (
    Annotation,
    AnnotationObservation,
    DuplicateCandidate,
    DuplicateDecision,
    GeneratedAnnotation,
    ImageDecision,
    ImageRecord,
    Issue,
    MappingAction,
    PrelabelImageOutcome,
    ReviewItem,
)
from preprocessing.export import export_yolo
from preprocessing.runner import run_provisional_pipeline
from preprocessing.selection import select_export_images
from preprocessing.storage import read_records, write_json, write_records


class PrelabelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.case = self._make_case("with-original-labels", with_original=True)

    @staticmethod
    def _sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _make_case(self, name, *, with_original):
        base = self.base / name
        root = base / "raw"
        inputs = base / "inputs"
        derived = base / "derived"
        image_rel = "ds/images/image-1.png"
        label_rel = "ds/labels/image-1.txt"
        image_path = root / Path(image_rel)
        label_path = root / Path(label_rel)

        image_path.parent.mkdir(parents=True)
        inputs.mkdir(parents=True)
        derived.mkdir(parents=True)
        Image.new("RGB", (100, 80), color="white").save(image_path)

        if with_original:
            label_path.parent.mkdir(parents=True)
            label_path.write_text("0 0.2 0.25 0.2 0.25\n", encoding="utf-8")
            refs = (label_rel,)
            association_state = "associated"
            source_annotation = Annotation(
                "source-ann",
                "image-1",
                f"{label_rel}#line=1",
                "0",
                "car",
                (10.0, 10.0, 30.0, 30.0),
            )
            annotations = [source_annotation]
            observations = [
                AnnotationObservation(
                    "image-1", label_rel, "yolo_bbox", "parsed", "nonempty", 1
                )
            ]
            issues = []
            mapped = [
                Annotation(
                    source_annotation.annotation_id,
                    source_annotation.image_id,
                    source_annotation.source_ref,
                    source_annotation.raw_class_id,
                    source_annotation.raw_class_name,
                    source_annotation.bbox_xyxy,
                    target_class="car",
                    mapping_action=MappingAction.MAP,
                )
            ]
        else:
            refs = ()
            association_state = "missing"
            annotations = []
            observations = [
                AnnotationObservation(
                    "image-1", image_rel, "yolo_bbox", "not_parsed", "missing", None
                )
            ]
            issues = [
                Issue(
                    "missing-ann",
                    "canonical",
                    "missing_annotation",
                    "warning",
                    image_rel,
                    "No annotation association supplied.",
                    image_id="image-1",
                )
            ]
            mapped = []

        image = ImageRecord(
            "image-1",
            "ds",
            image_rel,
            None,
            refs,
            association_state,
            100,
            80,
            "readable",
            self._sha256(image_path),
        )

        images_path = inputs / "images.parquet"
        annotations_path = inputs / "annotations.parquet"

        mapped_path = inputs / "mapped-annotations.parquet"
        write_records(mapped_path, mapped, Annotation)

        taxonomy_path = inputs / "taxonomy.yaml"
        taxonomy_path.write_text(
            "version: 1\nclasses:\n  0: car\n  1: pedestrian\n",
            encoding="utf-8",
        )

        records = {
            "candidates": ([], DuplicateCandidate),
            "groups": ([], DuplicateDecision),
            "review_items": ([], ReviewItem),
            "images": ([image], ImageRecord),
            "annotations": (annotations, Annotation),
            "observations": (observations, AnnotationObservation),
            "issues": (issues, Issue),
        }
        input_artifacts = {}

        for role, (rows, record_type) in records.items():
            path = inputs / f"{role}.parquet"
            write_records(path, rows, record_type)
            input_artifacts[role] = {
                "path": str(path),
                "sha256": self._sha256(path),
                "record_type": record_type.__name__,
                "schema_version": "1",
                "producer_ref": "test-prelabel-selection",
            }

        return {
            "base": base,
            "root": root,
            "derived": derived,
            "image_path": image_path,
            "label_path": label_path if with_original else None,
            "images_path": images_path,
            "annotations_path": annotations_path,
            "mapped_path": mapped_path,
            "taxonomy_path": taxonomy_path,
            "input_artifacts": input_artifacts,
        }

    def _write_correction_application(self, case, *, review_complete=True):
        application = case["derived"] / "correction-application"
        application.mkdir()
        base_annotations = list(read_records(case["mapped_path"], Annotation))
        effective_annotations = [
            replace(annotation, target_class="pedestrian")
            for annotation in base_annotations
        ]
        effective_path = application / "effective_annotations.parquet"
        write_records(effective_path, effective_annotations, Annotation)
        write_json(
            application / "application_manifest.json",
            {
                "schema": "correction-application",
                "schema_version": 1,
                "revision": "test-revision",
                "review_complete": review_complete,
                "source_root": str(case["root"].resolve()),
                "base_annotations_input_ref": {
                    "path": str(case["mapped_path"].resolve()),
                    "sha256": self._sha256(case["mapped_path"]),
                },
                "artifacts": {
                    "effective_annotations.parquet": {
                        "sha256": self._sha256(effective_path),
                        "records": len(effective_annotations),
                    }
                },
            },
        )
        return application

    def _write_prelabel_run(self, case, generated_annotations):
        run_id = "prelabel-test-run"
        request_sha256 = "a" * 64
        run_dir = case["base"] / "prelabel-run"
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True)

        outcomes_path = artifacts_dir / "outcomes.parquet"
        write_records(
            outcomes_path,
            [
                PrelabelImageOutcome(
                    run_id,
                    "image-1",
                    "ds",
                    "complete",
                    len(generated_annotations),
                )
            ],
            PrelabelImageOutcome,
        )

        labels_path = artifacts_dir / "labels.parquet"
        write_records(labels_path, generated_annotations, GeneratedAnnotation)

        issues_path = artifacts_dir / "issues.parquet"
        write_records(issues_path, [], Issue)

        outputs = {}
        for name, path in (
            ("labels", labels_path),
            ("outcomes", outcomes_path),
            ("issues", issues_path),
        ):
            record_count = {
                "labels": len(generated_annotations),
                "outcomes": 1,
                "issues": 0,
            }[name]
            outputs[name] = {
                "path": path.name,
                "sha256": self._sha256(path),
                "record_count": record_count,
            }

        run_record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "complete",
            "request_sha256": request_sha256,
            "inputs": {
                "images": {
                    "path": str(case["input_artifacts"]["images"]["path"]),
                    "sha256": case["input_artifacts"]["images"]["sha256"],
                },
                "annotations": {
                    "path": str(case["input_artifacts"]["annotations"]["path"]),
                    "sha256": case["input_artifacts"]["annotations"]["sha256"],
                },
                "taxonomy": {
                    "path": str(case["taxonomy_path"]),
                    "sha256": self._sha256(case["taxonomy_path"]),
                },
            },
            "selected_classes": {"ds": ["pedestrian"]},
        }

        run_path = artifacts_dir / "run.json"
        run_path.write_text(json.dumps(run_record), encoding="utf-8")

        marker = {
            "schema_version": 1,
            "run_id": run_id,
            "request_sha256": request_sha256,
            "run_sha256": self._sha256(run_path),
            "outputs": outputs,
        }
        (artifacts_dir / "complete.json").write_text(
            json.dumps(marker), encoding="utf-8"
        )
        return run_dir

    @staticmethod
    def _generated_annotation(*, bbox=(40.0, 20.0, 60.0, 60.0)):
        return GeneratedAnnotation(
            "prelabel-ann",
            "image-1",
            "ds",
            "pedestrian",
            bbox,
            0.92,
            "prelabel-test-run",
        )

    def _select(self, case, prelabel_run, name):
        return select_export_images(
            case["root"],
            case["input_artifacts"],
            case["mapped_path"],
            case["taxonomy_path"],
            case["derived"] / name,
            prelabel_run=prelabel_run,
        )

    def test_valid_prediction_reaches_effective_annotations_and_yolo_export(self):
        case = self.case
        prelabel_run = self._write_prelabel_run(
            case, [self._generated_annotation()]
        )
        original_hashes = {
            case["annotations_path"]: self._sha256(case["annotations_path"]),
            case["mapped_path"]: self._sha256(case["mapped_path"]),
            case["label_path"]: self._sha256(case["label_path"]),
        }

        selection_path = self._select(case, prelabel_run, "selection")
        effective_path = selection_path.parent / "annotations_effective.parquet"
        effective = list(read_records(effective_path, Annotation))

        self.assertEqual(
            {row.annotation_id for row in effective},
            {"source-ann", "prelabel-ann"},
        )

        assignments_dir = case["derived"] / "splits"
        assignments_dir.mkdir()
        assignment_path = assignments_dir / "assignments.parquet"
        from preprocessing.contracts import SplitAssignment

        write_records(
            assignment_path,
            [SplitAssignment("image-1", "train")],
            SplitAssignment,
        )
        export_yolo(
            case["root"],
            selection_path,
            assignment_path,
            {
                "seed": 1,
                "train_fraction": 1.0,
                "val_fraction": 0.0,
                "test_fraction": 0.0,
            },
            {
                "algorithm": "test",
                "version": "1",
                "ordering": "single image",
                "rounding": "not applicable",
            },
            case["derived"] / "yolo",
            copy_images=True,
        )

        exported_lines = (
            (case["derived"] / "yolo" / "labels" / "image-1.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        self.assertEqual(len(exported_lines), 2)
        self.assertTrue(any(line.startswith("1 ") for line in exported_lines))

        for path, digest in original_hashes.items():
            self.assertEqual(self._sha256(path), digest)

        saved_generated = list(
            read_records(
                prelabel_run / "artifacts" / "labels.parquet",
                GeneratedAnnotation,
            )
        )
        self.assertEqual(saved_generated[0].confidence, 0.92)
        self.assertEqual(saved_generated[0].origin, "prelabel")
        self.assertEqual(saved_generated[0].run_id, "prelabel-test-run")

    def test_rejects_prelabel_run_without_completion_marker(self):
        prelabel_run = self._write_prelabel_run(
            self.case, [self._generated_annotation()]
        )
        (prelabel_run / "artifacts" / "complete.json").unlink()

        with self.assertRaisesRegex(ValueError, "completion marker"):
            self._select(self.case, prelabel_run, "selection-incomplete")

    def test_provisional_pipeline_exports_prelabel_run(self):
        case = self.case
        prelabel_run = self._write_prelabel_run(
            case, [self._generated_annotation()]
        )
        output = case["derived"] / "provisional"

        run_provisional_pipeline(
            case["root"],
            case["input_artifacts"],
            case["mapped_path"],
            case["taxonomy_path"],
            output,
            seed=1,
            train_fraction=1.0,
            val_fraction=0.0,
            test_fraction=0.0,
            copy_images=True,
            prelabel_run=prelabel_run,
        )

        selection_path = output / "01_selection" / "selection.json"
        effective = list(
            read_records(
                selection_path.parent / "annotations_effective.parquet",
                Annotation,
            )
        )
        exported_label = output / "03_yolo" / "labels" / "image-1.txt"

        self.assertIn("prelabel-ann", {row.annotation_id for row in effective})
        self.assertTrue(exported_label.is_file())
        self.assertTrue(
            any(
                line.startswith("1 ")
                for line in exported_label.read_text(encoding="utf-8").splitlines()
            )
        )

    def test_provisional_pipeline_uses_completed_correction_application(self):
        case = self.case
        correction_application = self._write_correction_application(case)
        output = case["derived"] / "corrected-provisional"

        run = run_provisional_pipeline(
            case["root"],
            case["input_artifacts"],
            case["mapped_path"],
            case["taxonomy_path"],
            output,
            seed=1,
            train_fraction=1.0,
            val_fraction=0.0,
            test_fraction=0.0,
            copy_images=True,
            correction_application=correction_application,
        )

        selection_path = output / "01_selection" / "selection.json"
        effective = list(
            read_records(
                selection_path.parent / "annotations_effective.parquet",
                Annotation,
            )
        )
        self.assertEqual(effective[0].target_class, "pedestrian")
        self.assertEqual(
            run["correction_application_ref"]["revision"],
            "test-revision",
        )
        self.assertNotIn("motorcycle_correction", run["deferred_stages"])

    def test_provisional_pipeline_rejects_incomplete_correction_review(self):
        case = self.case
        correction_application = self._write_correction_application(
            case,
            review_complete=False,
        )

        with self.assertRaisesRegex(ValueError, "review is incomplete"):
            run_provisional_pipeline(
                case["root"],
                case["input_artifacts"],
                case["mapped_path"],
                case["taxonomy_path"],
                case["derived"] / "incomplete-correction-provisional",
                seed=1,
                train_fraction=1.0,
                val_fraction=0.0,
                test_fraction=0.0,
                correction_application=correction_application,
            )

    def test_provisional_pipeline_rejects_correction_for_different_base(self):
        case = self.case
        correction_application = self._write_correction_application(case)
        case["mapped_path"].write_bytes(b"changed")

        with self.assertRaisesRegex(ValueError, "does not match mapped annotations"):
            run_provisional_pipeline(
                case["root"],
                case["input_artifacts"],
                case["mapped_path"],
                case["taxonomy_path"],
                case["derived"] / "stale-correction-provisional",
                seed=1,
                train_fraction=1.0,
                val_fraction=0.0,
                test_fraction=0.0,
                correction_application=correction_application,
            )

    def test_rejects_generated_box_outside_original_image_dimensions(self):
        generated = self._generated_annotation(bbox=(90.0, 10.0, 120.0, 40.0))
        prelabel_run = self._write_prelabel_run(self.case, [generated])

        with self.assertRaisesRegex(ValueError, "Invalid generated annotation"):
            self._select(self.case, prelabel_run, "selection-invalid-box")

    def test_zero_detections_without_original_positives_remain_blocked(self):
        case = self._make_case("no-original-labels", with_original=False)
        prelabel_run = self._write_prelabel_run(case, [])

        selection_path = self._select(case, prelabel_run, "selection-zero-detections")
        decisions = list(
            read_records(
                selection_path.parent / "image_decisions.parquet",
                ImageDecision,
            )
        )
        effective = list(
            read_records(
                selection_path.parent / "annotations_effective.parquet",
                Annotation,
            )
        )

        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].action, "hold")
        self.assertIn("no_annotations_not_a_verified_negative", decisions[0].reason)
        self.assertEqual(effective, [])
        self.assertNotEqual(decisions[0].action, "negative")


if __name__ == "__main__":
    unittest.main()