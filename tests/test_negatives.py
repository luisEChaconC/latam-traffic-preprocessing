import tempfile
import unittest
from pathlib import Path

from preprocessing.contracts import (
    Annotation,
    AnnotationObservation,
    ImageAssessment,
    ImageAssessmentDecision,
    ImageRecord,
    MappingAction,
)
from preprocessing.negatives import assess_images
from preprocessing.storage import read_records, write_records


class AssessImagesTests(unittest.TestCase):
    def setUp(self):
        self.image = ImageRecord(
            "image-1",
            "dataset",
            "images/1.jpg",
            None,
            ("labels/1.txt",),
            "associated",
            100,
            100,
            "readable",
            "a" * 64,
        )
        self.annotation = Annotation(
            "annotation-1",
            "image-1",
            "labels/1.txt#line=1",
            "0",
            "car",
            (10.0, 10.0, 30.0, 30.0),
            "car",
            MappingAction.MAP,
        )
        self.observation = AnnotationObservation(
            "image-1", "labels/1.txt", "yolo_bbox", "parsed", "nonempty", 1
        )

    def decide(self, assessment):
        return ImageAssessmentDecision(
            "decision-1",
            "image-1",
            assessment,
            "reviewer",
            "review/evidence.json#image-1",
            "annotations-v1",
            "taxonomy-v1",
            "Reviewed image and annotation completeness.",
        )

    def assess(self, annotations=(), observations=(), decisions=()):
        return assess_images(
            [self.image],
            list(annotations),
            list(observations),
            list(decisions),
            base_annotations_ref="annotations-v1",
            taxonomy_ref="taxonomy-v1",
            target_classes={"car", "pedestrian"},
        )

    def test_missing_annotation_file_defaults_to_unknown(self):
        image = ImageRecord(
            "image-1",
            "dataset",
            "images/1.jpg",
            None,
            (),
            "missing",
            100,
            100,
            "readable",
            "a" * 64,
        )
        assessments, reviews = assess_images(
            [image],
            [],
            [],
            [],
            base_annotations_ref="annotations-v1",
            taxonomy_ref="taxonomy-v1",
            target_classes={"car"},
        )
        self.assertEqual(assessments[0].assessment, "unknown")
        self.assertIsNone(assessments[0].decision_ref)
        self.assertEqual(len(reviews), 1)

    def test_empty_label_file_does_not_prove_negative(self):
        empty = AnnotationObservation(
            "image-1", "labels/1.txt", "yolo_bbox", "parsed", "empty", 0
        )
        assessments, reviews = self.assess(observations=[empty])
        self.assertEqual(assessments[0].assessment, "unknown")
        self.assertEqual(reviews[0].kind, "image_assessment")

    def test_explicit_verified_negative_is_accepted_without_target_boxes(self):
        empty = AnnotationObservation(
            "image-1", "labels/1.txt", "yolo_bbox", "parsed", "empty", 0
        )
        assessments, reviews = self.assess(
            observations=[empty],
            decisions=[self.decide("verified_negative")],
        )
        self.assertEqual(assessments[0].assessment, "verified_negative")
        self.assertEqual(assessments[0].decision_ref, "decision-1")
        self.assertEqual(reviews, [])

    def test_verified_negative_conflicts_with_mapped_target_annotation(self):
        with self.assertRaisesRegex(ValueError, "cannot be verified negative"):
            self.assess(
                annotations=[self.annotation],
                observations=[self.observation],
                decisions=[self.decide("verified_negative")],
            )

    def test_missing_annotation_decision_creates_review_item(self):
        assessments, reviews = self.assess(decisions=[self.decide("missing_annotation")])
        self.assertEqual(assessments[0].assessment, "missing_annotation")
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0].annotation_ids, ())

    def test_complete_positive_requires_consistent_parsed_labels(self):
        with self.assertRaisesRegex(ValueError, "complete, consistent label parse"):
            self.assess(
                annotations=[self.annotation],
                observations=[],
                decisions=[self.decide("complete_positive")],
            )

        assessments, reviews = self.assess(
            annotations=[self.annotation],
            observations=[self.observation],
            decisions=[self.decide("complete_positive")],
        )
        self.assertEqual(assessments[0].assessment, "complete_positive")
        self.assertEqual(reviews, [])

    def test_decisions_are_persistable_as_typed_parquet(self):
        decision = self.decide("verified_negative")
        with tempfile.TemporaryDirectory() as directory:
            decision_path = Path(directory) / "decisions.parquet"
            write_records(decision_path, [decision], ImageAssessmentDecision)
            self.assertEqual(
                list(read_records(decision_path, ImageAssessmentDecision)), [decision]
            )

            assessment = ImageAssessment(
                "image-1",
                "annotations-v1",
                "taxonomy-v1",
                "unknown",
                "annotations-v1",
                None,
            )
            assessment_path = Path(directory) / "assessments.parquet"
            write_records(assessment_path, [assessment], ImageAssessment)
            self.assertEqual(list(read_records(assessment_path, ImageAssessment)), [assessment])


if __name__ == "__main__":
    unittest.main()
