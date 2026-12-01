import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.contracts import (
    GeneratedAnnotation,
    ImageRecord,
    Issue,
    PrelabelImageOutcome,
)
from preprocessing.prelabel import admit_prediction
from preprocessing.storage import read_records, write_records


class PrelabelStorageTests(unittest.TestCase):
    def setUp(self):
        self.image = ImageRecord(
            "image-1",
            "dataset-1",
            "images/1.png",
            None,
            (),
            "associated",
            100,
            80,
            "readable",
            "a" * 64,
        )
        self.outcome = PrelabelImageOutcome(
            "run-1",
            "image-1",
            "dataset-1",
            "complete",
            1,
        )

    def test_generated_annotation_and_outcome_round_trip(self):
        annotation, finding = admit_prediction(
            self.image,
            annotation_id="generated-1",
            target_class="car",
            bbox_xyxy=(10.0, 12.0, 40.0, 50.0),
            confidence=0.93,
            run_id="run-1",
        )
        self.assertIsNone(finding)
        self.assertIsNotNone(annotation)

        with tempfile.TemporaryDirectory() as directory:
            labels_path = Path(directory) / "generated.parquet"
            outcomes_path = Path(directory) / "outcomes.parquet"

            write_records(labels_path, [annotation], GeneratedAnnotation)
            write_records(outcomes_path, [self.outcome], PrelabelImageOutcome)

            self.assertEqual(list(read_records(labels_path, GeneratedAnnotation)), [annotation])
            self.assertEqual(
                list(read_records(outcomes_path, PrelabelImageOutcome)),
                [self.outcome],
            )

    def test_empty_tables_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            labels_path = Path(directory) / "generated.parquet"
            outcomes_path = Path(directory) / "outcomes.parquet"

            write_records(labels_path, [], GeneratedAnnotation)
            write_records(outcomes_path, [], PrelabelImageOutcome)

            self.assertEqual(list(read_records(labels_path, GeneratedAnnotation)), [])
            self.assertEqual(list(read_records(outcomes_path, PrelabelImageOutcome)), [])

    def test_invalid_box_is_an_issue_not_an_accepted_annotation(self):
        annotation, finding = admit_prediction(
            self.image,
            annotation_id="invalid-1",
            target_class="car",
            bbox_xyxy=(10.0, 12.0, 101.0, 50.0),
            confidence=0.93,
            run_id="run-1",
        )

        self.assertIsNone(annotation)
        self.assertIsNotNone(finding)
        self.assertEqual(finding.code, "invalid_generated_geometry")
        self.assertEqual(finding.source_text, repr((10.0, 12.0, 101.0, 50.0)))

        with tempfile.TemporaryDirectory() as directory:
            labels_path = Path(directory) / "generated.parquet"
            issues_path = Path(directory) / "issues.parquet"

            write_records(labels_path, [], GeneratedAnnotation)
            write_records(issues_path, [finding], Issue)

            self.assertEqual(list(read_records(labels_path, GeneratedAnnotation)), [])
            self.assertEqual(list(read_records(issues_path, Issue)), [finding])

    def test_invalid_status_and_confidence_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported prelabel image status"):
            PrelabelImageOutcome(
                "run-1",
                "image-1",
                "dataset-1",
                "unknown",
                0,
            )

        with self.assertRaisesRegex(ValueError, "confidence"):
            GeneratedAnnotation(
                "generated-1",
                "image-1",
                "dataset-1",
                "car",
                (10.0, 12.0, 40.0, 50.0),
                float("nan"),
                "run-1",
            )

    def test_reader_rejects_unknown_persisted_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "outcomes.parquet"
            write_records(path, [self.outcome], PrelabelImageOutcome)

            table = pq.read_table(path)
            status_index = table.schema.get_field_index("status")
            status_field = table.schema.field(status_index)
            malformed = table.set_column(
                status_index,
                status_field,
                pa.array(["unknown"], type=pa.string()),
            )
            pq.write_table(malformed, path)

            with self.assertRaisesRegex(ValueError, "prelabel_status"):
                list(read_records(path, PrelabelImageOutcome))


if __name__ == "__main__":
    unittest.main()