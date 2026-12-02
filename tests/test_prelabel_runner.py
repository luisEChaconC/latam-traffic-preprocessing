import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from preprocessing.contracts import (
    Annotation,
    ImageRecord,
    PrelabelImageOutcome,
)
from preprocessing.runner import run_prelabel
from preprocessing.storage import read_records, write_records


class _FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


class _FakeBoxes:
    def __init__(self, rows):
        self.data = _FakeTensor(rows)


class _FakeResult:
    def __init__(self, shape, rows):
        self.orig_shape = shape
        self.boxes = _FakeBoxes(rows)


class _FakeModel:
    names = {0: "person", 1: "car"}

    def __init__(self, failing_names=()):
        self.failing_names = set(failing_names)
        self.calls = []

    def predict(self, *, source, **kwargs):
        self.calls.append(list(source))
        results = []
        for path in source:
            name = Path(path).name
            shape = (79, 100) if name in self.failing_names else (80, 100)
            results.append(_FakeResult(shape, [[10.0, 10.0, 30.0, 40.0, 0.9, 0.0]]))
        return results


class PrelabelRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root = base / "raw"
        self.input_dir = base / "inputs"
        self.run_parent = base / "runs"
        self.dataset_images = self.root / "ds" / "images"
        self.dataset_images.mkdir(parents=True)
        self.input_dir.mkdir()
        self.run_parent.mkdir()

        self.sources = self.input_dir / "sources.yaml"
        self.sources.write_text(
            "version: 1\ndatasets:\n"
            "  - dataset_id: ds\n"
            "    root: ds\n"
            "    images_dir: images\n"
            "    labels_dir: labels\n"
            "    classes:\n"
            '      "0": car\n',
            encoding="utf-8",
        )
        self.mapping_rules = self.input_dir / "mapping-rules.yaml"
        self.mapping_rules.write_text(
            "version: 1\ndatasets:\n"
            "  ds:\n"
            "    classes:\n"
            '      "0":\n'
            "        original_name: car\n"
            "        action: map\n"
            "        target_class: car\n",
            encoding="utf-8",
        )
        self.taxonomy = self.input_dir / "taxonomy.yaml"
        self.taxonomy.write_text(
            "version: 1\nclasses:\n  0: car\n  1: pedestrian\n",
            encoding="utf-8",
        )
        self.model_mapping = self.input_dir / "model-mapping.json"
        self.model_mapping.write_text(
            json.dumps(
                {
                    "version": 1,
                    "classes": {"0": "pedestrian", "1": "car"},
                    "joint_box_targets": [],
                }
            ),
            encoding="utf-8",
        )
        self.checkpoint = self.input_dir / "yolo26s.pt"
        self.checkpoint.write_bytes(b"synthetic-checkpoint-for-mocked-test")

        self.images_path = self.input_dir / "images.parquet"
        image_records = []
        for name in ("i1.png", "i2.png"):
            image_path = self.dataset_images / name
            Image.new("RGB", (100, 80)).save(image_path)
            image_records.append(
                ImageRecord(
                    name,
                    "ds",
                    f"ds/images/{name}",
                    None,
                    (),
                    "missing",
                    100,
                    80,
                    "readable",
                    hashlib.sha256(image_path.read_bytes()).hexdigest(),
                )
            )
        write_records(self.images_path, image_records, ImageRecord)

        self.annotations_path = self.input_dir / "annotations.parquet"
        write_records(self.annotations_path, [], Annotation)
        self.output = self.run_parent / "prelabel-run"

    def run_with(self, model, *, resume=False, confidence=0.50):
        with patch("preprocessing.runner.load_yolo26s", return_value=model):
            return run_prelabel(
                self.root,
                self.sources,
                self.images_path,
                self.annotations_path,
                self.taxonomy,
                self.mapping_rules,
                self.model_mapping,
                self.checkpoint,
                self.output,
                resume=resume,
                confidence=confidence,
                limit_per_dataset=2,
            )

    def latest_outcomes(self):
        rows = {}
        for path in (self.output / "checkpoints").glob("*/attempt-*"):
            outcomes = list(read_records(path / "outcome.parquet", PrelabelImageOutcome))
            rows[outcomes[0].image_id] = outcomes[0]
        return rows

    def test_resume_retries_failed_image_and_publishes_completion_marker(self):
        first = self.run_with(_FakeModel({"i2.png"}))
        self.assertEqual(first["state"], "incomplete")
        self.assertFalse((self.output / "artifacts" / "complete.json").exists())
        self.assertEqual(
            {key: value.status for key, value in self.latest_outcomes().items()},
            {"i1.png": "complete", "i2.png": "failed"},
        )

        with self.assertRaisesRegex(ValueError, "inputs or options changed"):
            self.run_with(_FakeModel(), resume=True, confidence=0.4)

        resumed_model = _FakeModel()
        completed = self.run_with(resumed_model, resume=True)
        self.assertEqual(completed["status"], "complete")
        self.assertTrue((self.output / "artifacts" / "complete.json").is_file())
        self.assertEqual(len(resumed_model.calls), 1)
        self.assertEqual([Path(path).name for path in resumed_model.calls[0]], ["i2.png"])

        outcomes = list(
            read_records(
                self.output / "artifacts" / "outcomes.parquet",
                PrelabelImageOutcome,
            )
        )
        self.assertEqual({row.status for row in outcomes}, {"complete"})
        self.assertEqual(
            {row.image_id: row.generated_label_count for row in outcomes},
            {"i1.png": 1, "i2.png": 1},
        )


if __name__ == "__main__":
    unittest.main()