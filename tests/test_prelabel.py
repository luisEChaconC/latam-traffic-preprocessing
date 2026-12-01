import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from preprocessing.contracts import (
    ClassRule,
    DatasetSpec,
    ImageRecord,
    MappingAction,
)
from preprocessing.prelabel import (
    PrelabelInferenceSettings,
    plan_dataset_prelabel,
    predict_batch,
)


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
    def __init__(self, rows, shape=(80, 100)):
        self.orig_shape = shape
        self.boxes = None if rows is None else _FakeBoxes(rows)


class _FakeModel:
    names = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
    }

    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.results


class PrelabelInferenceTests(unittest.TestCase):
    def setUp(self):
        self.taxonomy = {
            0: "pedestrian",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
        }
        self.model_names = dict(_FakeModel.names)
        self.model_mapping = {
            0: "pedestrian",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
        }
        self.spec = DatasetSpec(
            "dataset-1",
            "dataset-1",
            "images",
            "labels",
            {"0": "car", "1": "motorcycle"},
        )
        self.rules = [
            ClassRule("dataset-1", "0", MappingAction.MAP, "car", "approved"),
            ClassRule(
                "dataset-1",
                "1",
                MappingAction.MAP,
                "motorcycle",
                "approved",
            ),
        ]

    def plan(self, *, joint_box_targets=frozenset()):
        return plan_dataset_prelabel(
            self.spec,
            [],
            self.rules,
            self.taxonomy,
            self.model_names,
            self.model_mapping,
            joint_box_targets=joint_box_targets,
        )

    def test_selects_missing_classes_from_declared_mappings(self):
        plan = self.plan(joint_box_targets=frozenset({"bicycle"}))

        self.assertIsNotNone(plan)
        self.assertEqual(plan.missing_classes, ("pedestrian", "bicycle"))
        self.assertEqual(plan.model_class_ids, (0, 1))

    def test_fully_covered_dataset_is_skipped_before_model_mapping(self):
        covered_spec = DatasetSpec(
            "dataset-1",
            "dataset-1",
            "images",
            "labels",
            {str(index): name for index, name in self.taxonomy.items()},
        )
        covered_rules = [
            ClassRule(
                "dataset-1",
                str(index),
                MappingAction.MAP,
                name,
                "approved",
            )
            for index, name in self.taxonomy.items()
        ]

        plan = plan_dataset_prelabel(
            covered_spec,
            [],
            covered_rules,
            self.taxonomy,
            {},
            {},
        )

        self.assertIsNone(plan)

    def test_missing_model_output_blocks_dataset_before_inference(self):
        mapping = {
            0: None,
            1: "bicycle",
            2: "car",
            3: "motorcycle",
        }

        with self.assertRaisesRegex(ValueError, "no explicitly mapped output"):
            plan_dataset_prelabel(
                self.spec,
                [],
                self.rules,
                self.taxonomy,
                self.model_names,
                mapping,
                joint_box_targets=frozenset({"bicycle"}),
            )

    def test_bicycle_requires_explicit_joint_box_compatibility(self):
        with self.assertRaisesRegex(ValueError, "joint bicycle-and-cyclist"):
            self.plan()

    def test_inference_uses_configured_batch_and_only_missing_model_classes(self):
        settings = PrelabelInferenceSettings()
        self.assertEqual(settings.imgsz, 1280)
        self.assertEqual(settings.confidence, 0.50)
        self.assertEqual(settings.nms_iou, 0.50)
        self.assertEqual(settings.batch_size, 16)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images"
            image_dir.mkdir()
            images = []

            for image_id in ("image-1", "image-2"):
                path = image_dir / f"{image_id}.png"
                Image.new("RGB", (100, 80)).save(path)
                images.append(
                    ImageRecord(
                        image_id,
                        "dataset-1",
                        f"images/{image_id}.png",
                        None,
                        (),
                        "associated",
                        100,
                        80,
                        "readable",
                        hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )

            plan = plan_dataset_prelabel(
                self.spec,
                images,
                self.rules,
                self.taxonomy,
                self.model_names,
                self.model_mapping,
                joint_box_targets=frozenset({"bicycle"}),
            )
            model = _FakeModel(
                [
                    _FakeResult(
                        [
                            [10.0, 12.0, 30.0, 40.0, 0.91, 0.0],
                            [5.0, 8.0, 50.0, 60.0, 0.85, 1.0],
                        ]
                    ),
                    _FakeResult(None),
                ]
            )

            results = predict_batch(
                model,
                root,
                plan,
                images,
                run_id="run-1",
                settings=settings,
            )

        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]["classes"], [0, 1])
        self.assertEqual(model.calls[0]["batch"], 16)
        self.assertEqual(model.calls[0]["imgsz"], 1280)
        self.assertEqual(model.calls[0]["conf"], 0.50)
        self.assertEqual(model.calls[0]["iou"], 0.50)
        self.assertEqual(len(results[0].annotations), 2)
        self.assertEqual(
            {row.target_class for row in results[0].annotations},
            {"pedestrian", "bicycle"},
        )
        self.assertEqual(results[1].annotations, ())


if __name__ == "__main__":
    unittest.main()