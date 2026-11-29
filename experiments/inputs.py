import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml
from PIL import Image

from .contracts import BaselineConfig, ExportImage, GroundTruth, Prediction, RunRecord, validate_box


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    def unique_fields(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value

        return result

    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=unique_fields,
        parse_constant=invalid_constant,
    )


def _class_ids(values):
    if not isinstance(values, dict):
        raise ValueError("Class definitions must be a mapping")

    result = {}

    for key, value in values.items():
        if type(key) is not int and not (isinstance(key, str) and key.isdecimal()):
            raise ValueError("Class keys must be nonnegative integer IDs")
        class_id = int(key)
        if class_id < 0 or class_id in result:
            raise ValueError("Duplicate or negative class ID")
        result[class_id] = value

    return result


def load_config(path):
    path = Path(path).resolve(strict=True)
    values = read_json(path)

    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")

    values["checkpoint_classes"] = _class_ids(values.get("checkpoint_classes"))
    values["class_mapping"] = _class_ids(values.get("class_mapping"))
    config = BaselineConfig(**values)
    paths = {}

    for name in ("export_dir", "checkpoint"):
        candidate = Path(getattr(config, name))
        paths[name] = str((path.parent / candidate).resolve(strict=True))

    return replace(config, **paths)


def _local_file(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("Export paths must be nonempty relative paths")
    if ".." in Path(value).parts:
        raise ValueError("Export paths must stay inside the export directory")

    path = root / value

    if not path.is_file():
        raise ValueError(f"Missing exported file: {path}")

    return path


@dataclass(frozen=True)
class CompletedExport:
    root: str
    export_sha256: str
    classes: dict[int, str]
    images: tuple[ExportImage, ...]
    metadata: dict


def read_export(directory):
    root = Path(directory).resolve(strict=True)
    metadata = read_json(root / "export.json")

    if (
        not isinstance(metadata, dict)
        or type(metadata.get("schema_version")) is not int
        or metadata.get("schema_version") != 1
        or metadata.get("producer") != "yolo-export-v1"
        or metadata.get("provisional") is not True
    ):
        raise ValueError("Expected a completed version-1 provisional YOLO export")

    outputs = metadata.get("outputs", {})

    for name in ("data.yaml", "image_map.json", "train.txt", "val.txt", "test.txt"):
        path = _local_file(root, name)
        expected = outputs.get(name, {})
        if digest(path) != expected.get("sha256") or path.stat().st_size != expected.get(
            "size_bytes"
        ):
            raise ValueError(f"Export artifact differs from completion report: {name}")

    classes = _class_ids(metadata.get("classes"))

    if not classes or set(classes) != set(range(len(classes))):
        raise ValueError("Export class IDs must be contiguous from zero")
    if any(not isinstance(name, str) or not name.strip() for name in classes.values()):
        raise ValueError("Export class names must be nonempty")
    if len(set(classes.values())) != len(classes):
        raise ValueError("Export class names must be unique")

    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    expected_data = {
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "nc": len(classes),
        "names": [classes[index] for index in range(len(classes))],
    }

    if data != expected_data:
        raise ValueError("data.yaml disagrees with the completed export")

    listed = {}

    for split in ("train", "val", "test"):
        rows = (root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        if len(rows) != metadata.get("split_counts", {}).get(split):
            raise ValueError(f"Split count mismatch: {split}")

        for row in rows:
            path = _local_file(root, row)
            # Keep lexical paths because exported images may be links to raw data.
            relative = path.relative_to(root).as_posix()
            if relative in listed:
                raise ValueError("Image occurs in multiple split entries")
            listed[relative] = split

    identity_map = read_json(root / "image_map.json")

    if not isinstance(identity_map, list) or len(identity_map) != len(listed):
        raise ValueError("Image map must cover split lists exactly")

    images = []
    image_ids = set()
    image_paths = set()
    label_paths = set()

    for row in identity_map:
        image_path = _local_file(root, row["export_image"])
        label_path = _local_file(root, row["export_label"])
        relative = image_path.relative_to(root).as_posix()
        label_relative = label_path.relative_to(root).as_posix()
        image_id = row["image_id"]

        if (
            not isinstance(image_id, str)
            or not image_id.strip()
            or image_id in image_ids
            or relative in image_paths
            or label_relative in label_paths
            or row["split"] != listed.get(relative)
            or image_path.parent != root / "images"
            or label_path.parent != root / "labels"
        ):
            raise ValueError("Inconsistent image identity, paths or partition")
        if digest(image_path) != row["sha256"]:
            raise ValueError(f"Image digest mismatch: {image_id}")
        if not isinstance(row.get("dataset_id"), str) or not row["dataset_id"].strip():
            raise ValueError("Image must retain dataset identity")
        if not isinstance(row.get("source_path"), str) or not row["source_path"].strip():
            raise ValueError("Image must retain source identity")

        with Image.open(image_path) as opened:
            width, height = opened.size

            if opened.format == "TIFF":
                tags = opened.getexif()
                width, height = tags.get(256), tags.get(257)

        ground_truth = []

        for index, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label row: {label_path}:{index + 1}")
            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            if any(not math.isfinite(value) for value in (cx, cy, bw, bh)):
                raise ValueError("Nonfinite YOLO geometry")
            box = (
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            )
            # The exporter permits pixel-level round-trip error up to 1e-6.
            if (
                any(value < -1e-6 for value in box[:2])
                or box[2] > width + 1e-6
                or box[3] > height + 1e-6
            ):
                raise ValueError("Ground truth lies outside original image")
            box = (max(0.0, box[0]), max(0.0, box[1]), min(width, box[2]), min(height, box[3]))
            validate_box(box, width, height)
            if class_id not in classes:
                raise ValueError("Unknown exported class ID")
            ground_truth.append(GroundTruth(index, class_id, box))

        if not ground_truth:
            raise ValueError("Unexpected empty annotation in positive-only export")

        images.append(
            ExportImage(
                image_id,
                row["dataset_id"],
                row["source_path"],
                row["original_split"],
                row["split"],
                str(image_path),
                str(label_path),
                row["sha256"],
                width,
                height,
                tuple(ground_truth),
            )
        )
        image_ids.add(image_id)
        image_paths.add(relative)
        label_paths.add(label_relative)

    if image_paths != set(listed) or len(images) != metadata.get("image_count"):
        raise ValueError("Export coverage/count mismatch")
    if sum(len(image.ground_truth) for image in images) != metadata.get("annotation_count"):
        raise ValueError("Export annotation count mismatch")

    for directory_name in ("images", "labels"):
        paths = sorted((root / directory_name).iterdir())
        expected = outputs.get(directory_name, {})
        actual_digest = hashlib.sha256(
            "\n".join(f"{path.name}:{digest(path)}" for path in paths).encode()
        ).hexdigest()
        if len(paths) != expected.get("file_count") or actual_digest != expected.get("sha256"):
            raise ValueError(f"Export directory differs from completion report: {directory_name}")

    return CompletedExport(
        str(root), digest(root / "export.json"), classes, tuple(images), metadata
    )


def validate_inputs(config):
    if not isinstance(config, BaselineConfig):
        raise ValueError("Expected a BaselineConfig")
    checkpoint = Path(config.checkpoint)

    if not checkpoint.is_file() or digest(checkpoint) != config.checkpoint_sha256:
        raise ValueError("Checkpoint missing or SHA-256 mismatch")

    export = read_export(config.export_dir)

    if any(
        target is not None and target not in export.classes
        for target in config.class_mapping.values()
    ):
        raise ValueError("Class mapping refers to an unknown export class")
    if not any(target is not None for target in config.class_mapping.values()):
        raise ValueError("At least one checkpoint class must map to a target")
    if any(not any(image.split == split for image in export.images) for split in ("val", "test")):
        raise ValueError("Baseline requires nonempty saved val and test partitions")

    return export


def validate_predictions(predictions, export, config, split):
    if split not in ("val", "test"):
        raise ValueError("Predictions must be validated for val or test")
    images = {image.image_id: image for image in export.images}
    identities = set()

    for prediction in predictions:
        if not isinstance(prediction, Prediction):
            raise ValueError("Expected Prediction rows")
        image = images.get(prediction.image_id)
        if image is None or image.split != split or prediction.split != split:
            raise ValueError("Prediction image/partition disagrees with export")
        if prediction.prediction_id in identities:
            raise ValueError("Duplicate prediction ID")
        if prediction.source_class_id not in config.class_mapping:
            raise ValueError("Unknown checkpoint class")
        if prediction.target_class_id != config.class_mapping[prediction.source_class_id]:
            raise ValueError("Prediction target disagrees with saved mapping")
        if prediction.confidence < config.confidence_floor:
            raise ValueError("Prediction falls below recorded confidence floor")
        validate_box(prediction.bbox_xyxy, image.width, image.height)
        identities.add(prediction.prediction_id)


def prepare_run(config, run_id, code_ref, environment):
    export = validate_inputs(config)
    record = RunRecord(
        run_id=run_id,
        code_ref=code_ref,
        export_sha256=export.export_sha256,
        checkpoint_sha256=config.checkpoint_sha256,
        configuration=asdict(config),
        environment=environment,
    )

    return record, export
