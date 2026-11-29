import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from .contracts import BaselineConfig, ExportImage, GroundTruth, Prediction, validate_box
from .evaluation import _evaluate, code_identity
from .inference import _write_capture, capture_partition_images
from .inputs import CompletedExport, digest, load_config, read_json, validate_predictions
from .metrics import METRICS_PROTOCOL, DetectionMetrics
from .scientific_release import read_development_fold


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def _class_ids(values):
    if not isinstance(values, dict):
        raise ValueError("Scientific export classes must be a mapping")

    result = {}

    for key, value in values.items():
        if not isinstance(key, str) or not key.isdecimal():
            raise ValueError("Scientific export class IDs must be numeric strings")
        class_id = int(key)
        if class_id in result or not isinstance(value, str) or not value.strip():
            raise ValueError("Scientific export classes must be unique and named")
        result[class_id] = value

    if not result or set(result) != set(range(len(result))):
        raise ValueError("Scientific export class IDs must be contiguous from zero")

    return result


def _mapping_ids(values):
    if not isinstance(values, dict):
        raise ValueError("Checkpoint class mapping must be a mapping")

    result = {}

    for key, value in values.items():
        if not isinstance(key, str) or not key.isdecimal():
            raise ValueError("Checkpoint class mapping IDs must be numeric strings")
        class_id = int(key)

        if class_id in result or (value is not None and type(value) is not int):
            raise ValueError("Checkpoint class mapping contains invalid IDs")

        result[class_id] = value

    return result


def _validation_export(config, release_path, release_sha256, fold):
    release_path = Path(release_path).resolve(strict=True)
    release_root = release_path.parent
    release = read_json(release_path)
    export_reference = release["dataset_export_ref"]
    export_path = (release_root / export_reference["path"]).resolve(strict=True)
    export_root = export_path.parent
    export_metadata = read_json(export_path)
    classes = _class_ids(export_metadata.get("classes"))

    if Path(config.export_dir).resolve(strict=True) != export_root:
        raise ValueError("Configuration export_dir must point to the pinned scientific payload")
    if digest(export_path) != export_reference["sha256"]:
        raise ValueError("Scientific dataset export digest disagrees with release")
    if any(
        target is not None and target not in classes for target in config.class_mapping.values()
    ) or not any(target is not None for target in config.class_mapping.values()):
        raise ValueError("Checkpoint class mapping disagrees with scientific export")

    checkpoint = Path(config.checkpoint)

    if not checkpoint.is_file() or digest(checkpoint) != config.checkpoint_sha256:
        raise ValueError("Checkpoint missing or SHA-256 mismatch")
    if config.architecture != "yolov8s":
        raise ValueError("Scientific reference evaluation currently requires YOLOv8s")

    identity_rows = read_json(export_root / "image_map.json")

    if not isinstance(identity_rows, list):
        raise ValueError("Scientific image map must be a list")

    identities = {row.get("image_id"): row for row in identity_rows}

    if len(identities) != len(identity_rows):
        raise ValueError("Scientific image map contains duplicate IDs")

    images = []

    for scientific_image in sorted(fold.validation, key=lambda row: row.image_id):
        row = identities.get(scientific_image.image_id)

        if row is None:
            raise ValueError(
                f"Validation image is missing from image map: {scientific_image.image_id}"
            )

        image_path = export_root / row["export_image"]
        label_path = export_root / row["export_label"]

        if (
            image_path != Path(scientific_image.image_path)
            or label_path != Path(scientific_image.label_path)
            or row["sha256"] != scientific_image.image_sha256
            or image_path.parent != export_root / "images"
            or label_path.parent != export_root / "labels"
            or not image_path.is_file()
            or not label_path.is_file()
        ):
            raise ValueError(
                f"Validation image identity disagrees with release: {scientific_image.image_id}"
            )

        with Image.open(image_path) as opened:
            width, height = opened.size

            if opened.format == "TIFF":
                exif = opened.getexif()
                width, height = exif.get(256), exif.get(257)

        ground_truth = []

        for index, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Invalid validation label row: {label_path}:{index + 1}")

            class_id = int(parts[0])
            center_x, center_y, box_width, box_height = map(float, parts[1:])
            box = (
                (center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height,
                (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height,
            )
            validate_box(box, width, height)

            if class_id not in classes:
                raise ValueError(f"Unknown validation target class: {class_id}")

            ground_truth.append(GroundTruth(index, class_id, box))

        if not ground_truth:
            raise ValueError(
                f"Validation image has no reviewed ground truth: {scientific_image.image_id}"
            )

        images.append(
            ExportImage(
                scientific_image.image_id,
                row["dataset_id"],
                row["source_path"],
                scientific_image.original_split,
                "val",
                str(image_path),
                str(label_path),
                scientific_image.image_sha256,
                width,
                height,
                tuple(ground_truth),
            )
        )

    if {image.image_id for image in images} != {row.image_id for row in fold.validation}:
        raise ValueError("Scientific validation image coverage mismatch")

    return CompletedExport(
        str(export_root), release_sha256, classes, tuple(images), export_metadata
    )


def _read_predictions(path, export, config, fold_index):
    payload = read_json(path)
    expected = _json_value(
        {
            "schema_version": 1,
            "partition": "Development-validation",
            "export_sha256": export.export_sha256,
            "fold_index": fold_index,
            "target_classes": export.classes,
            "configuration": asdict(config),
        }
    )

    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"Scientific prediction capture {key} disagrees with run")

    expected_images = {image.image_id: image for image in export.images}
    seen = set()
    predictions = []

    for row in payload["images"]:
        image_id = row["image_id"]
        image = expected_images.get(image_id)

        if image is None or image_id in seen:
            raise ValueError("Scientific prediction image membership or identity mismatch")
        if row["width"] != image.width or row["height"] != image.height:
            raise ValueError("Scientific prediction dimensions disagree with release")
        if type(row["at_detection_limit"]) is not bool:
            raise ValueError("Scientific detection-limit flag must be Boolean")

        image_predictions = [Prediction(**prediction) for prediction in row["predictions"]]

        if len(image_predictions) > config.max_detections or row["at_detection_limit"] != (
            len(image_predictions) == config.max_detections
        ):
            raise ValueError("Scientific detection-limit flag disagrees with predictions")
        if any(
            prediction.image_id != image_id or prediction.split != "val"
            for prediction in image_predictions
        ):
            raise ValueError("Scientific prediction is outside Development validation")

        seen.add(image_id)
        predictions.extend(image_predictions)

    if seen != expected_images.keys():
        raise ValueError("Scientific predictions do not cover Development validation exactly")

    validate_predictions(predictions, export, config, "val")

    return payload, tuple(predictions)


def _evaluate_saved(root, config, export, protocol):
    capture, predictions = _read_predictions(
        root / "validation/predictions.json", export, config, protocol["fold_index"]
    )
    metrics = DetectionMetrics(export, config, predictions, "val")
    saved_thresholds = {int(key): value for key, value in protocol["thresholds"].items()}

    if saved_thresholds != metrics.select_thresholds():
        raise ValueError("Scientific thresholds disagree with Development validation selection")

    expected_protocol = {
        "schema_version": 1,
        "scientific": True,
        "partition": "Development-validation",
        "fold_index": protocol["fold_index"],
        "release_sha256": export.export_sha256,
        "metrics_protocol": METRICS_PROTOCOL,
        "thresholds": protocol["thresholds"],
        "inference": capture["inference"],
        "environment": capture["environment"],
    }

    if protocol != _json_value(expected_protocol):
        raise ValueError("Scientific protocol disagrees with pinned validation capture")

    evaluation, matches, curves, errors = _evaluate(
        config,
        export,
        predictions,
        "val",
        saved_thresholds,
    )
    evaluation.pop("provisional", None)
    evaluation["scientific"] = True
    evaluation["partition"] = "Development-validation"
    evaluation["fold_index"] = protocol["fold_index"]
    evaluation["release_sha256"] = export.export_sha256

    return {
        "validation/metrics.json": evaluation,
        "validation/matches.json": matches,
        "validation/curves.json": curves,
        "validation/errors.json": errors,
    }


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


def _verify_outputs(root, config, export, protocol):
    for name, value in _evaluate_saved(root, config, export, protocol).items():
        if read_json(root / name) != _json_value(value):
            raise ValueError(f"Scientific evaluation disagrees with recomputation: {name}")

    names = [
        "configuration.json",
        "provenance.json",
        "frozen_protocol.json",
        "validation/predictions.json",
        "validation/metrics.json",
        "validation/matches.json",
        "validation/curves.json",
        "validation/errors.json",
    ]

    return {
        "schema_version": 1,
        "scientific": True,
        "verified": True,
        "partition": "Development-validation",
        "fold_index": protocol["fold_index"],
        "release_sha256": export.export_sha256,
        "checks": [
            "pinned_scientific_release",
            "development_validation_membership_only",
            "image_identity_and_prediction_coverage",
            "prediction_geometry_and_class_mapping",
            "metrics_and_aggregate_recomputation",
            "locked_test_partitions_not_evaluated",
        ],
        "artifacts": {name: digest(root / name) for name in names},
    }


def verify_scientific_run(directory):
    root = Path(directory).resolve(strict=True)
    configuration = read_json(root / "configuration.json")
    model_values = configuration["model"]
    model_values["checkpoint_classes"] = _class_ids(model_values["checkpoint_classes"])
    model_values["class_mapping"] = _mapping_ids(model_values["class_mapping"])
    config = BaselineConfig(**model_values)
    release_path = Path(configuration["release_path"])
    original_config = load_config(configuration["configuration_path"])

    if asdict(original_config) != asdict(config):
        raise ValueError("Original configuration differs from the embedded model configuration")

    fold = read_development_fold(
        release_path,
        expected_release_sha256=configuration["release_sha256"],
        fold_index=configuration["fold_index"],
    )
    export = _validation_export(config, release_path, configuration["release_sha256"], fold)
    provenance = read_json(root / "provenance.json")

    if provenance.get("status") != "completed" or provenance.get("configuration") != configuration:
        raise ValueError("Scientific provenance is incomplete or disagrees with configuration")
    if provenance.get("release_path") != str(release_path.resolve(strict=True)):
        raise ValueError("Scientific provenance release path disagrees")
    if provenance.get("release_sha256") != fold.release_sha256:
        raise ValueError("Scientific provenance release digest disagrees")
    if provenance.get("fold_index") != fold.fold_index:
        raise ValueError("Scientific provenance fold index disagrees")
    if digest(configuration["configuration_path"]) != configuration["configuration_sha256"]:
        raise ValueError("Original configuration digest disagrees with run provenance")
    if digest(configuration["dataset_export_path"]) != configuration["dataset_export_sha256"]:
        raise ValueError("Scientific dataset export digest disagrees with run provenance")
    if digest(configuration["fold_index_path"]) != configuration["fold_index_sha256"]:
        raise ValueError("Scientific fold index digest disagrees with run provenance")

    release = read_json(release_path)
    expected_export_path = (release_path.parent / release["dataset_export_ref"]["path"]).resolve(
        strict=True
    )
    expected_index_path = (release_path.parent / release["assignments_ref"]["path"]).resolve(
        strict=True
    )

    if (
        Path(configuration["dataset_export_path"]).resolve(strict=True) != expected_export_path
        or configuration["dataset_export_sha256"] != release["dataset_export_ref"]["sha256"]
    ):
        raise ValueError("Scientific dataset export reference disagrees with release")
    if (
        Path(configuration["fold_index_path"]).resolve(strict=True) != expected_index_path
        or configuration["fold_index_sha256"] != release["assignments_ref"]["sha256"]
    ):
        raise ValueError("Scientific fold index reference disagrees with release")

    protocol = read_json(root / "frozen_protocol.json")
    if (
        protocol.get("release_sha256") != fold.release_sha256
        or protocol.get("fold_index") != fold.fold_index
        or protocol.get("metrics_protocol") != _json_value(METRICS_PROTOCOL)
    ):
        raise ValueError("Scientific protocol provenance is inconsistent")

    verification = _verify_outputs(root, config, export, protocol)

    if read_json(root / "verification.json") != verification:
        raise ValueError("Scientific verification artifact disagrees")
    complete = read_json(root / "complete.json")
    expected_complete = {
        "schema_version": 1,
        "scientific": True,
        "run_id": root.name,
        "status": "completed",
        "verification_sha256": digest(root / "verification.json"),
    }

    if complete != expected_complete:
        raise ValueError("Scientific completion marker disagrees")

    return verification


def run_scientific_evaluation(
    config,
    directory,
    *,
    release_path,
    expected_release_sha256,
    fold_index,
    configuration_path,
    configuration_sha256,
    device,
    code_ref=None,
):
    if not isinstance(config, BaselineConfig):
        raise ValueError("Expected a BaselineConfig")
    if digest(configuration_path) != configuration_sha256:
        raise ValueError("Configuration file digest changed before evaluation")
    fold = read_development_fold(
        release_path,
        expected_release_sha256=expected_release_sha256,
        fold_index=fold_index,
    )
    export = _validation_export(config, release_path, fold.release_sha256, fold)
    root = Path(directory)

    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    if not root.parent.is_dir():
        raise FileNotFoundError(root.parent)

    release_path = Path(fold.release_path).resolve(strict=True)
    release = read_json(release_path)
    assignments = release["assignments_ref"]
    configuration = {
        "schema_version": 1,
        "scientific": True,
        "model": asdict(config),
        "configuration_path": str(Path(configuration_path).resolve(strict=True)),
        "configuration_sha256": configuration_sha256,
        "release_path": str(release_path),
        "release_sha256": fold.release_sha256,
        "dataset_export_path": str(
            (release_path.parent / release["dataset_export_ref"]["path"]).resolve(strict=True)
        ),
        "dataset_export_sha256": release["dataset_export_ref"]["sha256"],
        "fold_index": fold.fold_index,
        "fold_index_path": str((release_path.parent / assignments["path"]).resolve(strict=True)),
        "fold_index_sha256": assignments["sha256"],
    }
    record = {
        "schema_version": 1,
        "scientific": True,
        "run_id": root.name,
        "code_ref": code_identity() if code_ref is None else code_ref,
        "release_path": str(release_path),
        "release_sha256": fold.release_sha256,
        "fold_index": fold.fold_index,
        "fold_index_path": configuration["fold_index_path"],
        "fold_index_sha256": configuration["fold_index_sha256"],
        "configuration": configuration,
        "checkpoint_sha256": config.checkpoint_sha256,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
    }
    root.mkdir(parents=False, exist_ok=False)

    try:
        _write(root / "configuration.json", configuration)
        _write(root / "provenance.json", record)
        (root / "validation").mkdir()
        image_rows, predictions, metadata = capture_partition_images(
            config, export, export.images, device=device
        )
        capture = {
            "schema_version": 1,
            "partition": "Development-validation",
            "export_sha256": fold.release_sha256,
            "fold_index": fold.fold_index,
            "target_classes": export.classes,
            "configuration": asdict(config),
            "inference": metadata["inference"],
            "environment": metadata["environment"],
            "images": image_rows,
        }
        _write_capture(root / "validation/predictions.json", capture)
        metrics = DetectionMetrics(export, config, predictions, "val")
        thresholds = metrics.select_thresholds()
        protocol = {
            "schema_version": 1,
            "scientific": True,
            "partition": "Development-validation",
            "fold_index": fold.fold_index,
            "release_sha256": fold.release_sha256,
            "metrics_protocol": METRICS_PROTOCOL,
            "thresholds": thresholds,
            "inference": metadata["inference"],
            "environment": metadata["environment"],
        }
        _write(root / "frozen_protocol.json", protocol)
        protocol = read_json(root / "frozen_protocol.json")

        for name, value in _evaluate_saved(root, config, export, protocol).items():
            _write(root / name, value)

        record |= {
            "environment": metadata["environment"],
            "status": "completed",
            "finished_at_utc": datetime.now(UTC).isoformat(),
        }
        (root / "provenance.json").unlink()
        _write(root / "provenance.json", record)
        _write(root / "verification.json", _verify_outputs(root, config, export, protocol))
        _write_capture(
            root / "complete.json",
            {
                "schema_version": 1,
                "scientific": True,
                "run_id": root.name,
                "status": "completed",
                "verification_sha256": digest(root / "verification.json"),
            },
        )
    except BaseException:
        try:
            (root / "complete.json").unlink(missing_ok=True)
            record["status"] = "failed"
            record["finished_at_utc"] = datetime.now(UTC).isoformat()
            (root / "provenance.json").unlink(missing_ok=True)
            _write(root / "provenance.json", record)
        except OSError:
            pass
        raise

    verify_scientific_run(root)

    return root
