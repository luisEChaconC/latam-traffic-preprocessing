from dataclasses import asdict, replace
from pathlib import Path

import yaml
from preprocessing.contracts import DatasetPartitionAssignment
from preprocessing.storage import read_records

from .evaluation import _json_value, _write
from .inference import _load_model, capture_partition_images
from .inputs import digest, read_export, read_json
from .metrics import DetectionMetrics

REGIONS = ("Test-LATAM", "Test-non-LATAM")


def _load_groups(config, partition_path):
    export = read_export(config.export_dir)
    partition_path = Path(partition_path).resolve(strict=True)
    partition = read_json(partition_path)
    if partition.get("producer") != "dataset-partition-v1" or partition.get("schema_version") != 1:
        raise ValueError("Expected dataset-level partition metadata")

    reference = partition["assignments_ref"]
    assignments_path = partition_path.parent / "dataset_assignments.parquet"
    if (
        reference["path"] != assignments_path.name
        or digest(assignments_path) != reference["sha256"]
    ):
        raise ValueError("Dataset partition assignment digest mismatch")

    assignments = {}
    for row in read_records(assignments_path, DatasetPartitionAssignment):
        if row.image_id in assignments:
            raise ValueError(f"Duplicate partition assignment: {row.image_id}")
        assignments[row.image_id] = row
    if len(assignments) != reference["record_count"]:
        raise ValueError("Partition assignment count mismatch")

    pending = {
        row["dataset_id"] for row in partition["dataset_statuses"] if row["status"] == "pending"
    }
    groups = {name: [] for name in ("train", "val", *REGIONS)}
    hashes = {}
    for image in export.images:
        row = assignments.get(image.image_id)
        if row is None:
            if image.dataset_id in pending:
                continue
            raise ValueError(f"Missing partition assignment: {image.image_id}")
        if (row.dataset_id, row.image_sha256, row.original_split) != (
            image.dataset_id,
            image.sha256,
            image.original_split,
        ):
            raise ValueError(f"Partition image identity mismatch: {image.image_id}")

        group = image.split if row.partition == "Development" else row.partition
        if hashes.setdefault(image.sha256, group) != group:
            raise ValueError(f"Exact duplicate crosses experiment subsets: {image.image_id}")
        if group == "test" and row.partition == "Development":
            continue
        if group not in groups:
            raise ValueError(f"Unexpected experiment subset: {group}")
        groups[group].append(image)

    for name, images in groups.items():
        if not images:
            raise ValueError(f"No exported images in {name}")

    return export, groups


def _evaluate(config, export, images, device, thresholds=None):
    images = tuple(replace(image, split="val") for image in images)
    subset = replace(export, images=images)
    captures, predictions, metadata = capture_partition_images(
        config, subset, images, device=device
    )
    metrics = DetectionMetrics(subset, config, predictions, "val")
    if thresholds is None:
        thresholds = metrics.select_thresholds()

    operating = asdict(metrics.operating_point(thresholds))
    operating.pop("matches")
    return {
        "average_precision": asdict(metrics.average_precision()),
        "operating_point": operating,
        "image_count": len(images),
        "thresholds": thresholds,
        "unavailable_threshold_class_ids": sorted(set(export.classes) - thresholds.keys()),
        "inference": metadata,
    }, captures


def run_regional_stage(config, partition, output, stage, *, device, epochs, validation):
    export, groups = _load_groups(config, partition)
    if config.architecture != "yolov8s" or digest(config.checkpoint) != config.checkpoint_sha256:
        raise ValueError("Expected a pinned YOLOv8s checkpoint")

    if stage not in ("development", "train", "regional"):
        raise ValueError("Unknown experiment stage")
    if stage == "train" and (type(epochs) is not int or epochs < 1):
        raise ValueError("Training requires a positive epoch count")

    identity = _json_value(
        {
            "partition_sha256": digest(partition),
            "export_sha256": export.export_sha256,
            "model": asdict(config),
            "provisional": True,
        }
    )
    thresholds = None
    if stage == "regional":
        if validation is None:
            raise ValueError("Regional evaluation requires a completed Development evaluation")
        saved = read_json(Path(validation) / "complete.json")
        result_path = Path(validation) / "Development.json"
        if saved != {
            **identity,
            "stage": "development",
            "metrics_sha256": digest(result_path),
        }:
            raise ValueError("Development evaluation inputs differ from the regional run")
        result = read_json(result_path)
        thresholds = {int(key): value for key, value in result["thresholds"].items()}

    root = Path(output).resolve()
    if root.is_relative_to(Path(export.root)):
        raise ValueError("Experiment output must be outside the YOLO export")
    root.mkdir()
    completion = {**identity, "stage": stage}
    if stage == "train":
        model, *_ = _load_model(config, device)

        for split in ("train", "val"):
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)

            for image in groups[split]:
                image_path = Path(image.image_path)
                if image_path.suffix.lower() in (".jpg", ".jpeg"):
                    with image_path.open("rb") as stream:
                        stream.seek(-2, 2)
                        if stream.read() != b"\xff\xd9":
                            raise ValueError(
                                f"Training would repair a source JPEG: {image.image_id}"
                            )

                (image_dir / image_path.name).symlink_to(image_path.resolve(strict=True))
                (label_dir / f"{image_path.stem}.txt").symlink_to(
                    Path(image.label_path).resolve(strict=True)
                )
        data = root / "data.yaml"
        data.write_text(
            yaml.safe_dump(
                {
                    "path": str(root),
                    "train": "images/train",
                    "val": "images/val",
                    "names": export.classes,
                }
            ),
            encoding="utf-8",
        )
        model.train(
            data=str(data),
            epochs=epochs,
            imgsz=config.imgsz,
            device=device.removeprefix("cuda:"),
            seed=config.seed,
            project=str(root),
            name="trainer",
            exist_ok=False,
            workers=0,
        )
        checkpoint = root / "trainer" / "weights" / "best.pt"
        checkpoint_sha256 = digest(checkpoint)
        _write(root / "checkpoint.json", {"path": str(checkpoint), "sha256": checkpoint_sha256})
        _write(
            root / "evaluation_config.json",
            {
                **asdict(config),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_source": str(root),
                "checkpoint_version": checkpoint_sha256,
                "checkpoint_classes": export.classes,
                "class_mapping": {index: index for index in export.classes},
            },
        )
        completion["epochs"] = epochs
    else:
        selected = (
            {"Development": groups["val"]}
            if stage == "development"
            else {name: groups[name] for name in REGIONS}
        )
        comparison = {}
        for name, images in selected.items():
            result, predictions = _evaluate(config, export, images, device, thresholds)
            _write(root / f"{name}.json", result)
            _write(root / f"{name}-predictions.json", predictions)
            comparison[name] = {
                "image_count": result["image_count"],
                "map50": result["average_precision"]["map50"],
                "map50_95": result["average_precision"]["map50_95"],
                "micro": result["operating_point"]["micro"],
                "support": result["operating_point"]["support"],
                "unavailable_threshold_class_ids": result["unavailable_threshold_class_ids"],
            }
        if stage == "regional":
            _write(root / "comparison.json", comparison)

    if stage == "development":
        completion["metrics_sha256"] = digest(root / "Development.json")
    _write(root / "complete.json", completion)
    return root
