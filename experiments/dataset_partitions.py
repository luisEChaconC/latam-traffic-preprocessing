import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from preprocessing.contracts import DatasetPartitionAssignment, ImageRecord
from preprocessing.storage import read_records, write_json, write_records

_PARTITIONS = ("Development", "Test-LATAM", "Test-non-LATAM")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_CONFIG_FIELDS = {"schema_version", "provisional", "scope", "assignments", "limitations"}


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_config(path):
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


def _load_assignments(path):
    document = _read_config(path)
    if (
        type(document) is not dict
        or set(document) != _CONFIG_FIELDS
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("provisional") is not True
        or document.get("scope") != "dataset-level"
        or type(document.get("assignments")) is not list
        or type(document.get("limitations")) is not list
        or not document.get("limitations")
    ):
        raise ValueError("Expected the version-1 provisional dataset partition configuration")

    for value in document["limitations"]:
        if type(value) is not str or not value.strip():
            raise ValueError("Configuration limitations must be nonempty strings")

    assignments = {}
    required_fields = {"dataset_id", "status", "partition", "rationale", "evidence_refs"}
    for row in document["assignments"]:
        if type(row) is not dict or set(row) != required_fields:
            raise ValueError("Dataset assignment rows have unsupported fields")

        dataset_id = row["dataset_id"]
        status = row["status"]
        partition = row["partition"]
        rationale = row["rationale"]
        evidence_refs = row["evidence_refs"]
        if type(dataset_id) is not str or not dataset_id.strip() or dataset_id in assignments:
            raise ValueError("Dataset IDs must be nonempty and unique")
        if status not in ("assigned", "pending"):
            raise ValueError(f"Unsupported status for dataset {dataset_id!r}")
        if type(rationale) is not str or not rationale.strip():
            raise ValueError(f"Dataset {dataset_id!r} requires a rationale")
        if (
            type(evidence_refs) is not list
            or not evidence_refs
            or any(type(value) is not str or not value.strip() for value in evidence_refs)
        ):
            raise ValueError(f"Dataset {dataset_id!r} requires evidence references")
        if status == "assigned" and partition not in _PARTITIONS:
            raise ValueError(f"Dataset {dataset_id!r} requires an allowed partition")
        if status == "pending" and partition is not None:
            raise ValueError(f"Pending dataset {dataset_id!r} cannot have a partition")

        assignments[dataset_id] = row

    if not assignments:
        raise ValueError("At least one dataset assignment is required")

    return document, assignments


def create_dataset_partitions(root, manifest_path, assignment_path, output):
    source_root = Path(root).resolve(strict=True)
    manifest_path = Path(manifest_path).resolve(strict=True)
    assignment_path = Path(assignment_path).resolve(strict=True)
    output = Path(output).resolve()
    if not source_root.is_dir():
        raise ValueError("Source root must be a directory")
    if output.is_relative_to(source_root):
        raise ValueError("Partition output must be outside the read-only source root")
    if output.exists():
        raise FileExistsError(f"Partition output must be a fresh directory: {output}")

    document, by_dataset = _load_assignments(assignment_path)
    images = list(read_records(manifest_path, ImageRecord))
    if not images:
        raise ValueError("The source manifest contains no images")

    by_id = {}
    observed_datasets = set()
    for image in images:
        if image.image_id in by_id:
            raise ValueError(f"Duplicate image ID in source manifest: {image.image_id}")
        if not image.dataset_id.strip():
            raise ValueError(f"Image {image.image_id!r} has an empty dataset ID")
        by_id[image.image_id] = image
        observed_datasets.add(image.dataset_id)

    if observed_datasets != set(by_dataset):
        missing = sorted(observed_datasets - set(by_dataset))
        unused = sorted(set(by_dataset) - observed_datasets)
        raise ValueError(
            f"Dataset assignment coverage mismatch; missing={missing}, not_in_manifest={unused}"
        )

    selected = {
        dataset_id: row for dataset_id, row in by_dataset.items() if row["status"] == "assigned"
    }
    if not selected:
        raise ValueError("No datasets are assigned to an experimental partition")

    rows = []
    image_counts = Counter()
    partition_counts = Counter({name: 0 for name in _PARTITIONS})
    for image in sorted(images, key=lambda value: (value.dataset_id, value.image_id)):
        assignment = selected.get(image.dataset_id)
        if assignment is None:
            continue
        if type(image.image_hash) is not str or not _DIGEST.fullmatch(image.image_hash):
            raise ValueError(f"Assigned image {image.image_id!r} has no valid SHA-256 digest")

        rows.append(
            DatasetPartitionAssignment(
                image_id=image.image_id,
                dataset_id=image.dataset_id,
                image_sha256=image.image_hash,
                partition=assignment["partition"],
                original_split=image.original_split,
            )
        )
        image_counts[image.dataset_id] += 1
        partition_counts[assignment["partition"]] += 1

    if not rows:
        raise ValueError("Assigned datasets contain no images")

    output.mkdir(parents=True)
    assignment_output = output / "dataset_assignments.parquet"
    write_records(assignment_output, rows, DatasetPartitionAssignment)
    dataset_statuses = []
    for dataset_id, assignment in sorted(by_dataset.items()):
        dataset_statuses.append(
            {
                **assignment,
                "image_count": image_counts[dataset_id],
            }
        )

    result = {
        "schema_version": 1,
        "producer": "dataset-partition-v1",
        "provisional": True,
        "scope": "dataset-level",
        "source_manifest_ref": {
            "path": str(manifest_path),
            "sha256": _digest(manifest_path),
            "record_type": "ImageRecord",
            "schema_version": 1,
            "record_count": len(images),
        },
        "assignment_config_ref": {
            "path": str(assignment_path),
            "sha256": _digest(assignment_path),
            "schema_version": 1,
        },
        "assignments_ref": {
            "path": assignment_output.name,
            "sha256": _digest(assignment_output),
            "record_type": "DatasetPartitionAssignment",
            "schema_version": 1,
            "record_count": len(rows),
        },
        "dataset_statuses": dataset_statuses,
        "partition_counts": {name: partition_counts[name] for name in _PARTITIONS},
        "assigned_image_count": len(rows),
        "pending_image_count": len(images) - len(rows),
        "limitations": list(document["limitations"]),
    }
    write_json(output / "partition.json", result)
    return result
