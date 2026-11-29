import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from preprocessing.contracts import ExperimentalPartitionAssignment
from preprocessing.storage import read_records

_PARTITIONS = ("Development", "Test-LATAM", "Test-non-LATAM")
_TEST_PARTITIONS = ("Test-LATAM", "Test-non-LATAM")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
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


def _file(root, reference):
    if type(reference) is not str or not reference or Path(reference).is_absolute():
        raise ValueError("Release artifact paths must be nonempty relative paths")
    if ".." in Path(reference).parts:
        raise ValueError("Release artifact paths must stay inside the release directory")

    path = root / reference

    if not path.is_file():
        raise ValueError(f"Missing release artifact: {path}")

    return path


def _verify_reference(root, reference, *, schema_version=None):
    if type(reference) is not dict:
        raise ValueError("Artifact reference must be an object")
    digest = reference.get("sha256")
    if type(digest) is not str or not _DIGEST.fullmatch(digest):
        raise ValueError("Artifact references require a lowercase SHA-256 digest")
    path = _file(root, reference.get("path"))

    if _sha256(path) != reference["sha256"]:
        raise ValueError(f"Artifact digest mismatch: {path}")
    if schema_version is not None and (
        type(reference.get("schema_version")) is not type(schema_version)
        or reference.get("schema_version") != schema_version
    ):
        raise ValueError(f"Unsupported artifact schema: {path}")

    return path


def _collection_digest(directory):
    files = sorted(Path(directory).iterdir(), key=lambda path: path.name)

    if any(not path.is_file() for path in files):
        raise ValueError(f"Artifact collection must contain only files: {directory}")

    value = "\n".join(f"{path.name}:{_sha256(path)}" for path in files).encode("utf-8")
    return len(files), hashlib.sha256(value).hexdigest()


def _verify_export(export_path, label_integrity):
    export_root = export_path.parent
    export = _json(export_path)

    if (
        type(export) is not dict
        or type(export.get("schema_version")) is not int
        or export["schema_version"] != 1
        or export.get("producer") != "yolo-export-v1"
        or export.get("provisional") is not True
        or type(export.get("image_count")) is not int
        or type(export.get("split_counts")) is not dict
    ):
        raise ValueError("Expected a completed version-1 YOLO payload export")

    outputs = export.get("outputs")

    if type(outputs) is not dict:
        raise ValueError("Dataset export must describe its output artifacts")

    for name in ("data.yaml", "image_map.json", "train.txt", "val.txt", "test.txt"):
        path = _file(export_root, name)
        descriptor = outputs.get(name)

        if (
            type(descriptor) is not dict
            or _sha256(path) != descriptor.get("sha256")
            or path.stat().st_size != descriptor.get("size_bytes")
        ):
            raise ValueError(f"Dataset artifact differs from export completion report: {name}")

    for name in ("images", "labels"):
        descriptor = outputs.get(name)
        directory = export_root / name

        if type(descriptor) is not dict or not directory.is_dir():
            raise ValueError(f"Dataset export is missing its {name} collection")
        count, digest = _collection_digest(directory)

        if count != descriptor.get("file_count") or digest != descriptor.get("sha256"):
            raise ValueError(f"Dataset {name} collection integrity mismatch")

    labels = outputs["labels"]
    expected_integrity = {
        "artifact": "dataset_export.outputs.labels",
        "algorithm": "sha256",
        "scope": (
            "sorted filename:sha256 lines encoded as UTF-8 with LF separators and no trailing LF"
        ),
        "file_count": labels["file_count"],
        "sha256": labels["sha256"],
    }

    if label_integrity != expected_integrity:
        raise ValueError("Release label integrity descriptor disagrees with the dataset export")

    image_map = _json(export_root / "image_map.json")

    if type(image_map) is not list:
        raise ValueError("Dataset image map must be a list")

    images = {}
    image_paths = set()
    label_paths = set()

    for row in image_map:
        if type(row) is not dict:
            raise ValueError("Dataset image map rows must be objects")

        image_id = row.get("image_id")
        image_ref = row.get("export_image")
        label_ref = row.get("export_label")
        digest = row.get("sha256")

        if (
            type(image_id) is not str
            or not image_id.strip()
            or image_id in images
            or type(digest) is not str
            or not _DIGEST.fullmatch(digest)
        ):
            raise ValueError("Invalid or duplicate image identity in dataset image map")

        image_path = _file(export_root, image_ref)
        label_path = _file(export_root, label_ref)
        image_relative = image_path.relative_to(export_root).as_posix()
        label_relative = label_path.relative_to(export_root).as_posix()

        split = row.get("split")
        if (
            image_path.parent != export_root / "images"
            or label_path.parent != export_root / "labels"
            or image_relative in image_paths
            or label_relative in label_paths
            or split not in ("train", "val", "test")
            or type(row.get("dataset_id")) is not str
            or not row["dataset_id"].strip()
            or type(row.get("source_path")) is not str
            or not row["source_path"].strip()
            or (row.get("original_split") is not None and type(row["original_split"]) is not str)
            or _sha256(image_path) != digest
        ):
            raise ValueError(f"Invalid image or label payload mapping: {image_id}")

        images[image_id] = (image_path, label_path, digest, row.get("original_split"), split)
        image_paths.add(image_relative)
        label_paths.add(label_relative)

    expected_images = {path.name for path in (export_root / "images").iterdir()}
    expected_labels = {path.name for path in (export_root / "labels").iterdir()}

    if (
        {Path(value[0]).name for value in images.values()} != expected_images
        or {Path(value[1]).name for value in images.values()} != expected_labels
        or len(images) != export.get("image_count")
    ):
        raise ValueError("Dataset image map must cover image and label payloads exactly")

    listed = {}

    for split in ("train", "val", "test"):
        rows = (export_root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        if len(rows) != export.get("split_counts", {}).get(split):
            raise ValueError(f"Dataset split count mismatch: {split}")

        for value in rows:
            path = _file(export_root, value.removeprefix("./"))
            relative = path.relative_to(export_root).as_posix()
            if relative in listed or path.parent != export_root / "images":
                raise ValueError("Dataset split lists contain duplicate or invalid image paths")
            listed[relative] = split

    if len(listed) != len(images) or any(
        listed.get(Path(row[0]).relative_to(export_root).as_posix()) != row[4]
        for row in images.values()
    ):
        raise ValueError("Dataset split lists and image map disagree")

    return images


@dataclass(frozen=True)
class ScientificImage:
    image_id: str
    image_path: str
    label_path: str
    image_sha256: str
    group_id: str
    original_split: str | None


@dataclass(frozen=True)
class DevelopmentFold:
    release_path: str
    release_sha256: str
    fold_index: int
    training: tuple[ScientificImage, ...]
    validation: tuple[ScientificImage, ...]


# Return only a verified Development fold; candidates are plumbing-only when explicit.
def read_development_fold(
    release_path,
    *,
    expected_release_sha256,
    fold_index,
    allow_candidate=False,
):
    release_path = Path(release_path).resolve(strict=True)
    root = release_path.parent

    if type(expected_release_sha256) is not str or not _DIGEST.fullmatch(expected_release_sha256):
        raise ValueError("expected_release_sha256 must be a lowercase SHA-256 digest")

    release_sha256 = _sha256(release_path)

    if release_sha256 != expected_release_sha256:
        raise ValueError("Pinned scientific release digest mismatch")

    release = _json(release_path)
    required = {
        "schema_version",
        "producer",
        "acceptance_status",
        "dataset_export_ref",
        "assignments_ref",
        "leakage_audit_ref",
        "support_tables_ref",
        "label_integrity",
        "grouping_evidence_refs",
        "partition_evidence_refs",
        "partition_counts",
        "fold_count",
        "locked_partitions",
        "limitations",
    }

    if type(release) is not dict or set(release) != required:
        raise ValueError("Scientific release fields do not match schema version 1")
    if (
        type(release["schema_version"]) is not int
        or release["schema_version"] != 1
        or release["producer"] != "scientific-dataset-release-v1"
    ):
        raise ValueError("Unsupported scientific release schema or producer")
    if release["acceptance_status"] not in ("candidate", "accepted"):
        raise ValueError("Unknown scientific release acceptance status")
    if release["acceptance_status"] == "candidate" and allow_candidate is not True:
        raise ValueError("Candidate releases require explicit allow_candidate=True for plumbing")
    if type(release["fold_count"]) is not int or release["fold_count"] < 2:
        raise ValueError("Scientific release requires at least two Development folds")
    if type(fold_index) is not int or not 0 <= fold_index < release["fold_count"]:
        raise ValueError("fold_index is outside the Development fold range")
    locked = release["locked_partitions"]
    if (
        type(locked) is not dict
        or set(locked) != set(_TEST_PARTITIONS)
        or any(type(value) is not bool or value is not True for value in locked.values())
    ):
        raise ValueError("Both scientific test partitions must remain locked")
    if type(release["limitations"]) is not list or not all(
        type(value) is str and value.strip() for value in release["limitations"]
    ):
        raise ValueError("Scientific release limitations must be explicit")

    export_path = _verify_reference(root, release["dataset_export_ref"])
    assignment_path = _verify_reference(root, release["assignments_ref"], schema_version="1")

    assignment_ref = release["assignments_ref"]

    if (
        assignment_ref.get("record_type") != "ExperimentalPartitionAssignment"
        or type(assignment_ref.get("record_count")) is not int
        or assignment_ref["record_count"] < 1
    ):
        raise ValueError("Scientific assignment reference has the wrong record type")

    for name in ("leakage_audit_ref", "support_tables_ref"):
        artifact_path = _verify_reference(root, release[name], schema_version=1)
        artifact = _json(artifact_path)

        if (
            type(artifact) is not dict
            or type(artifact.get("schema_version")) is not int
            or artifact["schema_version"] != 1
        ):
            raise ValueError(f"Scientific artifact has an unsupported schema: {name}")

    for name in ("grouping_evidence_refs", "partition_evidence_refs"):
        references = release[name]

        if type(references) is not list or not references:
            raise ValueError(f"Scientific release requires {name}")

        for reference in references:
            artifact = _json(_verify_reference(root, reference))

            if type(artifact) is not dict or type(artifact.get("schema_version")) is not int:
                raise ValueError(f"Scientific evidence must be a versioned JSON object: {name}")

    images = _verify_export(export_path, release["label_integrity"])
    assignments = list(read_records(assignment_path, ExperimentalPartitionAssignment))

    if len(assignments) != assignment_ref.get("record_count"):
        raise ValueError("Scientific assignment row count mismatch")
    if len(assignments) != len(images):
        raise ValueError("Assignments and dataset image map must have exact coverage")

    assignment_by_id = {}
    group_partitions = {}
    group_folds = {}
    partition_images = {name: 0 for name in _PARTITIONS}
    partition_groups = {name: set() for name in _PARTITIONS}
    development_groups = set()

    for row in assignments:
        if row.image_id in assignment_by_id or row.image_id not in images:
            raise ValueError("Scientific assignments contain duplicate or unknown image IDs")
        if not _DIGEST.fullmatch(row.image_sha256 or ""):
            raise ValueError("Scientific assignments require lowercase image SHA-256 digests")
        if row.partition not in _PARTITIONS or not row.group_id.strip():
            raise ValueError("Scientific assignment has an invalid partition or group ID")

        image_path, label_path, image_sha256, original_split, _ = images[row.image_id]

        if row.image_sha256 != image_sha256:
            raise ValueError(f"Assignment image digest differs from payload: {row.image_id}")
        if row.original_split != original_split:
            raise ValueError(f"Assignment original_split differs from image map: {row.image_id}")

        if row.partition == "Development":
            if (
                type(row.validation_fold) is not int
                or not 0 <= row.validation_fold < release["fold_count"]
            ):
                raise ValueError("Every Development assignment requires a valid validation fold")
            previous_fold = group_folds.setdefault(row.group_id, row.validation_fold)
            if previous_fold != row.validation_fold:
                raise ValueError("A Development group spans multiple validation folds")
            development_groups.add(row.group_id)
        elif row.validation_fold is not None:
            raise ValueError("Locked test assignments must not have a validation fold")

        previous_partition = group_partitions.setdefault(row.group_id, row.partition)
        if previous_partition != row.partition:
            raise ValueError("A group spans multiple scientific partitions")

        assignment_by_id[row.image_id] = ScientificImage(
            row.image_id,
            str(image_path),
            str(label_path),
            row.image_sha256,
            row.group_id,
            row.original_split,
        )
        partition_images[row.partition] += 1
        partition_groups[row.partition].add(row.group_id)

    if set(assignment_by_id) != set(images):
        raise ValueError("Scientific assignments do not cover the dataset image map exactly")

    counts = release["partition_counts"]

    if type(counts) is not dict or set(counts) != set(_PARTITIONS):
        raise ValueError("Scientific partition counts must enumerate all partitions")

    for name in _PARTITIONS:
        expected = {
            "image_count": partition_images[name],
            "group_count": len(partition_groups[name]),
        }
        actual = counts[name]
        if (
            type(actual) is not dict
            or set(actual) != set(expected)
            or any(type(value) is not int for value in actual.values())
            or actual != expected
        ):
            raise ValueError(f"Scientific partition counts disagree with assignments: {name}")

    if len(development_groups) < 2:
        raise ValueError("Development requires at least two groups")
    for index in range(release["fold_count"]):
        validation_groups = {group for group, fold in group_folds.items() if fold == index}
        if not validation_groups or not development_groups - validation_groups:
            raise ValueError(
                "Every Development fold must have nonempty training and validation groups"
            )

    training = []
    validation = []

    for row in assignments:
        if row.partition != "Development":
            continue

        target = validation if row.validation_fold == fold_index else training
        target.append(assignment_by_id[row.image_id])

    training_groups = {row.group_id for row in training}
    validation_groups = {row.group_id for row in validation}

    if not training or not validation or training_groups & validation_groups:
        raise ValueError("Development fold must have nonempty, group-disjoint sides")

    return DevelopmentFold(
        str(release_path), release_sha256, fold_index, tuple(training), tuple(validation)
    )
