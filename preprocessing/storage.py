import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import (
    Annotation,
    AnnotationObservation,
    CorrectionEvidence,
    CorrectionProposal,
    DatasetPartitionAssignment,
    DuplicateCandidate,
    DuplicateDecision,
    ExperimentalPartitionAssignment,
    FormattingChange,
    GeneratedAnnotation,
    ImageAssessment,
    ImageAssessmentDecision,
    ImageDecision,
    ImageRecord,
    Issue,
    MappingAction,
    PrelabelImageOutcome,
    ReviewDecision,
    ReviewItem,
    SceneAssignment,
    SceneEmbeddingRow,
    SourceFile,
    SplitAssignment,
)

Record = TypeVar(
    "Record",
    SourceFile,
    ImageRecord,
    Annotation,
    AnnotationObservation,
    CorrectionEvidence,
    CorrectionProposal,
    DatasetPartitionAssignment,
    Issue,
    FormattingChange,
    DuplicateCandidate,
    DuplicateDecision,
    GeneratedAnnotation,
    ImageDecision,
    ImageAssessment,
    ImageAssessmentDecision,
    PrelabelImageOutcome,
    ReviewDecision,
    ReviewItem,
    SceneAssignment,
    SceneEmbeddingRow,
    SplitAssignment,
    ExperimentalPartitionAssignment,
)

# Explicit field specifications follow the dataclass order; ? means nullable.
_SPECS = {
    SourceFile: "dataset_id:s path:s kind:s sha256:s? size_bytes:i? read_state:s",
    ImageRecord: (
        "image_id:s dataset_id:s image_path:s original_split:s? annotation_refs:strings "
        "association_state:s width:i? height:i? decode_state:s image_hash:s? perceptual_hash:s?"
    ),
    Annotation: (
        "annotation_id:s image_id:s source_ref:s raw_class_id:s? raw_class_name:s? "
        "bbox_xyxy:box target_class:s? mapping_action:action"
    ),
    GeneratedAnnotation: (
        "annotation_id:s image_id:s dataset_id:s target_class:s "
        "bbox_xyxy:box confidence:f run_id:s origin:prelabel_origin"
    ),
    PrelabelImageOutcome: (
        "run_id:s image_id:s dataset_id:s status:prelabel_status "
        "generated_label_count:i error:s? skip_reason:s?"
    ),
    AnnotationObservation: (
        "image_id:s? source_ref:s declared_format:s? parse_state:s label_state:s record_count:i?"
    ),
    CorrectionEvidence: (
        "evidence_id:s image_id:s proposal_id:s? vehicle_annotation_id:s? "
        "person_annotation_id:s? intersection_over_person_area:f? "
        "normalized_center_distance:f? person_vehicle_height_ratio:f? "
        "relative_vertical_position:f? state:s"
    ),
    CorrectionProposal: (
        "proposal_id:s review_id:s image_id:s state:s parent_annotation_ids:strings "
        "target_class:s? bbox_xyxy:box? rule_id:s? evidence_ref:s policy_ref:s reason:s"
    ),
    Issue: (
        "issue_id:s stage:s code:s severity:s source_ref:s message:s image_id:s? "
        "annotation_id:s? source_text:s?"
    ),
    FormattingChange: "source_ref:s line_number:i before:s after:s",
    DuplicateCandidate: "left_image_id:s right_image_id:s method:s distance:i? run_id:s",
    DuplicateDecision: (
        "decision_id:s image_ids:strings relationship:s representative_id:s? "
        "label_conflict:b reason:s evidence_ref:s"
    ),
    ImageDecision: "image_id:s action:s reason:s decision_ref:s",
    ImageAssessment: (
        "image_id:s base_annotations_ref:s taxonomy_ref:s assessment:s "
        "evidence_ref:s decision_ref:s?"
    ),
    ImageAssessmentDecision: (
        "decision_id:s image_id:s assessment:s actor:s evidence_ref:s "
        "base_annotations_ref:s taxonomy_ref:s reason:s"
    ),
    SplitAssignment: "image_id:s split:split",
    DatasetPartitionAssignment: (
        "image_id:s dataset_id:s image_sha256:s partition:s original_split:s?"
    ),
    ExperimentalPartitionAssignment: (
        "image_id:s image_sha256:s group_id:s partition:s original_split:s? validation_fold:i?"
    ),
    SceneEmbeddingRow: "image_id:s row_index:i image_sha256:s",
    SceneAssignment: "image_id:s scene_id:s? method:s evidence_ref:s review_state:scene_state",
    ReviewDecision: (
        "decision_id:s review_id:s base_artifact_ref:s outcome:s actor:s "
        "payload_ref:s? reason:s"
    ),
    ReviewItem: (
        "review_id:s kind:s image_ids:strings annotation_ids:strings subject_ref:s "
        "base_artifact_ref:s reason:s"
    ),
}
_TYPES = {
    "f": pa.float64(),
    "s": pa.string(),
    "i": pa.int64(),
    "b": pa.bool_(),
    "action": pa.string(),
    "split": pa.string(),
    "scene_state": pa.string(),
    "strings": pa.list_(pa.field("element", pa.string(), nullable=False)),
    "box": pa.list_(pa.field("element", pa.float64(), nullable=False), 4),
    "prelabel_origin": pa.string(),
    "prelabel_status": pa.string(),
}
_BATCH_SIZE = 1024


def _spec(record_type):
    if record_type not in _SPECS:
        raise ValueError(f"Unsupported record type: {record_type!r}")

    return [entry.split(":") for entry in _SPECS[record_type].split()]


def _schema(record_type):
    return pa.schema(
        [
            pa.field(name, _TYPES[kind.rstrip("?")], nullable=kind.endswith("?"))
            for name, kind in _spec(record_type)
        ],
        metadata={
            b"latam.storage.record_type": record_type.__name__.encode("ascii"),
            b"latam.storage.schema_version": b"1",
        },
    )


def _validate(value, kind, context, *, reading=False):
    if value is None and kind.endswith("?"):
        return value

    kind = kind.rstrip("?")
    valid = False
    if kind == "s":
        valid = type(value) is str
    elif kind == "f":
        valid = type(value) is float and math.isfinite(value)
    elif kind == "scene_state":
        valid = type(value) is str and value in ("proposed", "reviewed", "unresolved")
    elif kind == "split":
        valid = type(value) is str and value in ("train", "val", "test")
    elif kind == "prelabel_origin":
        valid = type(value) is str and value == "prelabel"
    elif kind == "prelabel_status":
        valid = type(value) is str and value in (
            "pending",
            "complete",
            "skipped",
            "failed",
        )
    elif kind == "i":
        valid = type(value) is int and -(2**63) <= value < 2**63
    elif kind == "b":
        valid = type(value) is bool
    elif kind == "action":
        if reading:
            try:
                return MappingAction(value)
            except (ValueError, TypeError):
                pass
        else:
            valid = type(value) is MappingAction

            if valid:
                return value.value
    elif kind in ("strings", "box"):
        container = list if reading else tuple
        valid = type(value) is container

        if valid and kind == "strings":
            valid = all(type(item) is str for item in value)
        elif valid:
            valid = len(value) == 4 and all(type(item) is float for item in value)

        if valid:
            return tuple(value) if reading else list(value)

    if not valid:
        raise ValueError(f"{context}: expected {kind}, got {value!r}")

    return value


@contextmanager
def _output(path):
    path = Path(path)

    if os.path.lexists(path):
        raise FileExistsError(f"Destination already exists: {path}")

    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.storage-", suffix=".tmp", dir=path.parent
    )

    try:
        os.close(fd)
        yield Path(temporary)
        os.link(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError as exc:
            raise OSError(f"Could not clean storage temporary file {temporary}") from exc


def write_records(path: Path, records: Iterable[Record], record_type: type[Record]) -> None:
    # Write typed rows without replacing existing files.
    schema = _schema(record_type)
    spec = _spec(record_type)

    with _output(path) as temporary, pq.ParquetWriter(temporary, schema) as writer:
        batch = []

        for index, record in enumerate(records):
            if type(record) is not record_type:
                raise ValueError(
                    f"Row {index}: expected {record_type.__name__}, got {type(record)}"
                )

            row = {}

            for name, kind in spec:
                try:
                    value = getattr(record, name)
                except AttributeError as exc:
                    raise ValueError(f"Row {index}.{name}: missing value") from exc

                row[name] = _validate(value, kind, f"Row {index}.{name}")

            batch.append(row)

            if len(batch) == _BATCH_SIZE:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()

        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))


def read_records(path: Path, record_type: type[Record]) -> Iterator[Record]:
    # Read typed rows; exhaust the iterator to verify the full file.
    path = Path(path)

    for candidate in (path, path.resolve()):
        if re.fullmatch(r"\..+\.storage-.+\.tmp", candidate.name):
            raise ValueError(f"{path}: storage temporary files are not completed artifacts")

    expected = _schema(record_type)

    with pq.ParquetFile(path) as source:
        actual = source.schema_arrow

        if not actual.equals(expected, check_metadata=False):
            raise ValueError(f"{path}: incompatible columns, types or nullability")

        metadata = actual.metadata or {}

        if any(metadata.get(key) != value for key, value in expected.metadata.items()):
            raise ValueError(f"{path}: incompatible record identity or schema version")

        index = 0

        for batch in source.iter_batches(batch_size=_BATCH_SIZE):
            for row in batch.to_pylist():
                values = {
                    name: _validate(row[name], kind, f"{path}: row {index}.{name}", reading=True)
                    for name, kind in _spec(record_type)
                }

                yield record_type(**values)
                index += 1


def validate_json(value, context="$", active=None):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) not in (dict, list):
        raise ValueError(f"{context}: expected a native JSON value")

    active = set() if active is None else active

    if id(value) in active:
        raise ValueError(f"{context}: cyclic JSON container")

    active.add(id(value))

    try:
        if type(value) is dict:
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError(f"{context}: JSON keys must be strings")

                validate_json(item, f"{context}[{key!r}]", active)
        else:
            for index, item in enumerate(value):
                validate_json(item, f"{context}[{index}]", active)
    finally:
        active.remove(id(value))


def write_json(path: Path, value: object) -> None:
    # Write native JSON values as UTF-8 without replacing files.
    with _output(path) as temporary:
        validate_json(value)

        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
