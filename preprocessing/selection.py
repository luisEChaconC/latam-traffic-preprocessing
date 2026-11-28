import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import fields
from pathlib import Path

from .contracts import Annotation, DuplicateDecision, ImageDecision, MappingAction
from .mapping import load_taxonomy
from .storage import read_records, write_json, write_records
from .utils import source_path, stable_id
from .validation import valid_box, valid_dimensions
from .viewers.duplicate_label_viewer.duplicate_label_viewer import (
    REVIEW_RECORD_TYPES,
    validate_review_artifacts,
    validate_review_records,
)

_VERSION = "provisional-export-selection-v1"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")

        result[key] = value

    return result


def _invalid_number(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _read_json(path):
    return json.loads(
        path.read_bytes(), object_pairs_hook=_unique_object, parse_constant=_invalid_number
    )


def _same_value(left, right):
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _same_value(a, b) for a, b in zip(left, right, strict=True)
        )

    return left == right or (
        type(left) is float and type(right) is float and math.isnan(left) and math.isnan(right)
    )


def _same_annotation(left, right, *, mapped=False):
    return all(
        _same_value(getattr(left, field.name), getattr(right, field.name))
        for field in fields(Annotation)
        if not mapped or field.name not in ("target_class", "mapping_action")
    )


def _annotations(rows):
    result = {}

    for row in rows:
        if not row.annotation_id.strip() or row.annotation_id in result:
            raise ValueError("Empty or repeated annotation ID")

        result[row.annotation_id] = row

    return result


def _application(path, artifacts, reviews, labels):
    metadata = _read_json(path)

    if (
        type(metadata) is not dict
        or type(metadata.get("schema_version")) is not int
        or metadata["schema_version"] != 1
        or metadata.get("producer") != "exact-label-application-v1"
        or metadata.get("provisional") is not True
    ):
        raise ValueError("A completed version-1 exact-label application is required")

    pinned = validate_review_artifacts(metadata.get("input_artifacts"))

    if pinned != artifacts:
        raise ValueError("Duplicate application belongs to a different input revision")

    for role in ("viewer_ref", "preferences_ref"):
        ref = metadata.get(role)

        if type(ref) is not dict or _digest(Path(ref["path"])) != ref.get("sha256"):
            raise ValueError(f"Changed or invalid duplicate application {role}")

    outputs = metadata.get("outputs")
    kinds = {
        "duplicate_decisions": DuplicateDecision,
        "image_decisions": ImageDecision,
        "selected_annotations": Annotation,
    }

    if type(outputs) is not dict or set(outputs) != set(kinds):
        raise ValueError("Incomplete duplicate application outputs")

    tables = {}

    for role, kind in kinds.items():
        ref = outputs[role]

        if (
            type(ref) is not dict
            or ref.get("record_type") != kind.__name__
            or ref.get("schema_version") != "1"
            or type(ref.get("record_count")) is not int
        ):
            raise ValueError(f"Invalid duplicate output descriptor: {role}")

        target = source_path(path.parent, ref["path"])

        if _digest(target) != ref.get("sha256"):
            raise ValueError(f"Changed duplicate output: {role}")

        tables[role] = list(read_records(target, kind))

        if len(tables[role]) != ref["record_count"]:
            raise ValueError(f"Duplicate output count mismatch: {role}")

    outcomes = metadata.get("groups")

    if type(outcomes) is not list or len(outcomes) != len(reviews):
        raise ValueError("Duplicate application must account for every exact review")

    by_review = {}

    for outcome in outcomes:
        if type(outcome) is not dict or outcome.get("review_id") in by_review:
            raise ValueError("Invalid or repeated duplicate outcome")

        by_review[outcome.get("review_id")] = outcome

    expected_groups, expected_images, expected_labels = [], [], []

    for review, original in reviews:
        outcome = by_review.get(review.review_id, {})
        status = outcome.get("status")
        representative = outcome.get("representative_id")
        reason = outcome.get("reason")

        if (
            status not in ("resolved", "excluded", "pending")
            or type(reason) is not str
            or not reason.strip()
            or (status == "resolved" and representative not in review.image_ids)
            or (status != "resolved" and representative is not None)
        ):
            raise ValueError("Invalid duplicate outcome state or representative")

        chosen = (
            sorted(labels[representative], key=lambda row: row.annotation_id)
            if representative
            else []
        )
        excluded = sorted(
            key for key in review.image_ids if status != "pending" and key != representative
        )
        decision_id = stable_id(
            "exact-label-application-v1",
            metadata["viewer_ref"]["sha256"],
            metadata["preferences_ref"]["sha256"],
            review.review_id,
            status,
            representative or "",
        )
        expected = {
            "decision_id": decision_id,
            "subject_ref": review.subject_ref,
            "base_artifact_ref": review.base_artifact_ref,
            "image_ids": sorted(review.image_ids),
            "selected_label_image_id": representative,
            "selected_annotation_ids": [row.annotation_id for row in chosen],
            "excluded_image_ids": excluded,
            "excluded_annotation_ids": sorted(
                row.annotation_id for key in excluded for row in labels[key]
            ),
        }

        if any(outcome.get(key) != value for key, value in expected.items()):
            raise ValueError("Duplicate application outcome differs from pinned evidence")

        expected_groups.append(
            DuplicateDecision(
                decision_id,
                tuple(sorted(review.image_ids)),
                "unresolved" if status == "pending" else "exact_duplicate",
                representative,
                original.label_conflict,
                reason,
                original.evidence_ref,
            )
        )
        expected_labels.extend(chosen)

        for key in sorted(review.image_ids):
            action = (
                "hold" if status == "pending" else "retain" if key == representative else "exclude"
            )
            expected_images.append(ImageDecision(key, action, reason, decision_id))

    if (
        tables["duplicate_decisions"] != expected_groups
        or tables["image_decisions"] != expected_images
    ):
        raise ValueError("Duplicate decision tables disagree with outcomes")
    if len(tables["selected_annotations"]) != len(expected_labels) or any(
        not _same_annotation(left, right)
        for left, right in zip(tables["selected_annotations"], expected_labels, strict=True)
    ):
        raise ValueError("Selected duplicate labels are not complete unchanged original sets")

    return {row.image_id: row for row in expected_images}


def _blockers(image, labels, mapped, observations, findings, taxonomy):
    reasons = []

    if image.decode_state != "readable" or not valid_dimensions(image.width, image.height):
        reasons.append("image_not_readable_with_original_dimensions")
    if not image.image_hash or not re.fullmatch(r"[a-fA-F0-9]{64}", image.image_hash):
        reasons.append("image_hash_missing_or_invalid")
    if image.association_state != "associated" or not image.annotation_refs:
        reasons.append("annotation_association_unresolved")
    if not labels:
        reasons.append("no_annotations_not_a_verified_negative")

    counts = Counter()

    for row in labels:
        ref = row.source_ref

        if ref not in image.annotation_refs:
            ref = ref.rsplit("#", 1)[0]

        counts[ref] += 1

    seen = set()

    for _, observation in observations:
        ref = observation.source_ref

        if (
            ref in seen
            or ref not in image.annotation_refs
            or observation.parse_state != "parsed"
            or observation.label_state != "nonempty"
            or type(observation.record_count) is not int
            or observation.record_count <= 0
            or observation.record_count != counts[ref]
        ):
            reasons.append("annotation_observation_incomplete_or_inconsistent")

        seen.add(ref)

    if seen != set(image.annotation_refs):
        reasons.append("annotation_observation_missing")

    for _, finding in findings:
        if finding.severity != "info":
            reasons.append(f"issue:{finding.issue_id}:{finding.code}")

    positives = []

    for original in labels:
        row = mapped[original.annotation_id]

        if not valid_box(row.bbox_xyxy, image.width, image.height):
            reasons.append(f"invalid_geometry:{row.annotation_id}")
        if row.mapping_action == MappingAction.MAP:
            if row.target_class not in taxonomy.values():
                reasons.append(f"unknown_target_class:{row.annotation_id}")
            else:
                positives.append(row)
        elif row.mapping_action != MappingAction.EXCLUDE or row.target_class is not None:
            reasons.append(f"unresolved_mapping:{row.annotation_id}:{row.mapping_action}")

    if not positives:
        reasons.append("no_mapped_positive_not_a_verified_negative")

    return sorted(set(reasons)), positives


def select_export_images(
    root: Path,
    input_artifacts: dict,
    mapped_annotations: Path,
    taxonomy: Path,
    output_dir: Path,
    *,
    duplicate_application: Path | None = None,
) -> Path:
    # Select a provisional positive corpus from explicit immutable inventory evidence.
    root = Path(root).resolve(strict=True)
    output = Path(output_dir).absolute()

    if not root.is_dir() or not output.parent.is_dir():
        raise ValueError("Source root and output parent must exist as directories")
    if os.path.lexists(output):
        raise FileExistsError(f"Destination already exists: {output}")

    output = output.resolve()
    artifacts = validate_review_artifacts(input_artifacts)
    tables = {}

    for role, kind in REVIEW_RECORD_TYPES.items():
        if artifacts[role]["schema_version"] != "1":
            raise ValueError("Selection requires version-1 typed Parquet inputs")

        tables[role] = list(read_records(Path(artifacts[role]["path"]), kind))

    tables["review_items"] = [
        row for row in tables["review_items"] if row.kind == "exact_duplicates"
    ]
    images, labels, observations, findings, reviews = validate_review_records(**tables)
    original = _annotations(tables["annotations"])
    mapped_path = Path(mapped_annotations).resolve(strict=True)
    taxonomy_path = Path(taxonomy).resolve(strict=True)
    mapped_digest, taxonomy_digest = _digest(mapped_path), _digest(taxonomy_path)
    mapped = _annotations(read_records(mapped_path, Annotation))
    targets = load_taxonomy(taxonomy_path)

    if original.keys() != mapped.keys() or any(
        not _same_annotation(row, mapped[key], mapped=True) for key, row in original.items()
    ):
        raise ValueError("Mapped annotations must preserve every original identity, source and box")

    protected = [root, mapped_path.parent, taxonomy_path.parent]
    protected.extend(Path(ref["path"]).parent for ref in artifacts.values())
    applied = {}
    application_ref = None

    if duplicate_application is not None:
        application_path = Path(duplicate_application).resolve(strict=True)
        application_ref = {"path": str(application_path), "sha256": _digest(application_path)}
        applied = _application(application_path, artifacts, reviews, labels)
        protected.append(application_path.parent)

    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("Output must be outside source and input-artifact directories")

    duplicate_members = set()

    for candidate in tables["candidates"]:
        if candidate.method == "sha256":
            duplicate_members.update((candidate.left_image_id, candidate.right_image_id))

    # Equal recorded hashes also require resolution if candidate coverage is incomplete.
    hashes = {}

    for image in images.values():
        if image.image_hash:
            hashes.setdefault(image.image_hash.lower(), set()).add(image.image_id)

    incomplete_hash_resolution = set()

    for members in hashes.values():
        if len(members) > 1:
            duplicate_members.update(members)

            references = {applied[key].decision_ref for key in members if key in applied}

            if any(key not in applied for key in members) or len(references) != 1:
                incomplete_hash_resolution.update(members)

    selection_id = stable_id(
        _VERSION,
        json.dumps(artifacts, sort_keys=True),
        mapped_digest,
        taxonomy_digest,
        application_ref["sha256"] if application_ref else "",
    )
    decisions, effective, evidence = [], [], []

    for key, image in sorted(images.items()):
        intermediate = applied.get(key)
        reasons, positives = _blockers(
            image, labels[key], mapped, observations[key], findings[key], targets
        )

        if intermediate and intermediate.action == "exclude":
            action = "exclude"
            reasons = [f"duplicate_exclusion:{intermediate.decision_ref}", *reasons]
        else:
            if key in incomplete_hash_resolution:
                reasons.append("exact_hash_bucket_resolution_incomplete")
            if key in duplicate_members and intermediate is None:
                reasons.append("exact_duplicate_resolution_missing")
            elif intermediate and intermediate.action == "hold":
                reasons.append(f"duplicate_review_pending:{intermediate.decision_ref}")

            action = "hold" if reasons else "retain"

        if action == "retain":
            effective.extend(sorted(positives, key=lambda row: row.annotation_id))
            reasons = ["provisional_positive_technically_eligible_semantics_unverified"]

        decision_ref = stable_id(selection_id, key)
        decisions.append(ImageDecision(key, action, "; ".join(reasons), decision_ref))
        evidence.append(
            {
                "image_id": key,
                "decision_ref": decision_ref,
                "reasons": reasons,
                "duplicate_decision_ref": intermediate.decision_ref if intermediate else None,
                "annotation_ids": sorted(row.annotation_id for row in labels[key]),
                "export_annotation_ids": sorted(row.annotation_id for row in positives)
                if action == "retain"
                else [],
                "issue_ids": [row.issue_id for _, row in findings[key]],
            }
        )

    validate_review_artifacts(artifacts)

    if _digest(mapped_path) != mapped_digest or _digest(taxonomy_path) != taxonomy_digest:
        raise ValueError("Mapping or taxonomy changed during selection")
    if application_ref and _digest(application_path) != application_ref["sha256"]:
        raise ValueError("Duplicate application changed during selection")

    output.mkdir()
    outputs = {}

    for name, rows, kind in (
        ("image_decisions", decisions, ImageDecision),
        ("annotations_effective", effective, Annotation),
    ):
        path = output / f"{name}.parquet"
        write_records(path, rows, kind)
        outputs[name] = {
            "path": path.name,
            "sha256": _digest(path),
            "record_type": kind.__name__,
            "schema_version": "1",
            "record_count": len(rows),
        }

    metadata = {
        "schema_version": 1,
        "provisional": True,
        "producer": _VERSION,
        "producer_sha256": _digest(Path(__file__)),
        "selection_id": selection_id,
        "input_artifacts": artifacts,
        "manifest_ref": artifacts["images"],
        "mapped_annotations_ref": {"path": str(mapped_path), "sha256": mapped_digest},
        "taxonomy_ref": {"path": str(taxonomy_path), "sha256": taxonomy_digest},
        "duplicate_application_ref": application_ref,
        "outputs": outputs,
        "counts": {
            action: sum(row.action == action for row in decisions)
            for action in ("retain", "hold", "exclude")
        },
        "evidence": evidence,
        "deferred_stages": ["scene_grouping", "negative_identification", "motorcycle_correction"],
        "quality_approval": False,
        "limitations": [
            "Technical positive eligibility does not certify semantic completeness or negatives",
            "Motorcycle labels remain uncorrected; motorcycle-plus-rider compliance is unverified",
            "Scene independence and final-test readiness are not established",
            "Selection uses inspected inventory evidence; source bytes must remain unchanged",
        ],
    }
    write_json(output / "selection.json", metadata)
    return output / "selection.json"
