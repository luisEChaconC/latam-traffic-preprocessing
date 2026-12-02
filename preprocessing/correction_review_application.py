import hashlib
import json
from pathlib import Path

from .contracts import (
    Annotation,
    AnnotationChange,
    CorrectionEvidence,
    CorrectionProposal,
    ImageRecord,
    ReviewDecision,
    ReviewItem,
)
from .correction_reporting import build_correction_report
from .corrections import apply_review_decisions
from .storage import write_json, write_records
from .viewers.correction_review_viewer.correction_review_viewer import (
    _ASSETS,
    _json_bytes,
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON property: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _read_json(path: Path):
    try:
        return json.loads(
            Path(path).read_bytes().decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON file {path}: {exc}") from exc


def load_correction_review_decisions(
    bundle_path: Path,
    decisions_path: Path,
    *,
    expected_base_annotations_ref: str,
) -> list[ReviewDecision]:
    from jsonschema import Draft202012Validator

    bundle = _read_json(bundle_path)
    document = _read_json(decisions_path)

    if type(bundle) is not dict:
        raise ValueError("Invalid correction review bundle")

    snapshot_fields = ("title", "base_revision", "images", "cases")
    if "pilot_controls" in bundle:
        snapshot_fields += ("pilot_controls",)
    if any(field not in bundle for field in snapshot_fields):
        raise ValueError("Correction review bundle is missing snapshot fields")

    snapshot = {field: bundle[field] for field in snapshot_fields}
    expected_snapshot_id = hashlib.sha256(_json_bytes(snapshot)).hexdigest()
    if bundle.get("snapshot_id") != expected_snapshot_id:
        raise ValueError("Correction review bundle snapshot digest mismatch")

    if bundle["base_revision"] != expected_base_annotations_ref:
        raise ValueError("Correction review bundle refers to a different annotation base")

    schema = _read_json(_ASSETS / "correction_review_decisions.schema.json")
    error = next(Draft202012Validator(schema).iter_errors(document), None)
    if error:
        raise ValueError(
            f"Invalid decisions JSON at {error.json_path}: {error.message}"
        )

    if (
        document["base_revision"] != bundle["base_revision"]
        or document["viewer_snapshot_id"] != bundle["snapshot_id"]
        or document["session_id"] != bundle.get("session_id")
    ):
        raise ValueError("Decisions do not match this bundle, session or base")

    cases = bundle["cases"]
    if type(cases) is not list:
        raise ValueError("Correction review bundle has invalid cases")

    known_reviews = {
        case["review_id"]
        for case in cases
        if type(case) is dict and type(case.get("review_id")) is str
    }
    if len(known_reviews) != len(cases):
        raise ValueError("Correction review bundle has missing or duplicate review IDs")

    decisions = []
    decision_ids = set()
    review_ids = set()

    for item in document["decisions"]:
        if item["review_id"] not in known_reviews:
            raise ValueError(f"Decision references unknown review {item['review_id']}")
        if item["base_artifact_ref"] != expected_base_annotations_ref:
            raise ValueError(f"Decision {item['decision_id']} has a stale base")
        if (
            item["decision_id"] in decision_ids
            or item["review_id"] in review_ids
        ):
            raise ValueError("Decisions contain duplicate IDs")

        decision_ids.add(item["decision_id"])
        review_ids.add(item["review_id"])
        decisions.append(ReviewDecision(**item))

    return decisions

def apply_correction_review(
    bundle_path: Path,
    decisions_path: Path,
    annotations: list[Annotation],
    images: list[ImageRecord],
    proposals: list[CorrectionProposal],
    reviews: list[ReviewItem],
    *,
    expected_base_annotations_ref: str,
) -> tuple[list[Annotation], list[AnnotationChange], list[ReviewDecision]]:
    decisions = load_correction_review_decisions(
        bundle_path,
        decisions_path,
        expected_base_annotations_ref=expected_base_annotations_ref,
    )
    effective, changes = apply_review_decisions(
        annotations,
        images,
        proposals,
        reviews,
        decisions,
        base_annotations_ref=expected_base_annotations_ref,
    )
    return effective, changes, decisions

def _file_sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _change_json(change: AnnotationChange) -> dict:
    return {
        "change_id": change.change_id,
        "image_id": change.image_id,
        "base_annotations_ref": change.base_annotations_ref,
        "parent_annotation_ids": list(change.parent_annotation_ids),
        "rule_id": change.rule_id,
        "decision_ref": change.decision_ref,
        "replacement_annotations": [
            {
                "annotation_id": row.annotation_id,
                "image_id": row.image_id,
                "source_ref": row.source_ref,
                "raw_class_id": row.raw_class_id,
                "raw_class_name": row.raw_class_name,
                "bbox_xyxy": list(row.bbox_xyxy),
                "target_class": row.target_class,
                "mapping_action": row.mapping_action.value,
            }
            for row in change.replacement_annotations
        ],
    }


def publish_correction_review(
    bundle_path: Path,
    decisions_path: Path,
    annotations: list[Annotation],
    images: list[ImageRecord],
    proposals: list[CorrectionProposal],
    reviews: list[ReviewItem],
    evidence: list[CorrectionEvidence],
    output_dir: Path,
    *,
    expected_base_annotations_ref: str,
    base_annotations_input_ref: dict,
    source_root: Path,
    lineage: dict | None = None,
) -> dict:
    bundle_path = Path(bundle_path)
    decisions_path = Path(decisions_path)
    output_dir = Path(output_dir)

    if (
        type(base_annotations_input_ref) is not dict
        or type(base_annotations_input_ref.get("path")) is not str
        or not Path(base_annotations_input_ref["path"]).is_absolute()
        or type(base_annotations_input_ref.get("sha256")) is not str
    ):
        raise ValueError("A pinned base annotation input reference is required")

    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")

    input_dirs = {
        bundle_path.resolve().parent,
        decisions_path.resolve().parent,
    }
    if any(output_dir.resolve().is_relative_to(path) for path in input_dirs):
        raise ValueError("Output must be outside the review input directories")

    effective, changes, decisions = apply_correction_review(
        bundle_path,
        decisions_path,
        annotations,
        images,
        proposals,
        reviews,
        expected_base_annotations_ref=expected_base_annotations_ref,
    )

    bundle = _read_json(bundle_path)
    decisions_sha256 = _file_sha256(decisions_path)
    revision = hashlib.sha256(
        (
            f"{expected_base_annotations_ref}\0"
            f"{bundle['snapshot_id']}\0{decisions_sha256}"
        ).encode("utf-8")
    ).hexdigest()

    decided_reviews = {
        decision.review_id
        for decision in decisions
        if decision.outcome in ("accept", "reject")
    }
    pending_reviews = [
        review for review in reviews if review.review_id not in decided_reviews
    ]
    edited_review_ids = set()
    if lineage is not None:
        supplied_edited_ids = lineage.get("edited_review_ids", [])
        if (
            type(supplied_edited_ids) is not list
            or any(type(review_id) is not str for review_id in supplied_edited_ids)
            or len(supplied_edited_ids) != len(set(supplied_edited_ids))
        ):
            raise ValueError("Lineage has invalid edited review IDs")
        edited_review_ids = set(supplied_edited_ids)
    correction_report = build_correction_report(
        revision,
        annotations,
        effective,
        images,
        proposals,
        evidence,
        reviews,
        decisions,
        changes,
        edited_review_ids=edited_review_ids,
    )

    output_dir.mkdir(parents=True)
    write_records(
        output_dir / "base_annotations.parquet",
        annotations,
        Annotation,
    )
    write_records(output_dir / "effective_annotations.parquet", effective, Annotation)
    write_records(output_dir / "correction_proposals.parquet", proposals, CorrectionProposal)
    write_records(output_dir / "correction_evidence.parquet", evidence, CorrectionEvidence)
    write_records(output_dir / "review_items.parquet", reviews, ReviewItem)
    write_records(output_dir / "pending_reviews.parquet", pending_reviews, ReviewItem)
    write_records(output_dir / "review_decisions.parquet", decisions, ReviewDecision)
    write_json(
        output_dir / "annotation_changes.json",
        {
            "schema": "correction-annotation-changes",
            "schema_version": 1,
            "changes": [_change_json(change) for change in changes],
        },
    )
    write_json(output_dir / "correction_report.json", correction_report)

    counts = {
        "base_annotations.parquet": len(annotations),
        "effective_annotations.parquet": len(effective),
        "correction_proposals.parquet": len(proposals),
        "correction_evidence.parquet": len(evidence),
        "review_items.parquet": len(reviews),
        "pending_reviews.parquet": len(pending_reviews),
        "review_decisions.parquet": len(decisions),
        "annotation_changes.json": len(changes),
        "correction_report.json": sum(
            len(dataset["by_target_class"])
            for dataset in correction_report["by_dataset"]
        ),
    }
    artifacts = {
        name: {
            "sha256": _file_sha256(output_dir / name),
            "records": count,
        }
        for name, count in counts.items()
    }

    application_manifest = {
        "schema": "correction-application",
        "schema_version": 1,
        "revision": revision,
        "base_annotations_ref": expected_base_annotations_ref,
        "base_annotations_input_ref": base_annotations_input_ref,
        "source_root": str(Path(source_root).resolve(strict=True)),
        "viewer_snapshot_id": bundle["snapshot_id"],
        "decisions_sha256": decisions_sha256,
        "review_complete": not pending_reviews,
        "counts": {
            "accepted_changes": len(changes),
            "pending_reviews": len(pending_reviews),
        },
        "artifacts": artifacts,
    }
    if lineage is not None:
        application_manifest["lineage"] = lineage

    write_json(output_dir / "application_manifest.json", application_manifest)

    return {
        "revision": revision,
        "review_complete": not pending_reviews,
        "accepted_changes": len(changes),
        "pending_reviews": len(pending_reviews),
        "report": str(output_dir / "correction_report.json"),
    }