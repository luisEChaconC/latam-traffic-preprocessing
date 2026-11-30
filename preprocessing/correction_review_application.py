import hashlib
import json
from pathlib import Path

from .contracts import (
    Annotation,
    AnnotationChange,
    CorrectionProposal,
    ImageRecord,
    ReviewDecision,
    ReviewItem,
)
from .corrections import apply_review_decisions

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
