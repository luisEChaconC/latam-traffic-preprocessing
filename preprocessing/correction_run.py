import hashlib
import json
from pathlib import Path
from .utils import stable_id

from .correction_review_application import (
    load_correction_review_decisions,
    publish_correction_review,
)

from .contracts import (
    Annotation,
    AnnotationChange,
    CorrectionEvidence,
    CorrectionProposal,
    ImageRecord,
    MappingAction,
    ReviewItem,
)
from .corrections import load_correction_policy, propose_changes
from .storage import read_records, write_json, write_records
from .viewers.correction_review_viewer import export_correction_review


def _file_ref(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}

def _load_verified_run(run_dir: Path) -> tuple[dict, dict[str, Path], Path]:
    run_dir = Path(run_dir).resolve(strict=True)

    try:
        manifest = json.loads(
            (run_dir / "proposal_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid correction proposal manifest: {exc}") from exc

    if (
        type(manifest) is not dict
        or manifest.get("schema") != "correction-proposal-run"
        or manifest.get("schema_version") != 1
        or manifest.get("state") != "review_ready"
        or type(manifest.get("source_root")) is not str
        or type(manifest.get("base_annotations_ref")) is not str
        or type(manifest.get("inputs")) is not dict
        or type(manifest.get("artifacts")) is not dict
    ):
        raise ValueError("Invalid correction proposal manifest")

    source_root = Path(manifest["source_root"]).resolve(strict=True)
    input_paths = {}

    for name in ("images", "annotations", "policy"):
        reference = manifest["inputs"].get(name)
        if (
            type(reference) is not dict
            or type(reference.get("path")) is not str
            or type(reference.get("sha256")) is not str
        ):
            raise ValueError(f"Missing pinned {name} input reference")

        input_path = Path(reference["path"]).resolve(strict=True)
        if _file_ref(input_path)["sha256"] != reference["sha256"]:
            raise ValueError(f"Pinned {name} input has changed")
        input_paths[name] = input_path

    for relative_path, reference in manifest["artifacts"].items():
        if (
            type(relative_path) is not str
            or type(reference) is not dict
            or type(reference.get("sha256")) is not str
        ):
            raise ValueError("Invalid correction run artifact reference")

        artifact_path = (run_dir / relative_path).resolve(strict=True)
        if not artifact_path.is_relative_to(run_dir):
            raise ValueError("Correction artifact path escapes the run directory")
        if _file_ref(artifact_path)["sha256"] != reference["sha256"]:
            raise ValueError(f"Correction run artifact has changed: {relative_path}")

    return manifest, input_paths, source_root

def export_correction_run(
    root: Path,
    images_path: Path,
    annotations_path: Path,
    policy_path: Path,
    output_dir: Path,
    *,
    base_annotations_ref: str,
    title: str = "Revisión de correcciones",
) -> dict:
    root = Path(root).resolve(strict=True)
    output_dir = Path(output_dir)

    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")
    if output_dir.resolve().is_relative_to(root):
        raise ValueError("Correction output must be outside the image source root")

    images = list(read_records(images_path, ImageRecord))
    annotations = list(read_records(annotations_path, Annotation))
    policy = load_correction_policy(policy_path)

    proposals, reviews, evidence = propose_changes(
        root,
        images,
        annotations,
        policy,
        base_annotations_ref=base_annotations_ref,
    )

    output_dir.mkdir(parents=True)
    write_records(output_dir / "correction_proposals.parquet", proposals, CorrectionProposal)
    write_records(output_dir / "correction_reviews.parquet", reviews, ReviewItem)
    write_records(output_dir / "correction_evidence.parquet", evidence, CorrectionEvidence)

    viewer = export_correction_review(
        root,
        images,
        annotations,
        proposals,
        reviews,
        evidence,
        output_dir / "viewer",
        base_annotations_ref=base_annotations_ref,
        title=title,
    )

    artifacts = {}
    for path in sorted(item for item in output_dir.rglob("*") if item.is_file()):
        artifacts[str(path.relative_to(output_dir))] = _file_ref(path)

    write_json(
        output_dir / "proposal_manifest.json",
        {
            "schema": "correction-proposal-run",
            "schema_version": 1,
            "state": "review_ready",
            "source_root": str(root),
            "base_annotations_ref": base_annotations_ref,
            "policy_revision": policy["revision"],
            "inputs": {
                "images": _file_ref(images_path),
                "annotations": _file_ref(annotations_path),
                "policy": _file_ref(policy_path),
            },
            "counts": {
                "images": len(images),
                "annotations": len(annotations),
                "proposals": len(proposals),
                "reviews": len(reviews),
                "evidence": len(evidence),
            },
            "viewer": viewer,
            "artifacts": artifacts,
        },
    )

    return {
        "state": "review_ready",
        "output": str(output_dir),
        "proposals": len(proposals),
        "reviews": len(reviews),
        "viewer": str(output_dir / "viewer" / "index.html"),
    }

def apply_correction_run(
    run_dir: Path,
    decisions_path: Path,
    output_dir: Path,
) -> dict:
    run_dir = Path(run_dir).resolve(strict=True)
    output_dir = Path(output_dir)

    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")

    manifest, input_paths, source_root = _load_verified_run(run_dir)
    if (
        output_dir.resolve().is_relative_to(run_dir)
        or output_dir.resolve().is_relative_to(source_root)
    ):
        raise ValueError("Applied output must be outside the run and image source roots")     

    return publish_correction_review(
        run_dir / "viewer" / "bundle.json",
        decisions_path,
        list(read_records(input_paths["annotations"], Annotation)),
        list(read_records(input_paths["images"], ImageRecord)),
        list(read_records(run_dir / "correction_proposals.parquet", CorrectionProposal)),
        list(read_records(run_dir / "correction_reviews.parquet", ReviewItem)),
        list(read_records(run_dir / "correction_evidence.parquet", CorrectionEvidence)),
        output_dir,
        expected_base_annotations_ref=manifest["base_annotations_ref"],
    )
    
def export_correction_cvat_request(
    run_dir: Path,
    decisions_path: Path,
    mapping_path: Path,
    request_path: Path,
) -> Path:
    run_dir = Path(run_dir).resolve(strict=True)
    manifest, input_paths, source_root = _load_verified_run(run_dir)

    decisions_path = Path(decisions_path).resolve(strict=True)
    mapping_path = Path(mapping_path).resolve(strict=True)
    request_path = Path(request_path)

    if request_path.exists() or request_path.is_symlink():
        raise FileExistsError(f"Destination already exists: {request_path}")
    request_path = request_path.resolve()

    protected = [
        run_dir,
        source_root,
        decisions_path.parent,
        mapping_path.parent,
        *(path.parent for path in input_paths.values()),
    ]
    if any(request_path.is_relative_to(path) for path in protected):
        raise ValueError("CVAT request must be outside run and input directories")

    base_ref = str(input_paths["annotations"])
    if manifest["base_annotations_ref"] != base_ref:
        raise ValueError(
            "CVAT export requires --base-annotations-ref to equal the "
            "absolute annotations input path; export a new correction run"
        )

    decisions = load_correction_review_decisions(
        run_dir / "viewer" / "bundle.json",
        decisions_path,
        expected_base_annotations_ref=base_ref,
    )
    edit_decisions = sorted(
        (decision for decision in decisions if decision.outcome == "edit"),
        key=lambda decision: decision.review_id,
    )
    if not edit_decisions:
        raise ValueError("No edit decisions are available for CVAT export")

    reviews = list(read_records(run_dir / "correction_reviews.parquet", ReviewItem))
    proposals = list(
        read_records(run_dir / "correction_proposals.parquet", CorrectionProposal)
    )
    annotations = list(read_records(input_paths["annotations"], Annotation))

    reviews_by_id = {review.review_id: review for review in reviews}
    proposals_by_review = {proposal.review_id: proposal for proposal in proposals}
    annotations_by_id = {
        annotation.annotation_id: annotation for annotation in annotations
    }

    if (
        len(reviews_by_id) != len(reviews)
        or len(proposals_by_review) != len(proposals)
        or len(annotations_by_id) != len(annotations)
    ):
        raise ValueError("Correction run contains duplicate record IDs")

    changes = []
    selected_reviews = []

    for decision in edit_decisions:
        review = reviews_by_id.get(decision.review_id)
        proposal = proposals_by_review.get(decision.review_id)

        if (
            review is None
            or proposal is None
            or review.subject_ref != proposal.proposal_id
            or proposal.review_id != review.review_id
            or review.base_artifact_ref != base_ref
            or review.image_ids != (proposal.image_id,)
            or set(review.annotation_ids) != set(proposal.parent_annotation_ids)
            or len(review.annotation_ids) != len(proposal.parent_annotation_ids)
            or proposal.state != "proposed"
            or proposal.target_class is None
            or proposal.bbox_xyxy is None
            or proposal.rule_id is None
            or not proposal.parent_annotation_ids
            or len(set(proposal.parent_annotation_ids))
            != len(proposal.parent_annotation_ids)
        ):
            raise ValueError(
                f"Edit decision {decision.decision_id} has no matching "
                "exportable proposal"
            )

        try:
            parents = [
                annotations_by_id[annotation_id]
                for annotation_id in proposal.parent_annotation_ids
            ]
        except KeyError as exc:
            raise ValueError(
                f"Proposal references missing annotation {exc.args[0]}"
            ) from exc

        if any(parent.image_id != proposal.image_id for parent in parents):
            raise ValueError("Proposal contains a parent from another image")

        vehicles = [
            parent
            for parent in parents
            if parent.target_class in ("motorcycle", "bicycle")
        ]
        if (
            len(vehicles) != 1
            or not any(parent.target_class == "person" for parent in parents)
            or any(
                parent.target_class not in ("motorcycle", "bicycle", "person")
                for parent in parents
            )
            or proposal.target_class != vehicles[0].target_class
        ):
            raise ValueError("Edit proposal is not a valid vehicle-occupant correction")

        replacement = Annotation(
            annotation_id=stable_id(
                "motorcycle-bicycle-proposal-replacement-v1",
                proposal.proposal_id,
            ),
            image_id=proposal.image_id,
            source_ref=f"derived:correction:{proposal.proposal_id}:0",
            raw_class_id=None,
            raw_class_name=None,
            bbox_xyxy=proposal.bbox_xyxy,
            target_class=proposal.target_class,
            mapping_action=MappingAction.MAP,
        )

        changes.append(
            AnnotationChange(
                # The adapter joins review.subject_ref to change_id.
                change_id=proposal.proposal_id,
                image_id=proposal.image_id,
                base_annotations_ref=base_ref,
                parent_annotation_ids=proposal.parent_annotation_ids,
                replacement_annotations=(replacement,),
                rule_id=proposal.rule_id,
                decision_ref=decision.decision_id,
            )
        )
        selected_reviews.append(review)

    request = {
        "version": 1,
        "source_root": manifest["source_root"],
        "image_manifest_ref": manifest["inputs"]["images"],
        "base_annotations_ref": manifest["inputs"]["annotations"],
        "mapping_ref": _file_ref(mapping_path),
        "review_cases": [
            {
                "review_id": review.review_id,
                "kind": review.kind,
                "image_ids": list(review.image_ids),
                "annotation_ids": list(review.annotation_ids),
                "subject_ref": review.subject_ref,
                "base_artifact_ref": review.base_artifact_ref,
                "reason": review.reason,
            }
            for review in selected_reviews
        ],
        "proposal_evidence": [
            {
                "change_id": change.change_id,
                "image_id": change.image_id,
                "base_annotations_ref": change.base_annotations_ref,
                "parent_annotation_ids": list(change.parent_annotation_ids),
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
                "rule_id": change.rule_id,
                "decision_ref": change.decision_ref,
            }
            for change in changes
        ],
        "decisions": [
            {
                "decision_id": decision.decision_id,
                "review_id": decision.review_id,
                "base_artifact_ref": decision.base_artifact_ref,
                "outcome": decision.outcome,
                "actor": decision.actor,
                "payload_ref": decision.payload_ref,
                "reason": decision.reason,
            }
            for decision in edit_decisions
        ],
    }

    request_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(request_path, request)
    return request_path