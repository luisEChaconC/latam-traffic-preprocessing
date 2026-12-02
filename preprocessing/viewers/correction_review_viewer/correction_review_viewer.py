import hashlib
import html
import io
import json
import uuid
from pathlib import Path

from PIL import Image

from ...contracts import (
    Annotation,
    CorrectionEvidence,
    CorrectionProposal,
    ImageRecord,
    ReviewItem,
)
from ...utils import open_source_file

_ASSETS = Path(__file__).parent


def _json_bytes(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _make_page(title: str, bundle: dict) -> bytes:
    payload = _json_bytes(bundle).decode("utf-8")
    payload = (
        payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    template = (_ASSETS / "index.template.html").read_text(encoding="utf-8")
    page = template.replace("@@TITLE@@", html.escape(title, quote=True))
    page = page.replace("@@BUNDLE@@", payload)
    return page.encode("utf-8")


def export_correction_review(
    root: Path,
    images: list[ImageRecord],
    annotations: list[Annotation],
    proposals: list[CorrectionProposal],
    review_items: list[ReviewItem],
    evidence: list[CorrectionEvidence],
    output: Path,
    *,
    base_annotations_ref: str,
    title: str = "Revisión de correcciones",
    allow_cvat_edit: bool = True,
    pilot_controls: list[dict[str, str]] | None = None,
) -> dict:
    root = Path(root).resolve(strict=True)
    output = Path(output)

    if not base_annotations_ref.strip():
        raise ValueError("A pinned base annotation reference is required")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Destination already exists: {output}")
    if output.resolve().is_relative_to(root):
        raise ValueError("Viewer output must be outside the image source root")

    images_by_id = {row.image_id: row for row in images}
    annotations_by_id = {row.annotation_id: row for row in annotations}
    proposals_by_review = {row.review_id: row for row in proposals}

    if len(images_by_id) != len(images):
        raise ValueError("Image manifest contains duplicate image IDs")
    if len(annotations_by_id) != len(annotations):
        raise ValueError("Annotations contain duplicate annotation IDs")
    if len(proposals_by_review) != len(proposals):
        raise ValueError("Proposals contain duplicate review IDs")

    image_ids = set()
    for review in review_items:
        if len(review.image_ids) != 1:
            raise ValueError(f"Review must refer to exactly one image: {review.review_id}")
        image_ids.add(review.image_ids[0])

    normalized_controls = []
    seen_control_images = set()
    for control in pilot_controls or []:
        image_id = control.get("image_id")
        if (
            type(image_id) is not str
            or not image_id.strip()
            or image_id not in images_by_id
            or image_id in seen_control_images
            or type(control.get("outcome")) is not str
            or not control["outcome"].strip()
        ):
            raise ValueError("Pilot controls must reference unique known images and outcomes")
        seen_control_images.add(image_id)
        normalized_controls.append({
            "image_id": image_id,
            "source_image_id": str(control.get("source_image_id", image_id)),
            "dataset": str(control.get("dataset", "")),
            "outcome": control["outcome"],
            "note": str(control.get("note", "")),
        })
        image_ids.add(image_id)

    evidence_by_proposal = {}
    for row in evidence:
        if row.proposal_id is not None:
            evidence_by_proposal.setdefault(row.proposal_id, []).append(row)

    output.mkdir(parents=True)
    (output / "previews").mkdir()

    image_payload = {}
    for image_id in sorted(image_ids):
        image = images_by_id.get(image_id)
        if image is None:
            raise ValueError(f"Review references unknown image: {image_id}")

        preview = None
        preview_error = None
        current_hash = None

        try:
            if (
                image.decode_state != "readable"
                or not image.image_hash
                or not image.width
                or not image.height
            ):
                raise ValueError("Image is unreadable or lacks pinned metadata")

            with open_source_file(root, image.image_path) as stream:
                image_bytes = stream.read()
            current_hash = hashlib.sha256(image_bytes).hexdigest()
            if current_hash.lower() != image.image_hash.lower():
                raise ValueError("Image content differs from the manifest")

            with Image.open(io.BytesIO(image_bytes)) as opened:
                if opened.size != (image.width, image.height):
                    raise ValueError("Image dimensions differ from the manifest")
                resized = opened.convert("RGB")
                resized.thumbnail((960, 720))
                buffer = io.BytesIO()
                resized.save(buffer, format="JPEG", quality=88, optimize=True)

            preview_name = hashlib.sha256(image_id.encode("utf-8")).hexdigest() + ".jpg"
            (output / "previews" / preview_name).write_bytes(buffer.getvalue())
            preview = f"previews/{preview_name}"
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            preview_error = str(exc)

        image_payload[image_id] = {
            "dataset_id": image.dataset_id,
            "image_path": image.image_path,
            "width": image.width,
            "height": image.height,
            "image_sha256": image.image_hash,
            "current_image_sha256": current_hash,
            "preview": preview,
            "preview_error": preview_error,
        }

    cases = []
    seen_reviews = set()

    for review in review_items:
        proposal = proposals_by_review.get(review.review_id)
        if proposal is None:
            raise ValueError(f"Review has no matching proposal: {review.review_id}")
        if (
            review.review_id in seen_reviews
            or review.kind != "motorcycle_bicycle_correction"
            or review.base_artifact_ref != base_annotations_ref
            or review.subject_ref != proposal.proposal_id
            or review.image_ids != (proposal.image_id,)
            or set(review.annotation_ids) != set(proposal.parent_annotation_ids)
        ):
            raise ValueError(f"Review does not match proposal {proposal.proposal_id}")

        seen_reviews.add(review.review_id)
        parents = []

        for annotation_id in proposal.parent_annotation_ids:
            parent = annotations_by_id.get(annotation_id)
            if parent is None or parent.image_id != proposal.image_id:
                raise ValueError(
                    f"Missing or cross-image parent annotation: {annotation_id}"
                )
            parents.append({
                "annotation_id": parent.annotation_id,
                "target_class": parent.target_class,
                "bbox_xyxy": list(parent.bbox_xyxy),
            })

        cases.append({
            "review_id": review.review_id,
            "proposal_id": proposal.proposal_id,
            "image_id": proposal.image_id,
            "state": proposal.state,
            "reason": proposal.reason,
            "target_class": proposal.target_class,
            "bbox_xyxy": (
                list(proposal.bbox_xyxy) if proposal.bbox_xyxy is not None else None
            ),
            "parents": parents,
            "allow_cvat_edit": allow_cvat_edit,
            "evidence": [
                {
                    "vehicle_annotation_id": row.vehicle_annotation_id,
                    "person_annotation_id": row.person_annotation_id,
                    "intersection_over_person_area": row.intersection_over_person_area,
                    "normalized_center_distance": row.normalized_center_distance,
                    "person_vehicle_height_ratio": row.person_vehicle_height_ratio,
                    "relative_vertical_position": row.relative_vertical_position,
                    "state": row.state,
                }
                for row in evidence_by_proposal.get(proposal.proposal_id, [])
            ],
        })

    if seen_reviews != set(proposals_by_review):
        raise ValueError("Every proposal must have exactly one review item")

    snapshot = {
        "title": title,
        "base_revision": base_annotations_ref,
        "images": image_payload,
        "cases": cases,
        "pilot_controls": normalized_controls,
    }
    snapshot_id = hashlib.sha256(_json_bytes(snapshot)).hexdigest()
    bundle = {
        **snapshot,
        "snapshot_id": snapshot_id,
        "session_id": str(uuid.uuid4()),
    }

    (output / "bundle.json").write_bytes(_json_bytes(bundle))
    (output / "index.html").write_bytes(_make_page(title, bundle))

    for name in (
        "correction_review_viewer.css",
        "correction_review_viewer.js",
        "correction_review_decisions.schema.json",
    ):
        (output / name).write_bytes((_ASSETS / name).read_bytes())

    return {
        "output": str(output),
        "snapshot_id": snapshot_id,
        "cases": len(cases),
        "previews": sum(row["preview"] is not None for row in image_payload.values()),
    }