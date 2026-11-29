"""Build a self-contained, read-only scene review bundle from PR 1 artifacts."""

import hashlib
import html
import io
import json
import os
import re
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from ...contracts import Issue, ReviewItem, SceneAssignment
from ...scenes import file_digest, retained_images, scene_id_for
from ...storage import read_records
from ...utils import source_path

_ASSETS = Path(__file__).parent
_ARTIFACTS = (
    "scene_assignments.parquet",
    "scene_review_items.parquet",
    "scene_issues.parquet",
    "scene_evidence.json",
)


def _write_new(path: Path, data: bytes) -> None:
    """Write atomically without replacing an existing bundle file."""
    fd, temporary = tempfile.mkstemp(prefix=".scene-viewer-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def _html_document(title: str, bundle: dict) -> bytes:
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    safe_title = html.escape(title, quote=True)
    template = (_ASSETS / "index.template.html").read_text(encoding="utf-8")
    replacements = {"@@TITLE@@": safe_title, "@@BUNDLE@@": payload}
    page = re.sub(r"@@TITLE@@|@@BUNDLE@@", lambda match: replacements[match[0]], template)
    return page.encode("utf-8")


def scene_review_flags(groups, reviews, evidence):
    by_scene = {}
    for review in reviews:
        if review.subject_ref in groups:
            by_scene.setdefault(review.subject_ref, []).append(
                {"reason": review.reason, "review_id": review.review_id}
            )
    for key, reasons in evidence.get("review_reasons", {}).items():
        if key in groups:
            entries = by_scene.setdefault(key, [])
            existing = {entry["reason"] for entry in entries}
            entries.extend(
                {"reason": reason, "review_id": None}
                for reason in reasons
                if reason not in existing
            )
    return by_scene


def export_scene_review(
    root: Path,
    manifest: Path,
    selection: Path,
    grouping: Path,
    output: Path,
    *,
    title: str = "Revisión de escenas",
    max_preview_size: tuple[int, int] = (720, 540),
) -> dict:
    """Export PR 1 scene groups and retained images to a local review package.

    This function does not recompute group assignments, alter source files, or
    apply browser decisions. ``output`` must be a fresh directory.
    """
    root, manifest, selection, grouping, output = map(
        Path, (root, manifest, selection, grouping, output)
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Destination already exists: {output}")
    if any(output.resolve().is_relative_to(path.resolve()) for path in (root, grouping)):
        raise ValueError("Viewer output must be outside the source and grouping directories")
    if min(max_preview_size) < 1:
        raise ValueError("Preview dimensions must be positive")

    run_path = grouping / "scene_run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if (
        not isinstance(run, dict)
        or run.get("schema_version") != 1
        or run.get("state") != "complete"
        or run.get("automatic_acceptance") != "disabled_pending_audit"
        or not isinstance(run.get("revision"), str)
        or not run["revision"].strip()
        or not isinstance(run.get("artifact_sha256"), dict)
    ):
        raise ValueError("Grouping run is not a complete supported PR 1 artifact")

    artifact_hashes = {}
    for name in _ARTIFACTS:
        path = grouping / name
        if run["artifact_sha256"].get(name) != file_digest(path):
            raise ValueError(f"Grouping artifact digest mismatch: {name}")
        artifact_hashes[name] = file_digest(path)
    viewer_assets = {
        name: hashlib.sha256((_ASSETS / name).read_bytes()).hexdigest()
        for name in (
            "scene_review_viewer.css",
            "scene_review_viewer.js",
            "scene_review_decisions.schema.json",
            "index.template.html",
        )
    }
    if run.get("input_sha256", {}).get("manifest") != file_digest(manifest) or run.get(
        "input_sha256", {}
    ).get("selection") != file_digest(selection):
        raise ValueError("Grouping run does not match the supplied manifest and selection")

    images = retained_images(manifest, selection)
    image_map = {row.image_id: row for row in images}
    assignments = list(read_records(grouping / _ARTIFACTS[0], SceneAssignment))
    reviews = list(read_records(grouping / _ARTIFACTS[1], ReviewItem))
    list(read_records(grouping / _ARTIFACTS[2], Issue))
    evidence = json.loads((grouping / _ARTIFACTS[3]).read_text(encoding="utf-8"))
    if not isinstance(evidence, dict) or not all(
        isinstance(evidence.get(key), dict) for key in ("images", "groups", "candidate_neighbors")
    ):
        raise ValueError("Invalid scene evidence structure")

    assignment_map = {row.image_id: row for row in assignments}
    groups = evidence["groups"]
    if (
        len(assignments) != len(assignment_map)
        or assignment_map.keys() != image_map.keys()
        or evidence["images"].keys() != image_map.keys()
        or any(
            (
                row.review_state not in ("proposed", "reviewed")
                if row.scene_id is not None
                else row.review_state != "unresolved"
            )
            or row.method != run.get("method")
            for row in assignments
        )
    ):
        raise ValueError("Assignments and evidence must cover the retained selection exactly once")
    seen = set()
    member_scene = {}
    for scene_id, members in groups.items():
        if (
            not isinstance(members, list)
            or not members
            or any(not isinstance(member, str) or not member for member in members)
            or len(members) != len(set(members))
            or not set(members) <= image_map.keys()
            or scene_id_for(members) != scene_id
            or seen.intersection(members)
        ):
            raise ValueError(f"Invalid or overlapping scene membership: {scene_id}")
        seen.update(members)
        member_scene.update(dict.fromkeys(members, scene_id))
    assigned_ids = {row.image_id for row in assignments if row.scene_id is not None}
    if seen != assigned_ids:
        raise ValueError("Scene groups must exactly cover assigned retained images")
    for row in assignments:
        if row.scene_id != member_scene.get(row.image_id):
            raise ValueError(f"Assignment does not match evidence membership: {row.image_id}")
    for review in reviews:
        if (
            review.kind != "scene"
            or review.base_artifact_ref != run["revision"]
            or not set(review.image_ids) <= image_map.keys()
        ):
            raise ValueError(
                f"Review item does not match the base scene revision: {review.review_id}"
            )

    output.mkdir(parents=True)
    (output / "previews").mkdir()
    image_payload = []
    readable_ids = set()
    for row in images:
        preview_rel = None
        preview_sha256 = None
        current_image_sha256 = None
        preview_error = None
        try:
            source = source_path(root, row.image_path)
            with source.open("rb") as stream:
                current_image_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            if row.image_hash and current_image_sha256 != row.image_hash:
                raise ValueError("changed_content")
            with Image.open(source) as opened:
                preview = ImageOps.exif_transpose(opened).convert("RGB")
                preview.thumbnail(max_preview_size)
                preview_bytes = io.BytesIO()
                preview.save(preview_bytes, format="JPEG", quality=88, optimize=True)
                preview_data = preview_bytes.getvalue()
                preview_path = (
                    output
                    / "previews"
                    / (hashlib.sha256(row.image_id.encode("utf-8")).hexdigest() + ".jpg")
                )
                _write_new(preview_path, preview_data)
                preview_rel = f"previews/{preview_path.name}"
                preview_sha256 = hashlib.sha256(preview_data).hexdigest()
                readable_ids.add(row.image_id)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            preview_error = "changed_content" if str(exc) == "changed_content" else "unavailable"
        assignment = assignment_map[row.image_id]
        image_payload.append(
            {
                "image_id": row.image_id,
                "dataset_id": row.dataset_id,
                "image_path": row.image_path,
                "width": row.width,
                "height": row.height,
                "decode_state": row.decode_state,
                "image_sha256": row.image_hash,
                "current_image_sha256": current_image_sha256,
                "preview_sha256": preview_sha256,
                "scene_id": assignment.scene_id,
                "review_state": assignment.review_state,
                "preview": preview_rel,
                "preview_error": preview_error,
                "evidence": evidence["images"][row.image_id],
            }
        )

    review_by_scene = scene_review_flags(groups, reviews, evidence)
    snapshot_payload = {
        "title": title,
        "base_revision": run["revision"],
        "scene_run_sha256": file_digest(run_path),
        "input_sha256": run["input_sha256"],
        "artifact_sha256": artifact_hashes,
        "viewer_asset_sha256": viewer_assets,
        "groups": groups,
        "images": image_payload,
        "review_items": [
            {
                "review_id": item.review_id,
                "reason": item.reason,
                "image_ids": list(item.image_ids),
                "subject_ref": item.subject_ref,
            }
            for item in reviews
        ],
        "scene_flags": review_by_scene,
        "candidate_neighbors": evidence["candidate_neighbors"],
        "readable_unassigned_ids": sorted(
            image_id
            for image_id, assignment in assignment_map.items()
            if assignment.scene_id is None and image_id in readable_ids
        ),
    }
    snapshot_id = hashlib.sha256(_json_bytes(snapshot_payload)).hexdigest()
    bundle = {
        "schema": "scene-review-viewer",
        "schema_version": 1,
        "identity_rule": "scene-v1-membership-sha256",
        "snapshot_id": snapshot_id,
        **snapshot_payload,
    }
    bundle_bytes = _json_bytes(bundle)
    _write_new(output / "bundle.json", bundle_bytes)
    _write_new(
        output / "scene_review_viewer.css", (_ASSETS / "scene_review_viewer.css").read_bytes()
    )
    _write_new(output / "scene_review_viewer.js", (_ASSETS / "scene_review_viewer.js").read_bytes())
    _write_new(
        output / "scene_review_decisions.schema.json",
        (_ASSETS / "scene_review_decisions.schema.json").read_bytes(),
    )
    _write_new(output / "index.html", _html_document(title, bundle))
    return {
        "output": str(output),
        "base_revision": run["revision"],
        "snapshot_id": snapshot_id,
        "images": len(images),
        "groups": len(groups),
        "readable_unassigned": len(bundle["readable_unassigned_ids"]),
    }
