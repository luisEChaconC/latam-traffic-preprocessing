import hashlib
from pathlib import Path
import json
from .correction_review_application import publish_correction_review

from .contracts import (
    Annotation,
    CorrectionEvidence,
    CorrectionProposal,
    ImageRecord,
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
    if (
        output_dir.resolve().is_relative_to(run_dir)
        or output_dir.resolve().is_relative_to(source_root)
    ):
        raise ValueError("Applied output must be outside the run and image source roots")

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