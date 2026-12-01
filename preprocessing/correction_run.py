import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from .contracts import (
    Annotation,
    AnnotationChange,
    CorrectionEvidence,
    CorrectionProposal,
    ImageRecord,
    MappingAction,
    ReviewItem,
)
from .correction_archives import (
    load_correction_archive_records,
)
from .correction_reporting import build_restoration_report
from .correction_review_application import (
    load_correction_review_decisions,
    publish_correction_review,
)
from .corrections import load_correction_policy, propose_changes
from .cvat_exchange import import_edited_annotations
from .storage import read_records, write_json, write_records
from .utils import source_file_session, stable_id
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
    required_inputs = {"images", "annotations", "policy"}

    if not required_inputs <= manifest["inputs"].keys() or set(manifest["inputs"]) - {
        "images",
        "annotations",
        "policy",
        "sources",
        "class_mapping",
        "taxonomy",
    }:
        raise ValueError("Invalid correction input references")

    for name, reference in manifest["inputs"].items():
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

    source_archives = manifest.get("source_archives", [])
    if type(source_archives) is not list:
        raise ValueError("Invalid pinned correction archive references")
    for reference in source_archives:
        if (
            type(reference) is not dict
            or set(reference) != {"path", "sha256", "size_bytes"}
            or type(reference.get("path")) is not str
            or type(reference.get("sha256")) is not str
            or type(reference.get("size_bytes")) is not int
        ):
            raise ValueError("Invalid pinned correction archive reference")
        archive_path = Path(reference["path"]).resolve(strict=True)
        if (
            not archive_path.is_file()
            or not archive_path.is_relative_to(source_root)
            or archive_path.stat().st_size != reference["size_bytes"]
            or _file_ref(archive_path)["sha256"] != reference["sha256"]
        ):
            raise ValueError(f"Pinned correction archive has changed: {archive_path}")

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
    images = list(read_records(images_path, ImageRecord))
    annotations = list(read_records(annotations_path, Annotation))
    return _export_correction_records(
        root,
        images,
        annotations,
        policy_path,
        output_dir,
        base_annotations_ref=base_annotations_ref,
        title=title,
        input_paths={"images": images_path, "annotations": annotations_path},
    )


def export_correction_archive_run(
    root: Path,
    sources_path: Path,
    mapping_path: Path,
    taxonomy_path: Path,
    policy_path: Path,
    output_dir: Path,
    *,
    title: str = "Revisión de correcciones",
    pilot_control_decisions_path: Path | None = None,
) -> dict:
    root = Path(root).resolve(strict=True)
    with source_file_session(root):
        loaded = load_correction_archive_records(
            root,
            sources_path,
            mapping_path,
            taxonomy_path,
        )
        pilot_controls = []
        if pilot_control_decisions_path is not None:
            pilot_control_decisions_path = Path(pilot_control_decisions_path)
            pilot_controls = _resolve_pilot_controls(
                _read_pilot_controls(pilot_control_decisions_path),
                loaded.images,
            )
        base_annotations_ref = str(
            Path(output_dir).resolve() / "inputs" / "annotations.parquet"
        )
        return _export_correction_records(
            root,
            loaded.images,
            loaded.annotations,
            policy_path,
            output_dir,
            base_annotations_ref=base_annotations_ref,
            title=title,
            extra_input_paths={
                "sources": sources_path,
                "class_mapping": mapping_path,
                "taxonomy": taxonomy_path,
                **(
                    {"pilot_control_decisions": pilot_control_decisions_path}
                    if pilot_control_decisions_path is not None
                    else {}
                ),
            },
            source_archives=loaded.archives,
            preflight=loaded.preflight,
            persist_records=True,
            pilot_controls=pilot_controls,
        )


def _read_pilot_controls(path: Path) -> list[dict[str, str]]:
    required_fields = {
        "record_type",
        "image_id",
        "dataset",
        "review_outcome",
        "reviewer_note",
    }
    controls = []
    seen_images = set()

    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                "Pilot control CSV must include record_type, image_id, dataset, "
                "review_outcome and reviewer_note columns"
            )
        for row in reader:
            if row.get("record_type") != "image":
                continue
            image_id = (row.get("image_id") or "").strip()
            outcome = (row.get("review_outcome") or "").strip()
            if not image_id or not outcome:
                raise ValueError(
                    f"Pilot control CSV has an incomplete image row at line {reader.line_num}"
                )
            if image_id in seen_images:
                raise ValueError(f"Pilot control CSV repeats image {image_id!r}")
            seen_images.add(image_id)
            controls.append({
                "image_id": image_id,
                "dataset": (row.get("dataset") or "").strip(),
                "outcome": outcome,
                "note": (row.get("reviewer_note") or "").strip(),
            })
    return controls


def _resolve_pilot_controls(
    controls: list[dict[str, str]],
    images: list[ImageRecord],
) -> list[dict[str, str]]:
    controls_by_stem = {}
    for image in images:
        filename = image.image_path.rsplit("/", 1)[-1]
        stem = filename.rsplit(".", 1)[0]
        controls_by_stem.setdefault(stem, []).append(image)

    resolved = []
    for control in controls:
        source_image_id = control["image_id"]
        filename_stem = source_image_id.split(":", 1)[-1]
        matches = controls_by_stem.get(filename_stem, [])
        if len(matches) != 1:
            raise ValueError(
                f"Pilot control image {source_image_id!r} matches {len(matches)} "
                "source images; expected exactly one"
            )
        resolved.append({
            **control,
            "image_id": matches[0].image_id,
            "source_image_id": source_image_id,
        })
    return resolved


def _export_correction_records(
    root: Path,
    images: list[ImageRecord],
    annotations: list[Annotation],
    policy_path: Path,
    output_dir: Path,
    *,
    base_annotations_ref: str,
    title: str,
    input_paths: dict[str, Path] | None = None,
    extra_input_paths: dict[str, Path] | None = None,
    source_archives: list[dict] | None = None,
    preflight: dict | None = None,
    persist_records: bool = False,
    pilot_controls: list[dict[str, str]] | None = None,
) -> dict:
    root = Path(root).resolve(strict=True)
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")
    if output_dir.resolve().is_relative_to(root):
        raise ValueError("Correction output must be outside the image source root")

    policy = load_correction_policy(policy_path)
    proposals, reviews, evidence = propose_changes(
        root,
        images,
        annotations,
        policy,
        base_annotations_ref=base_annotations_ref,
    )

    output_dir.mkdir(parents=True)
    if persist_records:
        inputs_dir = output_dir / "inputs"
        inputs_dir.mkdir()
        write_records(inputs_dir / "images.parquet", images, ImageRecord)
        write_records(inputs_dir / "annotations.parquet", annotations, Annotation)
        input_refs = {
            "images": _file_ref(inputs_dir / "images.parquet"),
            "annotations": _file_ref(inputs_dir / "annotations.parquet"),
        }
    else:
        if input_paths is None:
            raise ValueError("Correction run requires pinned image and annotation records")
        input_refs = {name: _file_ref(path) for name, path in input_paths.items()}

    input_refs["policy"] = _file_ref(policy_path)
    input_refs.update(
        {
            name: _file_ref(path)
            for name, path in (extra_input_paths or {}).items()
        }
    )
    if preflight is not None:
        write_json(output_dir / "source_preflight.json", preflight)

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
        pilot_controls=pilot_controls,
    )

    artifacts = {
        str(path.relative_to(output_dir)): _file_ref(path)
        for path in sorted(item for item in output_dir.rglob("*") if item.is_file())
    }

    write_json(
        output_dir / "proposal_manifest.json",
        {
            "schema": "correction-proposal-run",
            "schema_version": 1,
            "state": "review_ready",
            "source_root": str(root),
            "base_annotations_ref": base_annotations_ref,
            "policy_revision": policy["revision"],
            "inputs": input_refs,
            "source_archives": source_archives or [],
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
        base_annotations_input_ref=_file_ref(input_paths["annotations"]),
        source_root=source_root,
    )
    
def restore_correction_application(
    application_dir: Path,
    output_dir: Path,
    *,
    actor: str,
    reason: str,
) -> dict:
    application_dir = Path(application_dir).resolve(strict=True)
    output_dir = Path(output_dir)

    if type(actor) is not str or not actor.strip():
        raise ValueError("A restoration actor is required")
    if type(reason) is not str or not reason.strip():
        raise ValueError("A restoration reason is required")
    actor = actor.strip()
    reason = reason.strip()

    manifest_path = application_dir / "application_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid application manifest: {exc}") from exc

    if (
        type(manifest) is not dict
        or manifest.get("schema") != "correction-application"
        or manifest.get("schema_version") != 1
        or type(manifest.get("revision")) is not str
        or type(manifest.get("base_annotations_ref")) is not str
        or type(manifest.get("source_root")) is not str
        or not Path(manifest["source_root"]).is_absolute()
        or type(manifest.get("counts")) is not dict
        or type(manifest["counts"].get("accepted_changes")) is not int
        or manifest["counts"]["accepted_changes"] < 1
        or type(manifest.get("artifacts")) is not dict
    ):
        raise ValueError("Application is invalid or has no accepted changes")

    source_root = Path(manifest["source_root"]).resolve()
    base_annotations_input_ref = manifest.get("base_annotations_input_ref")
    if base_annotations_input_ref is not None and (
        type(base_annotations_input_ref) is not dict
        or type(base_annotations_input_ref.get("path")) is not str
        or not Path(base_annotations_input_ref["path"]).is_absolute()
        or type(base_annotations_input_ref.get("sha256")) is not str
    ):
        raise ValueError("Application has an invalid base annotation input reference")

    artifacts = manifest["artifacts"]
    for relative_path, reference in artifacts.items():
        if (
            type(relative_path) is not str
            or Path(relative_path).is_absolute()
            or type(reference) is not dict
            or type(reference.get("sha256")) is not str
        ):
            raise ValueError("Invalid application artifact reference")

        artifact_path = (application_dir / relative_path).resolve(strict=True)
        if not artifact_path.is_relative_to(application_dir):
            raise ValueError("Application artifact escapes its directory")
        if _file_ref(artifact_path)["sha256"] != reference["sha256"]:
            raise ValueError(f"Application artifact has changed: {relative_path}")

    base_reference = artifacts.get("base_annotations.parquet")
    if (
        type(base_reference) is not dict
        or type(base_reference.get("records")) is not int
    ):
        raise ValueError("Application has no verified base annotation snapshot")

    base_path = (application_dir / "base_annotations.parquet").resolve(strict=True)
    base_annotations = list(read_records(base_path, Annotation))
    if len(base_annotations) != base_reference["records"]:
        raise ValueError("Base annotation snapshot count does not match its manifest")
    effective_reference = artifacts.get("effective_annotations.parquet")
    if type(effective_reference) is not dict:
        raise ValueError("Application has no effective annotation artifact")
    source_effective_path = (
        application_dir / "effective_annotations.parquet"
    ).resolve(strict=True)
    source_effective_ref = {
        "path": str(source_effective_path),
        "sha256": effective_reference["sha256"],
    }
    correction_report_path = application_dir / "correction_report.json"
    correction_report_reference = artifacts.get("correction_report.json")
    if correction_report_reference is None:
        if correction_report_path.exists():
            raise ValueError("Application correction report is not pinned in its manifest")
        source_correction_report = None
    else:
        try:
            source_correction_report = json.loads(
                correction_report_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid application correction report: {exc}") from exc

    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")
    if (
        output_dir.resolve().is_relative_to(application_dir)
        or output_dir.resolve().is_relative_to(source_root)
    ):
        raise ValueError("Restored output must be outside the application and image roots")

    output_dir.mkdir(parents=True)
    restored_path = output_dir / "effective_annotations.parquet"
    write_records(restored_path, base_annotations, Annotation)

    restored_ref = _file_ref(restored_path)
    revision = hashlib.sha256(
        (
            f"{manifest['revision']}\0{base_reference['sha256']}\0"
            f"{actor}\0{reason}"
        ).encode("utf-8")
    ).hexdigest()
    restoration_report = build_restoration_report(
        source_correction_report,
        revision,
        manifest["revision"],
    )
    write_json(output_dir / "correction_report.json", restoration_report)
    report_ref = _file_ref(output_dir / "correction_report.json")
    report_records = sum(
        len(dataset["by_target_class"])
        for dataset in restoration_report["by_dataset"]
    )
    restored_corrections = restoration_report.get("restored_corrections")
    restoration_counts = {"restored_annotations": len(base_annotations)}
    if restored_corrections is not None:
        restoration_counts["restored_corrections"] = restored_corrections

    write_json(
        output_dir / "restoration_manifest.json",
        {
            "schema": "correction-restoration",
            "schema_version": 1,
            "state": "restored",
            "revision": revision,
            "source_application_revision": manifest["revision"],
            "source_application_manifest_ref": _file_ref(manifest_path),
            "base_annotations_ref": manifest["base_annotations_ref"],
            "base_annotations_input_ref": base_annotations_input_ref,
            "source_root": str(source_root),
            "superseded_annotations_ref": source_effective_ref,
            "actor": actor,
            "reason": reason,
            "counts": restoration_counts,
            "artifacts": {
                "effective_annotations.parquet": {
                    "sha256": restored_ref["sha256"],
                    "records": len(base_annotations),
                },
                "correction_report.json": {
                    "sha256": report_ref["sha256"],
                    "records": report_records,
                },
            },
        },
    )

    return {
        "state": "restored",
        "revision": revision,
        "output": str(output_dir),
        "restored_annotations": len(base_annotations),
        "restored_corrections": restored_corrections,
    }


def invalidate_correction_downstream(
    revision_dir: Path,
    downstream_paths: list[Path],
) -> dict:
    revision_dir = Path(revision_dir).resolve(strict=True)
    if type(downstream_paths) is not list or not downstream_paths:
        raise ValueError("At least one downstream artifact path is required")

    application_manifest = revision_dir / "application_manifest.json"
    restoration_manifest = revision_dir / "restoration_manifest.json"
    if application_manifest.is_file() == restoration_manifest.is_file():
        raise ValueError("Revision directory must contain exactly one correction manifest")

    if application_manifest.is_file():
        revision_manifest_path = application_manifest
        schema = "correction-application"
    else:
        revision_manifest_path = restoration_manifest
        schema = "correction-restoration"

    try:
        revision_manifest = json.loads(
            revision_manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid correction revision manifest: {exc}") from exc

    if (
        type(revision_manifest) is not dict
        or revision_manifest.get("schema") != schema
        or revision_manifest.get("schema_version") != 1
        or type(revision_manifest.get("revision")) is not str
        or type(revision_manifest.get("source_root")) is not str
        or not Path(revision_manifest["source_root"]).is_absolute()
        or type(revision_manifest.get("artifacts")) is not dict
    ):
        raise ValueError("Invalid correction revision manifest")

    if schema == "correction-application":
        superseded_ref = revision_manifest.get("base_annotations_input_ref")
    else:
        superseded_ref = revision_manifest.get("superseded_annotations_ref")

    def normalize_ref(reference, name: str) -> dict:
        if (
            type(reference) is not dict
            or type(reference.get("path")) is not str
            or not Path(reference["path"]).is_absolute()
            or type(reference.get("sha256")) is not str
        ):
            raise ValueError(f"Invalid {name} reference")
        return {
            "path": str(Path(reference["path"]).resolve()),
            "sha256": reference["sha256"],
        }

    superseded_ref = normalize_ref(superseded_ref, "superseded annotations")
    source_root = Path(revision_manifest["source_root"]).resolve()
    effective_reference = revision_manifest["artifacts"].get(
        "effective_annotations.parquet"
    )
    if (
        type(effective_reference) is not dict
        or type(effective_reference.get("sha256")) is not str
    ):
        raise ValueError("Correction revision has no pinned effective annotations")

    effective_path = (revision_dir / "effective_annotations.parquet").resolve(
        strict=True
    )
    if not effective_path.is_relative_to(revision_dir):
        raise ValueError("Effective annotation artifact escapes its revision")
    effective_ref = {
        "path": str(effective_path),
        "sha256": _file_ref(effective_path)["sha256"],
    }
    if effective_ref["sha256"] != effective_reference["sha256"]:
        raise ValueError("Effective annotation artifact has changed")

    def read_document(path: Path) -> dict:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid downstream manifest {path}: {exc}") from exc
        if type(document) is not dict:
            raise ValueError(f"Invalid downstream manifest: {path}")
        return document

    prepared = []
    seen_manifests = set()
    for downstream_path in downstream_paths:
        target = Path(downstream_path).resolve(strict=True)
        if target.is_dir():
            candidates = [
                target / name
                for name in ("run.json", "selection.json", "export.json")
                if (target / name).is_file()
            ]
            if not candidates:
                raise ValueError(
                    f"No supported downstream manifest found in {target}"
                )
            manifest_path = candidates[0].resolve(strict=True)
        else:
            manifest_path = target
            if manifest_path.name not in ("run.json", "selection.json", "export.json"):
                raise ValueError(
                    "Downstream paths must point to run.json, selection.json, "
                    "export.json, or a directory containing one"
                )

        if manifest_path in seen_manifests:
            raise ValueError(f"Duplicate downstream manifest: {manifest_path}")
        seen_manifests.add(manifest_path)

        manifest_parent = manifest_path.parent.resolve()
        if (
            manifest_parent.is_relative_to(source_root)
            or manifest_parent.is_relative_to(revision_dir)
        ):
            raise ValueError("Downstream manifests must be outside source and correction roots")

        downstream_manifest = read_document(manifest_path)
        if manifest_path.name == "selection.json":
            selection_path = manifest_path
            selection_manifest = downstream_manifest
        else:
            selection_reference = normalize_ref(
                downstream_manifest.get("selection_ref"),
                "downstream selection",
            )
            selection_path = Path(selection_reference["path"]).resolve(strict=True)
            if _file_ref(selection_path)["sha256"] != selection_reference["sha256"]:
                raise ValueError(f"Downstream selection has changed: {selection_path}")
            selection_manifest = read_document(selection_path)

        if (
            selection_manifest.get("schema_version") != 1
            or selection_manifest.get("provisional") is not True
        ):
            raise ValueError(f"Unsupported downstream selection: {selection_path}")

        mapped_ref = normalize_ref(
            selection_manifest.get("mapped_annotations_ref"),
            "mapped annotations",
        )
        if mapped_ref != superseded_ref:
            raise ValueError(
                f"Downstream artifact does not depend on the superseded annotations: "
                f"{manifest_path}"
            )

        marker_tag = hashlib.sha256(
            revision_manifest["revision"].encode("utf-8")
        ).hexdigest()[:16]
        marker_path = manifest_path.with_name(
            f"{manifest_path.stem}.stale.{marker_tag}.json"
        )
        marker = {
            "schema": "correction-downstream-stale",
            "schema_version": 1,
            "state": "stale",
            "reason": "source_annotation_revision_superseded",
            "correction_revision": revision_manifest["revision"],
            "correction_manifest_ref": _file_ref(revision_manifest_path),
            "superseded_annotations_ref": superseded_ref,
            "replacement_annotations_ref": effective_ref,
            "downstream_manifest_ref": _file_ref(manifest_path),
            "selection_manifest_ref": _file_ref(selection_path),
        }
        prepared.append((marker_path, marker, manifest_path))

    results = []
    for marker_path, marker, manifest_path in prepared:
        if marker_path.is_symlink():
            raise ValueError(f"Stale marker path is a symlink: {marker_path}")
        if marker_path.exists():
            existing = read_document(marker_path)
            if existing != marker:
                raise FileExistsError(
                    f"A different stale marker already exists: {marker_path}"
                )
            state = "already_stale"
        else:
            write_json(marker_path, marker)
            state = "stale"
        results.append(
            {"manifest": str(manifest_path), "marker": str(marker_path), "state": state}
        )

    return {"invalidated": results}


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

    base_ref = manifest["base_annotations_ref"]
    if type(base_ref) is not str or not base_ref.strip():
        raise ValueError("Correction run has no pinned annotation base")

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
            or not any(parent.target_class == "pedestrian" for parent in parents)
            or any(
                parent.target_class not in ("motorcycle", "bicycle", "pedestrian")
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

def export_correction_cvat_return_review(
    run_dir: Path,
    validated_edit_path: Path,
    output_dir: Path,
) -> dict:
    run_dir = Path(run_dir).resolve(strict=True)
    manifest, input_paths, source_root = _load_verified_run(run_dir)

    edit_path = Path(validated_edit_path).resolve(strict=True)
    try:
        edit = json.loads(edit_path.read_text(encoding="utf-8"))
        exchange_path = Path(edit["exchange_manifest_ref"]).resolve(strict=True)
        exchange = json.loads(exchange_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid validated CVAT edit: {exc}") from exc

    if (
        type(edit) is not dict
        or edit.get("state") != "pending_acceptance"
        or edit.get("base_annotations_ref") != manifest["inputs"]["annotations"]
        or type(exchange) is not dict
        or exchange.get("exchange_id") != edit.get("exchange_id")
        or exchange.get("source_root") != str(source_root)
        or exchange.get("image_manifest_ref") != manifest["inputs"]["images"]
        or exchange.get("base_annotations_ref") != manifest["inputs"]["annotations"]
        or type(edit.get("cases")) is not list
        or type(edit.get("pending_cases")) is not list
        or type(exchange.get("cases")) is not list
    ):
        raise ValueError("CVAT return does not match this correction run")

    verified_path = import_edited_annotations(
        edit_path.parent / "return.zip",
        exchange_path,
        edit["base_annotations_ref"],
        edit_path.parent.parent.parent,
        import_revision=edit["import_revision"],
    )
    if verified_path.resolve(strict=True) != edit_path:
        raise ValueError("Validated CVAT edit does not match its import store")

    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")

    protected = [
        run_dir,
        source_root,
        edit_path.parent,
        exchange_path.parent,
        *(path.parent for path in input_paths.values()),
    ]
    if any(output_dir.resolve().is_relative_to(path) for path in protected):
        raise ValueError("CVAT return review output must be outside run and input directories")

    images = list(read_records(input_paths["images"], ImageRecord))
    annotations = list(read_records(input_paths["annotations"], Annotation))
    proposals = list(
        read_records(run_dir / "correction_proposals.parquet", CorrectionProposal)
    )
    reviews = list(read_records(run_dir / "correction_reviews.parquet", ReviewItem))
    evidence = list(
        read_records(run_dir / "correction_evidence.parquet", CorrectionEvidence)
    )

    proposals_by_review = {row.review_id: row for row in proposals}
    reviews_by_id = {row.review_id: row for row in reviews}
    exchange_cases_by_review = {
        row["review_id"]: row for row in exchange["cases"]
    }

    if (
        len(proposals_by_review) != len(proposals)
        or len(reviews_by_id) != len(reviews)
        or len(exchange_cases_by_review) != len(exchange["cases"])
    ):
        raise ValueError("Correction or exchange data contains duplicate review IDs")

    reviewable_proposals = []
    reviewable_reviews = []
    held_cases = []
    seen_returns = set()

    for diff in edit["cases"]:
        review_id = diff.get("review_id") if type(diff) is dict else None
        if type(review_id) is not str or review_id in seen_returns:
            held_cases.append({
                "review_id": review_id,
                "reason": "Missing or duplicate review ID in CVAT return",
            })
            continue
        seen_returns.add(review_id)

        proposal = proposals_by_review.get(review_id)
        review = reviews_by_id.get(review_id)
        exchange_case = exchange_cases_by_review.get(review_id)

        if proposal is None or review is None or exchange_case is None:
            held_cases.append({
                "review_id": review_id,
                "reason": "Return does not match a proposal from this run",
            })
            continue

        parent_ids = set(proposal.parent_annotation_ids)
        current_ids = {
            box["annotation_id"] for box in exchange_case["current_boxes"]
        }
        removed_ids = [
            box.get("annotation_id")
            for box in diff.get("removed_boxes", [])
            if type(box) is dict
        ]
        unchanged_ids = [
            row.get("annotation_id")
            for row in diff.get("unchanged_matches", [])
            if type(row) is dict
        ]
        added_boxes = diff.get("added_boxes")
        returned_boxes = diff.get("returned_boxes")
        expected_unchanged_ids = current_ids - parent_ids

        strict_match = (
            diff.get("image_id") == proposal.image_id
            and diff.get("proposal_id") == proposal.proposal_id
            and exchange_case.get("image_id") == proposal.image_id
            and set(exchange_case.get("parent_annotation_ids", [])) == parent_ids
            and len(removed_ids) == len(set(removed_ids))
            and set(removed_ids) == parent_ids
            and len(unchanged_ids) == len(set(unchanged_ids))
            and set(unchanged_ids) == expected_unchanged_ids
            and type(added_boxes) is list
            and len(added_boxes) == 1
            and type(returned_boxes) is list
            and proposal.state == "proposed"
            and proposal.target_class in ("motorcycle", "bicycle")
        )

        if strict_match:
            added = added_boxes[0]
            unchanged_matches = diff["unchanged_matches"]
            returned_indexes = [
                row["returned_index"] for row in unchanged_matches
            ] + [added.get("returned_index")]

            strict_match = (
                type(added) is dict
                and added.get("target_class") == proposal.target_class
                and type(added.get("bbox_xyxy")) is list
                and len(added["bbox_xyxy"]) == 4
                and all(type(index) is int for index in returned_indexes)
                and len(returned_indexes) == len(set(returned_indexes))
                and set(returned_indexes) == set(range(len(returned_boxes)))
            )

        if not strict_match:
            held_cases.append({
                "review_id": review_id,
                "reason": (
                    "Return must replace exactly the proposal parents with one "
                    "same-class vehicle box and leave every other box unchanged"
                ),
            })
            continue

        updated = replace(
            proposal,
            bbox_xyxy=tuple(added_boxes[0]["bbox_xyxy"]),
            reason=(
                f"{proposal.reason} CVAT return validated: all boxes outside "
                "the proposal parents are unchanged."
            ),
        )
        reviewable_proposals.append(updated)
        reviewable_reviews.append(review)

    for pending in edit["pending_cases"]:
        if type(pending) is dict:
            held_cases.append({
                "review_id": pending.get("review_id"),
                "reason": "No image was returned from CVAT",
            })

    selected_proposal_ids = {
        proposal.proposal_id for proposal in reviewable_proposals
    }
    reviewable_evidence = [
        row for row in evidence if row.proposal_id in selected_proposal_ids
    ]

    output_dir.mkdir(parents=True)
    viewer = None

    if reviewable_proposals:
        write_records(
            output_dir / "correction_proposals.parquet",
            reviewable_proposals,
            CorrectionProposal,
        )
        write_records(
            output_dir / "review_items.parquet",
            reviewable_reviews,
            ReviewItem,
        )
        write_records(
            output_dir / "correction_evidence.parquet",
            reviewable_evidence,
            CorrectionEvidence,
        )
        viewer = export_correction_review(
            source_root,
            images,
            annotations,
            reviewable_proposals,
            reviewable_reviews,
            reviewable_evidence,
            output_dir / "viewer",
            base_annotations_ref=manifest["base_annotations_ref"],
            title="Revisión del retorno CVAT",
            allow_cvat_edit=False,
        )

    result = {
        "schema": "correction-cvat-return-review",
        "schema_version": 1,
        "state": "review_ready" if viewer else "no_reviewable_cases",
        "correction_run": str(run_dir),
        "validated_edit_ref": _file_ref(edit_path),
        "exchange_manifest_ref": _file_ref(exchange_path),
        "base_annotations_ref": manifest["base_annotations_ref"],
        "reviewable_cases": len(reviewable_proposals),
        "held_cases": held_cases,
        "viewer": viewer,
    }
    result["reviewable_review_ids"] = sorted(
        proposal.review_id for proposal in reviewable_proposals
    )
    result["artifacts"] = {
        str(path.relative_to(output_dir)): _file_ref(path)
        for path in sorted(item for item in output_dir.rglob("*") if item.is_file())
    }
    write_json(output_dir / "cvat_return_review_manifest.json", result)

    return {
        "state": result["state"],
        "output": str(output_dir),
        "reviewable_cases": len(reviewable_proposals),
        "held_cases": len(held_cases),
        "viewer": str(output_dir / "viewer" / "index.html") if viewer else None,
    }


def apply_correction_cvat_return_review(
    review_dir: Path,
    decisions_path: Path,
    output_dir: Path,
) -> dict:
    review_dir = Path(review_dir).resolve(strict=True)
    manifest_path = review_dir / "cvat_return_review_manifest.json"

    try:
        review_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid CVAT return review manifest: {exc}") from exc

    if (
        type(review_manifest) is not dict
        or review_manifest.get("schema") != "correction-cvat-return-review"
        or review_manifest.get("schema_version") != 1
        or review_manifest.get("state") != "review_ready"
        or type(review_manifest.get("correction_run")) is not str
        or type(review_manifest.get("artifacts")) is not dict
        or type(review_manifest.get("reviewable_review_ids")) is not list
        or type(review_manifest.get("viewer")) is not dict
    ):
        raise ValueError("Invalid or non-reviewable CVAT return manifest")

    reviewable_ids = review_manifest["reviewable_review_ids"]
    if (
        any(type(review_id) is not str for review_id in reviewable_ids)
        or len(reviewable_ids) != len(set(reviewable_ids))
        or not reviewable_ids
    ):
        raise ValueError("CVAT return manifest has invalid review IDs")

    for relative_path, reference in review_manifest["artifacts"].items():
        if (
            type(relative_path) is not str
            or type(reference) is not dict
            or type(reference.get("path")) is not str
            or type(reference.get("sha256")) is not str
        ):
            raise ValueError("Invalid CVAT return review artifact reference")

        artifact_path = (review_dir / relative_path).resolve(strict=True)
        if not artifact_path.is_relative_to(review_dir):
            raise ValueError("CVAT return review artifact escapes its directory")
        if _file_ref(artifact_path) != reference:
            raise ValueError(f"CVAT return review artifact has changed: {relative_path}")

    run_dir = Path(review_manifest["correction_run"]).resolve(strict=True)
    run_manifest, input_paths, source_root = _load_verified_run(run_dir)

    edit_reference = review_manifest.get("validated_edit_ref")
    exchange_reference = review_manifest.get("exchange_manifest_ref")
    if (
        type(edit_reference) is not dict
        or type(exchange_reference) is not dict
        or type(edit_reference.get("path")) is not str
        or type(edit_reference.get("sha256")) is not str
        or type(exchange_reference.get("path")) is not str
        or type(exchange_reference.get("sha256")) is not str
    ):
        raise ValueError("CVAT return manifest is missing pinned input references")

    edit_path = Path(edit_reference["path"]).resolve(strict=True)
    exchange_path = Path(exchange_reference["path"]).resolve(strict=True)
    if (
        _file_ref(edit_path) != edit_reference
        or _file_ref(exchange_path) != exchange_reference
    ):
        raise ValueError("Validated CVAT input has changed")

    try:
        edit = json.loads(edit_path.read_text(encoding="utf-8"))
        exchange = json.loads(exchange_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid CVAT return input: {exc}") from exc

    if (
        type(edit) is not dict
        or type(exchange) is not dict
        or edit.get("state") != "pending_acceptance"
        or edit.get("exchange_manifest_ref") != str(exchange_path)
        or edit.get("base_annotations_ref") != run_manifest["inputs"]["annotations"]
        or review_manifest.get("base_annotations_ref")
        != run_manifest["base_annotations_ref"]
        or exchange.get("exchange_id") != edit.get("exchange_id")
        or type(edit.get("cases")) is not list
        or type(exchange.get("cases")) is not list
    ):
        raise ValueError("CVAT return no longer matches the correction base")

    verified_path = import_edited_annotations(
        edit_path.parent / "return.zip",
        exchange_path,
        edit["base_annotations_ref"],
        edit_path.parent.parent.parent,
        import_revision=edit["import_revision"],
    )
    if verified_path.resolve(strict=True) != edit_path:
        raise ValueError("Validated CVAT edit does not match its import store")

    decisions_path = Path(decisions_path).resolve(strict=True)
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Destination already exists: {output_dir}")

    protected = [
        review_dir,
        run_dir,
        source_root,
        edit_path.parent,
        exchange_path.parent,
        decisions_path.parent,
        *(path.parent for path in input_paths.values()),
    ]
    if any(output_dir.resolve().is_relative_to(path) for path in protected):
        raise ValueError("Applied output must be outside review and input directories")

    original_proposals = list(
        read_records(run_dir / "correction_proposals.parquet", CorrectionProposal)
    )
    original_reviews = list(
        read_records(run_dir / "correction_reviews.parquet", ReviewItem)
    )
    original_evidence = list(
        read_records(run_dir / "correction_evidence.parquet", CorrectionEvidence)
    )
    reviewable_proposals = list(
        read_records(review_dir / "correction_proposals.parquet", CorrectionProposal)
    )
    reviewable_reviews = list(
        read_records(review_dir / "review_items.parquet", ReviewItem)
    )

    original_by_review = {row.review_id: row for row in original_proposals}
    updated_by_review = {row.review_id: row for row in reviewable_proposals}
    reviewable_reviews_by_id = {row.review_id: row for row in reviewable_reviews}

    if (
        len(original_by_review) != len(original_proposals)
        or len(updated_by_review) != len(reviewable_proposals)
        or len(reviewable_reviews_by_id) != len(reviewable_reviews)
        or set(updated_by_review) != set(reviewable_ids)
        or set(reviewable_reviews_by_id) != set(reviewable_ids)
    ):
        raise ValueError("CVAT return review contains inconsistent review IDs")

    bundle_path = review_dir / "viewer" / "bundle.json"
    try:
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid CVAT return review bundle: {exc}") from exc

    bundle_cases = bundle.get("cases") if type(bundle) is dict else None
    if (
        type(bundle_cases) is not list
        or bundle.get("snapshot_id") != review_manifest["viewer"].get("snapshot_id")
        or len(bundle_cases) != len(reviewable_ids)
        or any(
            type(case) is not dict or type(case.get("review_id")) is not str
            for case in bundle_cases
        )
        or {case["review_id"] for case in bundle_cases} != set(reviewable_ids)
    ):
        raise ValueError("CVAT return bundle does not match its review manifest")

    edit_cases = {
        case["review_id"]: case
        for case in edit["cases"]
        if type(case) is dict and type(case.get("review_id")) is str
    }
    exchange_cases = {
        case["review_id"]: case
        for case in exchange["cases"]
        if type(case) is dict and type(case.get("review_id")) is str
    }
    if (
        len(edit_cases) != len(edit["cases"])
        or len(exchange_cases) != len(exchange["cases"])
    ):
        raise ValueError("CVAT return contains duplicate or invalid review IDs")

    for review_id, updated in updated_by_review.items():
        original = original_by_review.get(review_id)
        diff = edit_cases.get(review_id)
        exchange_case = exchange_cases.get(review_id)
        if original is None or diff is None or exchange_case is None:
            raise ValueError(f"CVAT return references unknown review {review_id}")

        added_boxes = diff.get("added_boxes")
        removed_boxes = diff.get("removed_boxes")
        unchanged_matches = diff.get("unchanged_matches")
        current_boxes = exchange_case.get("current_boxes")
        if (
            type(added_boxes) is not list
            or len(added_boxes) != 1
            or type(added_boxes[0]) is not dict
            or type(removed_boxes) is not list
            or type(unchanged_matches) is not list
            or type(current_boxes) is not list
        ):
            raise ValueError(f"CVAT return is not a strict replacement for {review_id}")

        removed_ids = [
            row.get("annotation_id")
            for row in removed_boxes
            if type(row) is dict
        ]
        unchanged_ids = [
            row.get("annotation_id")
            for row in unchanged_matches
            if type(row) is dict
        ]
        parent_ids = set(original.parent_annotation_ids)
        current_ids = {
            row["annotation_id"] for row in current_boxes
        }
        added = added_boxes[0]

        if (
            diff.get("proposal_id") != original.proposal_id
            or diff.get("image_id") != original.image_id
            or set(exchange_case.get("parent_annotation_ids", [])) != parent_ids
            or len(removed_ids) != len(set(removed_ids))
            or set(removed_ids) != parent_ids
            or len(unchanged_ids) != len(set(unchanged_ids))
            or set(unchanged_ids) != current_ids - parent_ids
            or added.get("target_class") != original.target_class
            or type(added.get("bbox_xyxy")) is not list
            or len(added["bbox_xyxy"]) != 4
            or tuple(added["bbox_xyxy"]) != updated.bbox_xyxy
        ):
            raise ValueError(f"CVAT return no longer matches strict review {review_id}")

        expected_updated = replace(
            original,
            bbox_xyxy=tuple(added["bbox_xyxy"]),
            reason=(
                f"{original.reason} CVAT return validated: all boxes outside "
                "the proposal parents are unchanged."
            ),
        )
        if updated != expected_updated:
            raise ValueError(f"Reviewed proposal was changed: {review_id}")

    all_proposals = [
        updated_by_review.get(proposal.review_id, proposal)
        for proposal in original_proposals
    ]

    lineage = {
        "cvat_return_review_manifest_ref": _file_ref(manifest_path),
        "validated_edit_ref": edit_reference,
        "exchange_manifest_ref": exchange_reference,
        "edited_review_ids": sorted(reviewable_ids),
    }
    result = publish_correction_review(
        bundle_path,
        decisions_path,
        list(read_records(input_paths["annotations"], Annotation)),
        list(read_records(input_paths["images"], ImageRecord)),
        all_proposals,
        original_reviews,
        original_evidence,
        output_dir,
        expected_base_annotations_ref=run_manifest["base_annotations_ref"],
        base_annotations_input_ref=_file_ref(input_paths["annotations"]),
        source_root=source_root,
        lineage=lineage,
    )
    return {**result, "output": str(output_dir)}
