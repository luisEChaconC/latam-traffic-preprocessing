import hashlib
import json
import logging
import re
import sys
import tempfile
import time
import uuid
from collections import Counter
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from .canonical import read_annotations
from .configuration import load_datasets, load_inventory_configs
from .contracts import (
    Annotation,
    AnnotationObservation,
    DuplicateCandidate,
    DuplicateDecision,
    FileInventory,
    FormattingChange,
    GeneratedAnnotation,
    ImageDecision,
    ImageRecord,
    Issue,
    MappingAction,
    PrelabelImageOutcome,
    RandomSplitConfig,
    ReviewItem,
    SourceFile,
    SourceInventory,
    SplitAssignment,
    issue,
)
from .duplicates import (
    compute_perceptual_hashes,
    find_candidates,
    phash_profile,
    resolve_candidates,
)
from .export import export_yolo
from .inspection import inspect_images, inspect_sources
from .manifest import build_manifest
from .mapping import apply_mapping, load_rules, load_taxonomy
from .prelabel import (
    PrelabelInferenceSettings,
    load_yolo26s,
    plan_dataset_prelabel,
    predict_batch,
)
from .reporting import write_reports
from .selection import select_export_images
from .sources import freeze_images, freeze_sources
from .splits import assign_random_splits
from .storage import read_records, write_json, write_records
from .validation import valid_dimensions
from .viewers.duplicate_label_viewer.duplicate_label_viewer import validate_review_artifacts

_LOG = logging.getLogger(__name__)
_TABLES = {
    "source_files": SourceFile,
    "master_manifest": ImageRecord,
    "annotations_canonical": Annotation,
    "observations": AnnotationObservation,
    "issues": Issue,
    "formatting_changes": FormattingChange,
    "duplicate_candidates": DuplicateCandidate,
    "duplicate_decisions": DuplicateDecision,
    "image_decisions": ImageDecision,
    "review_items": ReviewItem,
}


def _checkpoint(path, types, produce):
    # Reuse whole stages only; incomplete generated files require manual cleanup.
    if path.is_symlink():
        raise ValueError(f"Stage directory cannot be a symlink: {path}")

    complete = path / "complete.json"
    marker = {"stage": path.name, "tables": list(types)}

    if complete.exists():
        if json.loads(complete.read_text(encoding="utf-8")) != marker:
            raise ValueError(f"Malformed stage completion marker: {complete}")

        _LOG.info("Reading completed stage %s", path.name)
        return {
            name: list(read_records(path / f"{name}.parquet", record_type))
            for name, record_type in types.items()
        }

    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(
            f"Incomplete generated stage {path}. Move or remove only this incomplete stage "
            "manually before resuming, or use a new run directory."
        )

    _LOG.info("Running whole stage %s", path.name)
    path.mkdir(exist_ok=True)
    result = produce()

    if set(result) != set(types):
        raise ValueError("Stage output does not match declared tables")

    for name, record_type in types.items():
        write_records(path / f"{name}.parquet", result[name], record_type)

    write_json(complete, marker)
    return result


def _select(images, limit):
    if limit is None or len(images) <= limit:
        return images

    groups = {}

    for image in images:
        groups.setdefault(image.original_split or "unknown", []).append(image)

    selected = []
    position = 0

    while len(selected) < limit:
        for name in sorted(groups):
            if position < len(groups[name]) and len(selected) < limit:
                selected.append(groups[name][position])

        position += 1

    return sorted(selected, key=lambda image: image.image_path)


def run_inventory(
    root: Path,
    config: Path | None,
    output: Path,
    *,
    resume: bool = False,
    limit: int | None = None,
    max_phash_distance: int | None = None,
    max_candidates: int = 2_000_000,
    taxonomy: Path | None = None,
    mapping_rules: Path | None = None,
) -> dict:
    # Resume assumes one writer and unchanged inputs/options/code/dependencies.
    if (taxonomy is None) != (mapping_rules is None):
        raise ValueError("Supply both taxonomy and mapping-rule files, or neither")

    root = root.resolve(strict=True)
    output = output.resolve()

    if not root.is_dir() or output.is_relative_to(root):
        raise ValueError("Output must be outside the runtime source tree")

    datasets, configuration = load_inventory_configs(root, config)

    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Image limit must be a positive integer")
    if max_phash_distance is not None and (
        type(max_phash_distance) is not int or not 0 <= max_phash_distance <= 64
    ):
        raise ValueError("pHash threshold must be None or an integer between 0 and 64")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("Candidate limit must be a positive integer")
    target_taxonomy = load_taxonomy(taxonomy) if taxonomy is not None else None
    rules = (
        load_rules(mapping_rules, [dataset.spec for dataset in datasets], target_taxonomy)
        if mapping_rules is not None
        else []
    )
    mapping_info = {"enabled": target_taxonomy is not None}

    if target_taxonomy is not None:
        mapping_info.update(
            taxonomy_path=str(taxonomy.resolve()),
            rules_path=str(mapping_rules.resolve()),
            taxonomy=[{"id": key, "name": value} for key, value in target_taxonomy.items()],
            rules=[{**asdict(rule), "action": rule.action.value} for rule in rules],
        )

    if output.exists() and not resume:
        raise FileExistsError(f"Fresh inventory requires a new output directory: {output}")

    if unconfigured := configuration.get("unconfigured_directories"):
        logging.getLogger(__name__).warning(
            "Ignoring %d unconfigured child directories (no sources.yaml)", len(unconfigured)
        )

    if resume:
        request_path = output / "request.json"

        if not request_path.is_file():
            raise ValueError("Resume requires an existing inventory request")

        request = json.loads(request_path.read_text(encoding="utf-8"))

        if not isinstance(request, dict):
            raise ValueError("Malformed inventory request")
    else:
        output.mkdir(parents=True)
        request = {
            "configuration": configuration,
            "datasets": [asdict(dataset) for dataset in datasets],
            "mapping": mapping_info,
            "options": {
                "root": str(root),
                "limit_per_dataset": limit,
                "phash_threshold": max_phash_distance,
                "max_candidates": max_candidates,
            },
            "versions": {
                "python": sys.version,
                **{name: version(name) for name in ("Pillow", "pyarrow", "PyYAML", "ImageHash")},
            },
            "phash_profile": phash_profile() if max_phash_distance is not None else None,
            "operational_assumptions": [
                "One process per run directory.",
                "Sources, configuration, taxonomy/rules, options, code and dependencies "
                "stay unchanged on resume.",
                "Not verified automatically; changes require a new run directory.",
            ],
        }
        write_json(output / "request.json", request)

    def freeze():
        result = {"files": [], "issues": []}

        for dataset in datasets:
            control_file = root / dataset.spec.root / "sources.yaml" if config is None else None
            inventory = freeze_sources(root, dataset.spec, exclude_path=control_file)
            result["files"].extend(inventory.files)
            result["issues"].extend(inventory.issues)

        return result

    frozen = _checkpoint(output / "01_sources", {"files": SourceFile, "issues": Issue}, freeze)

    def manifest():
        result = {"files": [], "images": [], "issues": list(frozen["issues"])}

        for dataset in datasets:
            files = [row for row in frozen["files"] if row.dataset_id == dataset.spec.dataset_id]
            inventory = build_manifest(dataset.spec, FileInventory(files, []))
            selected = _select(inventory.images, limit)
            selected_ids = {image.image_id for image in selected}
            result["files"].extend(inventory.files)
            result["images"].extend(selected)
            result["issues"].extend(
                finding
                for finding in inventory.issues
                if finding.image_id is None or finding.image_id in selected_ids
            )

        return result

    built = _checkpoint(
        output / "02_manifest",
        {"files": SourceFile, "images": ImageRecord, "issues": Issue},
        manifest,
    )

    def inspect():
        inventory = inspect_images(root, SourceInventory([], built["images"], []))

        if max_phash_distance is None:
            return {"images": inventory.images, "issues": inventory.issues}

        images, findings = compute_perceptual_hashes(root, inventory.images)
        return {"images": images, "issues": inventory.issues + findings}

    inspected = _checkpoint(
        output / "03_inspection", {"images": ImageRecord, "issues": Issue}, inspect
    )
    images = inspected["images"]

    def canonicalize():
        result = {"annotations": [], "observations": [], "issues": [], "formatting_changes": []}

        for dataset in datasets:
            selected = [image for image in images if image.dataset_id == dataset.spec.dataset_id]
            canonical = read_annotations(root, dataset.spec, selected)
            findings = inspect_sources(dataset.spec, SourceInventory([], selected, []), canonical)
            result["annotations"].extend(canonical.annotations)
            result["observations"].extend(canonical.observations)
            result["issues"].extend(canonical.issues + findings)
            result["formatting_changes"].extend(canonical.formatting_changes)

        return result

    canonical = _checkpoint(
        output / "04_annotations",
        {
            "annotations": Annotation,
            "observations": AnnotationObservation,
            "issues": Issue,
            "formatting_changes": FormattingChange,
        },
        canonicalize,
    )

    mapped = None

    if target_taxonomy is not None:

        def map_annotations():
            result = {"annotations_mapped": [], "issues": []}
            owners = {image.image_id: image.dataset_id for image in images}

            specs = {dataset.spec.dataset_id: dataset.spec for dataset in datasets}

            for row in canonical["annotations"]:
                spec = specs[owners[row.image_id]]

                if row.raw_class_id not in spec.classes or (
                    row.raw_class_name is not None
                    and row.raw_class_name != spec.classes[row.raw_class_id]
                ):
                    raise ValueError(
                        f"Dataset {spec.dataset_id!r}, annotation {row.annotation_id!r}: "
                        f"undeclared source class {row.raw_class_id!r}/{row.raw_class_name!r}"
                    )

            for dataset in datasets:
                spec = dataset.spec
                selected = [
                    row
                    for row in canonical["annotations"]
                    if owners[row.image_id] == spec.dataset_id
                ]

                annotations, findings = apply_mapping(spec, selected, rules, target_taxonomy)

                for row in annotations:
                    if row.mapping_action == MappingAction.UNMAPPED:
                        raise ValueError(
                            f"Dataset {spec.dataset_id!r}, class {row.raw_class_id!r}: "
                            "mapping produced an UNMAPPED annotation"
                        )

                result["annotations_mapped"].extend(annotations)
                result["issues"].extend(findings)

            return result

        mapped = _checkpoint(
            output / "04_mapping",
            {"annotations_mapped": Annotation, "issues": Issue},
            map_annotations,
        )

    def duplicates():
        candidates, findings = find_candidates(
            root, images, max_phash_distance, max_candidates=max_candidates
        )
        decisions, actions, reviews = resolve_candidates(
            [row for row in candidates if row.method == "sha256"], canonical["annotations"], []
        )
        return {
            "duplicate_candidates": candidates,
            "duplicate_decisions": decisions,
            "image_decisions": actions,
            "review_items": reviews,
            "issues": findings,
        }

    duplicated = _checkpoint(
        output / "05_duplicates",
        {
            key: _TABLES[key]
            for key in (
                "duplicate_candidates",
                "duplicate_decisions",
                "image_decisions",
                "review_items",
                "issues",
            )
        },
        duplicates,
    )
    findings = built["issues"] + inspected["issues"] + canonical["issues"] + duplicated["issues"]
    if mapped is not None:
        findings += mapped["issues"]

    unique = {}

    for finding in findings:
        if finding.issue_id in unique and unique[finding.issue_id] != finding:
            raise ValueError(f"Conflicting payload for issue ID {finding.issue_id}")

        unique[finding.issue_id] = finding

    tables = {
        "source_files": built["files"],
        "master_manifest": images,
        "annotations_canonical": canonical["annotations"],
        "observations": canonical["observations"],
        "issues": sorted(unique.values(), key=lambda row: row.issue_id),
        "formatting_changes": canonical["formatting_changes"],
        **{key: rows for key, rows in duplicated.items() if key != "issues"},
    }
    table_types = dict(_TABLES)

    if mapped is not None:
        tables["annotations_mapped"] = mapped["annotations_mapped"]
        table_types["annotations_mapped"] = Annotation

    final = _checkpoint(output / "06_result", table_types, lambda: tables)
    completed = output / "run.json"

    if completed.exists():
        metadata = json.loads(completed.read_text(encoding="utf-8"))

        if (
            not isinstance(metadata, dict)
            or metadata.get("state") != "complete"
            or any(
                type(metadata.get(key)) is not int for key in ("images", "annotations", "issues")
            )
            or not isinstance(metadata.get("scope"), str)
        ):
            raise ValueError(f"Malformed final completion marker: {completed}")

        return metadata

    reports = output / "reports"

    if reports.exists() or reports.is_symlink():
        raise ValueError(
            f"Incomplete generated reports {reports}. Move or remove only these partial reports "
            "manually before resuming, or use a new run directory."
        )

    metadata = {
        "state": "complete",
        "images": len(final["master_manifest"]),
        "annotations": len(final["annotations_canonical"]),
        "issues": len(final["issues"]),
        "scope": "all images under configured image directories"
        if limit is None
        else f"pilot: at most {limit} images per dataset",
        "request": request,
        "mapping": mapping_info,
        "phash_threshold": max_phash_distance,
        "phash_profile": request.get("phash_profile"),
        "coverage": {
            "selected_images": len(final["master_manifest"]),
            "configured_datasets": [dataset.spec.dataset_id for dataset in datasets],
            "phash_requested": max_phash_distance is not None,
            "phash_values": sum(row.perceptual_hash is not None for row in images),
        },
        "completion_meaning": (
            "All required module calls and writes returned successfully; no separate audit."
        ),
    }
    write_reports(
        reports,
        [dataset.spec for dataset in datasets],
        final,
        metadata,
        dataset_metadata={dataset.spec.dataset_id: dataset.metadata for dataset in datasets},
    )
    if mapped is not None:
        annotations = final["annotations_mapped"]
        targets = Counter(row.target_class for row in annotations if row.target_class is not None)
        write_json(
            reports / "mapping_summary.json",
            {
                "enabled": True,
                "canonical_annotations": len(final["annotations_canonical"]),
                "mapped_annotation_records": len(annotations),
                "counts_by_action": {
                    action.value: sum(row.mapping_action == action for row in annotations)
                    for action in MappingAction
                    if action != MappingAction.UNMAPPED
                },
                "targets": [
                    {"target_class": name, "annotations": count}
                    for name, count in sorted(targets.items())
                ],
                "interpretation": (
                    "All actions retain records; inventory reports count original raw classes."
                ),
            },
        )

    write_json(completed, metadata)
    return metadata


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def _read_prelabel_json(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )


def _read_prelabel_model_mapping(path):
    document = _read_prelabel_json(path)
    if (
        type(document) is not dict
        or type(document.get("version")) is not int
        or document["version"] != 1
        or set(document) != {"version", "classes", "joint_box_targets"}
    ):
        raise ValueError("Model mapping must be a version-1 JSON object")

    raw_classes = document["classes"]
    if type(raw_classes) is not dict:
        raise ValueError("Model mapping 'classes' must be an object")

    class_mapping = {}
    for key, target in raw_classes.items():
        if not key.isdecimal():
            raise ValueError(f"Invalid checkpoint class ID: {key!r}")
        class_id = int(key)
        if class_id in class_mapping:
            raise ValueError(f"Duplicate checkpoint class ID: {class_id}")
        if target is not None and (type(target) is not str or not target.strip()):
            raise ValueError(f"Invalid target for checkpoint class {class_id}")
        class_mapping[class_id] = target

    joint_targets = document["joint_box_targets"]
    if (
        type(joint_targets) is not list
        or any(type(name) is not str or not name.strip() for name in joint_targets)
        or len(set(joint_targets)) != len(joint_targets)
    ):
        raise ValueError("joint_box_targets must be a list of unique nonempty class names")

    return class_mapping, frozenset(joint_targets)


def _prelabel_json_digest(value):
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prelabel_checkpoint_directory(output, image_id):
    return output / "checkpoints" / hashlib.sha256(image_id.encode("utf-8")).hexdigest()


def _read_latest_prelabel_attempt(directory, image, run_id):
    if not directory.exists():
        return None, 0
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Invalid image checkpoint directory: {directory}")

    latest = None
    latest_number = 0

    for path in directory.iterdir():
        if path.name.startswith(".pending-"):
            continue
        match = re.fullmatch(r"attempt-(\d{6})", path.name)
        if match is None:
            raise ValueError(f"Unexpected image checkpoint entry: {path}")
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Image checkpoint attempt is not a directory: {path}")

        attempt_number = int(match.group(1))
        outcome_rows = list(read_records(path / "outcome.parquet", PrelabelImageOutcome))
        labels = list(read_records(path / "labels.parquet", GeneratedAnnotation))
        findings = list(read_records(path / "issues.parquet", Issue))

        if len(outcome_rows) != 1:
            raise ValueError(f"Checkpoint must contain one image outcome: {path}")
        outcome = outcome_rows[0]
        if outcome.run_id != run_id or outcome.image_id != image.image_id:
            raise ValueError(f"Checkpoint belongs to a different run or image: {path}")
        if outcome.generated_label_count != len(labels):
            raise ValueError(f"Checkpoint label count mismatch: {path}")
        if any(
            row.run_id != run_id
            or row.image_id != image.image_id
            or row.dataset_id != image.dataset_id
            for row in labels
        ):
            raise ValueError(f"Checkpoint contains a label for another image: {path}")
        if any(row.image_id != image.image_id for row in findings):
            raise ValueError(f"Checkpoint contains an issue for another image: {path}")

        marker = _read_prelabel_json(path / "complete.json")
        expected_marker = {
            "schema_version": 1,
            "run_id": run_id,
            "image_id": image.image_id,
            "attempt": attempt_number,
            "status": outcome.status,
            "label_count": len(labels),
            "issue_count": len(findings),
        }
        if marker != expected_marker:
            raise ValueError(f"Malformed image checkpoint marker: {path / 'complete.json'}")
        if attempt_number <= latest_number:
            raise ValueError(f"Repeated image checkpoint attempt number: {path}")

        latest_number = attempt_number
        latest = (outcome, labels, findings)

    return latest, latest_number


def _write_prelabel_attempt(output, image, run_id, outcome, labels, findings):
    image_directory = _prelabel_checkpoint_directory(output, image.image_id)
    image_directory.mkdir(parents=True, exist_ok=True)
    latest, latest_number = _read_latest_prelabel_attempt(image_directory, image, run_id)
    attempt_number = latest_number + 1
    destination = image_directory / f"attempt-{attempt_number:06d}"

    if destination.exists():
        raise FileExistsError(destination)
    if outcome.generated_label_count != len(labels):
        raise ValueError("Image outcome count does not match labels")
    if any(row.image_id != image.image_id or row.run_id != run_id for row in labels):
        raise ValueError("Attempt labels must belong to the current image and run")

    with tempfile.TemporaryDirectory(prefix=".pending-", dir=image_directory) as temporary:
        stage = Path(temporary)
        write_records(stage / "labels.parquet", labels, GeneratedAnnotation)
        write_records(stage / "outcome.parquet", [outcome], PrelabelImageOutcome)
        write_records(stage / "issues.parquet", findings, Issue)

        marker = {
            "schema_version": 1,
            "run_id": run_id,
            "image_id": image.image_id,
            "attempt": attempt_number,
            "status": outcome.status,
            "label_count": len(labels),
            "issue_count": len(findings),
        }
        write_json(stage / "complete.json", marker)
        stage.rename(destination)

    return attempt_number


def _prelabel_batches(rows, batch_size):
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def _reset_prelabel_gpu_peak(device):
    if device == "cpu":
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable for device {device!r}")
    torch.cuda.reset_peak_memory_stats(device)


def _prelabel_gpu_peak_bytes(device):
    if device == "cpu":
        return None
    import torch

    return torch.cuda.max_memory_allocated(device)


def _verify_prelabel_artifacts(artifact_dir, request_sha256):
    marker_path = artifact_dir / "complete.json"
    if not marker_path.is_file():
        raise ValueError(f"Prelabel artifacts have no completion marker: {artifact_dir}")

    marker = _read_prelabel_json(marker_path)
    run_path = artifact_dir / "run.json"
    run = _read_prelabel_json(run_path)

    if (
        marker.get("schema_version") != 1
        or marker.get("request_sha256") != request_sha256
        or run.get("request_sha256") != request_sha256
        or run.get("status") != "complete"
    ):
        raise ValueError("Prelabel completion marker does not match the run request")

    record_types = {
        "labels": GeneratedAnnotation,
        "outcomes": PrelabelImageOutcome,
        "issues": Issue,
    }
    outputs = marker.get("outputs")
    if type(outputs) is not dict or outputs.keys() != record_types.keys():
        raise ValueError("Prelabel completion marker has an invalid output list")

    for name, record_type in record_types.items():
        reference = outputs[name]
        path = artifact_dir / reference["path"]
        if _file_digest(path) != reference["sha256"]:
            raise ValueError(f"Prelabel output changed after completion: {name}")
        rows = list(read_records(path, record_type))
        if len(rows) != reference["record_count"]:
            raise ValueError(f"Prelabel output count mismatch: {name}")

    if _file_digest(run_path) != marker.get("run_sha256"):
        raise ValueError("Prelabel run record changed after completion")

    return run


def run_prelabel(
    root: Path,
    sources: Path,
    images_path: Path | None,
    annotations_path: Path | None,
    taxonomy_path: Path,
    mapping_rules_path: Path,
    model_mapping_path: Path,
    checkpoint: Path,
    output: Path,
    *,
    resume: bool = False,
    device: str = "cpu",
    imgsz: int = 1280,
    confidence: float = 0.50,
    nms_iou: float = 0.50,
    batch_size: int = 16,
    limit_per_dataset: int | None = 1000,
) -> dict:
    settings = PrelabelInferenceSettings(imgsz, confidence, nms_iou, batch_size)
    if type(resume) is not bool:
        raise ValueError("resume must be Boolean")
    if limit_per_dataset is not None and (
        type(limit_per_dataset) is not int or limit_per_dataset < 1
    ):
        raise ValueError("limit_per_dataset must be a positive integer or None")
    if device != "cpu" and device != "cuda" and re.fullmatch(r"cuda:\d+", device) is None:
        raise ValueError("device must be cpu, cuda or cuda:<index>")

    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)

    input_paths = {
        "sources": Path(sources).resolve(strict=True),
        "taxonomy": Path(taxonomy_path).resolve(strict=True),
        "mapping_rules": Path(mapping_rules_path).resolve(strict=True),
        "model_mapping": Path(model_mapping_path).resolve(strict=True),
        "checkpoint": Path(checkpoint).resolve(strict=True),
    }
    if (images_path is None) != (annotations_path is None):
        raise ValueError("images_path and annotations_path must be supplied together")
    if images_path is not None:
        input_paths["images"] = Path(images_path).resolve(strict=True)
        input_paths["annotations"] = Path(annotations_path).resolve(strict=True)

    if any(not path.is_file() for path in input_paths.values()):
        raise FileNotFoundError("Every prelabel input must be an existing file")

    output = Path(output).absolute()
    if not output.parent.is_dir():
        raise NotADirectoryError(output.parent)
    output = output.parent.resolve(strict=True) / output.name
    if output.is_symlink():
        raise ValueError(f"Prelabel output cannot be a symlink: {output}")

    protected = [root, *(path.parent for path in input_paths.values())]
    if any(
        output.is_relative_to(path) or path.is_relative_to(output)
        for path in protected
    ):
        raise ValueError("Prelabel output must be outside source and input directories")

    if output.exists() and not resume:
        raise FileExistsError(f"Fresh prelabel run requires a new output directory: {output}")
    if resume and (not output.is_dir() or output.is_symlink()):
        raise ValueError("Resume requires an existing non-symlink prelabel run directory")

    input_refs = {
        name: {"path": str(path), "sha256": _file_digest(path)}
        for name, path in input_paths.items()
    }

    datasets = load_datasets(input_paths["sources"])
    taxonomy = load_taxonomy(input_paths["taxonomy"])
    rules = load_rules(
        input_paths["mapping_rules"],
        [dataset.spec for dataset in datasets],
        taxonomy,
    )
    model_class_mapping, joint_box_targets = _read_prelabel_model_mapping(
        input_paths["model_mapping"]
    )

    if images_path is None:
        images = []
        for dataset in datasets:
            discovered = build_manifest(
                dataset.spec,
                freeze_images(root, dataset.spec),
                associate_annotations=False,
            )
            inspected = inspect_images(root, discovered)
            images.extend(inspected.images)
    else:
        images = list(read_records(input_paths["images"], ImageRecord))

    annotation_count = (
        sum(1 for _ in read_records(input_paths["annotations"], Annotation))
        if annotations_path is not None
        else None
    )
    dataset_ids = {dataset.spec.dataset_id for dataset in datasets}
    if any(image.dataset_id not in dataset_ids for image in images):
        raise ValueError("Image manifest references an undeclared dataset")
    if len({image.image_id for image in images}) != len(images):
        raise ValueError("Image manifest contains duplicate image IDs")

    model = load_yolo26s(input_paths["checkpoint"])
    if _file_digest(input_paths["checkpoint"]) != input_refs["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint changed while loading")

    plans = {}
    for dataset in datasets:
        plan = plan_dataset_prelabel(
            dataset.spec,
            images,
            rules,
            taxonomy,
            model.names,
            model_class_mapping,
            joint_box_targets=joint_box_targets,
        )
        if plan is not None:
            plans[plan.dataset_id] = replace(
                plan,
                images=tuple(_select(plan.images, limit_per_dataset)),
            )

    selected_images = [
        {
            "image_id": image.image_id,
            "dataset_id": dataset_id,
            "image_path": image.image_path,
            "image_sha256": image.image_hash,
            "initial_status": "pending",
        }
        for dataset_id, plan in sorted(plans.items())
        for image in plan.images
    ]
    if len({row["image_id"] for row in selected_images}) != len(selected_images):
        raise ValueError("Selected prelabel images must have unique IDs")

    run_options = {
        "root": str(root),
        "device": device,
        "inference": asdict(settings),
        "limit_per_dataset": limit_per_dataset,
        "source_image_count": len(images),
    }
    if annotation_count is not None:
        run_options["annotation_count"] = annotation_count

    request_data = {
        "schema_version": 1,
        "inputs": input_refs,
        "options": run_options,
        "model": {
            "architecture": "YOLO26s",
            "classes": [
                {"class_id": class_id, "name": name}
                for class_id, name in sorted(model.names.items())
            ],
            "class_mapping": {
                str(class_id): model_class_mapping[class_id]
                for class_id in sorted(model_class_mapping)
            },
            "joint_box_targets": sorted(joint_box_targets),
        },
        "datasets": [
            {
                "dataset_id": dataset_id,
                "missing_classes": list(plan.missing_classes),
                "model_class_ids": list(plan.model_class_ids),
            }
            for dataset_id, plan in sorted(plans.items())
        ],
        "selected_images": selected_images,
    }
    request_sha256 = _prelabel_json_digest(request_data)

    if any(_file_digest(path) != input_refs[name]["sha256"] for name, path in input_paths.items()):
        raise ValueError("A prelabel input changed while preparing the run")

    request_path = output / "request.json"
    if resume:
        if not request_path.is_file():
            raise ValueError("Resume requires an existing prelabel request.json")
        stored_request = _read_prelabel_json(request_path)
        if (
            stored_request.get("request_sha256") != request_sha256
            or stored_request.get("request") != request_data
        ):
            raise ValueError("Prelabel inputs or options changed; use a new run directory")

        run_id = stored_request.get("run_id")
        if type(run_id) is not str or not run_id.strip():
            raise ValueError("Malformed prelabel run ID")

        artifact_dir = output / "artifacts"
        if artifact_dir.exists():
            return _verify_prelabel_artifacts(artifact_dir, request_sha256)
    else:
        run_id = uuid.uuid4().hex
        output.mkdir()
        write_json(
            request_path,
            {
                "run_id": run_id,
                "request_sha256": request_sha256,
                "request": request_data,
            },
        )

    (output / "checkpoints").mkdir(exist_ok=True)
    executions_dir = output / "executions"
    executions_dir.mkdir(exist_ok=True)

    execution_numbers = []
    for path in executions_dir.iterdir():
        match = re.fullmatch(r"execution-(\d{6})\.json", path.name)
        if match is None:
            raise ValueError(f"Unexpected prelabel execution entry: {path}")
        execution_numbers.append(int(match.group(1)))
    execution_number = max(execution_numbers, default=0) + 1

    execution_started = time.perf_counter()
    dataset_measurements = {}
    attempted_images = []
    batch_settings = settings

    for dataset_id, plan in sorted(plans.items()):
        dataset_started = time.perf_counter()
        _reset_prelabel_gpu_peak(device)

        pending = []
        for image in plan.images:
            checkpoint_dir = _prelabel_checkpoint_directory(output, image.image_id)
            latest, _ = _read_latest_prelabel_attempt(checkpoint_dir, image, run_id)
            if latest is not None and latest[0].status in ("complete", "skipped"):
                continue

            if image.decode_state != "readable" or not valid_dimensions(image.width, image.height):
                skip_reason = "image_not_readable_with_original_dimensions"
                finding = issue(
                    stage="prelabel",
                    code="image_not_readable",
                    source_ref=image.image_path,
                    message="Image was skipped because it is unreadable or has invalid dimensions.",
                    image_id=image.image_id,
                    source_text=image.decode_state,
                    severity="warning",
                )
                outcome = PrelabelImageOutcome(
                    run_id,
                    image.image_id,
                    dataset_id,
                    "skipped",
                    0,
                    skip_reason=skip_reason,
                )
                _write_prelabel_attempt(output, image, run_id, outcome, [], [finding])
                attempted_images.append(image.image_id)
            else:
                pending.append(image)

        for batch in _prelabel_batches(pending, settings.batch_size):
            try:
                results = predict_batch(
                    model,
                    root,
                    plan,
                    batch,
                    run_id=run_id,
                    settings=batch_settings,
                    device=device,
                )
            except (OSError, ValueError, RuntimeError) as batch_error:
                _LOG.warning(
                    "Prelabel batch failed for %s; retrying images individually: %s",
                    dataset_id,
                    batch_error,
                )
                for image in batch:
                    try:
                        result = predict_batch(
                            model,
                            root,
                            plan,
                            [image],
                            run_id=run_id,
                            settings=batch_settings,
                            device=device,
                        )[0]
                    except (OSError, ValueError, RuntimeError) as image_error:
                        error = f"{type(image_error).__name__}: {image_error}"
                        finding = issue(
                            stage="prelabel",
                            code="image_inference_failed",
                            source_ref=image.image_path,
                            message=(
                                "Inference failed for this image; "
                                "no partial labels were saved."
                            ),
                            image_id=image.image_id,
                            source_text=error,
                        )
                        outcome = PrelabelImageOutcome(
                            run_id,
                            image.image_id,
                            dataset_id,
                            "failed",
                            0,
                            error=error,
                        )
                        _write_prelabel_attempt(output, image, run_id, outcome, [], [finding])
                    else:
                        outcome = PrelabelImageOutcome(
                            run_id,
                            image.image_id,
                            dataset_id,
                            "complete",
                            len(result.annotations),
                        )
                        _write_prelabel_attempt(
                            output,
                            image,
                            run_id,
                            outcome,
                            list(result.annotations),
                            list(result.issues),
                        )
                    attempted_images.append(image.image_id)
            else:
                if {result.image_id for result in results} != {
                    image.image_id for image in batch
                }:
                    raise ValueError("Batched predictions do not cover the requested images")
                result_by_id = {result.image_id: result for result in results}
                for image in batch:
                    result = result_by_id[image.image_id]
                    outcome = PrelabelImageOutcome(
                        run_id,
                        image.image_id,
                        dataset_id,
                        "complete",
                        len(result.annotations),
                    )
                    _write_prelabel_attempt(
                        output,
                        image,
                        run_id,
                        outcome,
                        list(result.annotations),
                        list(result.issues),
                    )
                    attempted_images.append(image.image_id)

        dataset_measurements[dataset_id] = {
            "elapsed_seconds": time.perf_counter() - dataset_started,
            "gpu_peak_memory_bytes": _prelabel_gpu_peak_bytes(device),
            "images_attempted": sum(
                image.image_id in attempted_images for image in plan.images
            ),
        }

    final_outcomes = []
    final_labels = []
    final_issues = []

    for _dataset_id, plan in sorted(plans.items()):
        for image in plan.images:
            latest, _ = _read_latest_prelabel_attempt(
                _prelabel_checkpoint_directory(output, image.image_id),
                image,
                run_id,
            )
            if latest is None:
                raise ValueError(f"Selected image has no saved outcome: {image.image_id}")
            outcome, labels, findings = latest
            final_outcomes.append(outcome)
            final_labels.extend(labels)
            final_issues.extend(findings)

    if time.perf_counter() < execution_started:
        raise RuntimeError("Invalid prelabel execution timer")

    execution_report = {
        "execution": execution_number,
        "run_id": run_id,
        "status": (
            "incomplete"
            if any(row.status == "failed" for row in final_outcomes)
            else "complete"
        ),
        "elapsed_seconds": time.perf_counter() - execution_started,
        "datasets": dataset_measurements,
        "images_attempted": len(attempted_images),
    }
    write_json(executions_dir / f"execution-{execution_number:06d}.json", execution_report)

    failed_ids = [row.image_id for row in final_outcomes if row.status == "failed"]
    if failed_ids:
        return {
            "state": "incomplete",
            "run_id": run_id,
            "output": str(output),
            "failed_images": failed_ids,
            "message": (
                "Resume this run to retry failed images; "
                "no final completion marker was written."
            ),
        }

    if any(row.status == "pending" for row in final_outcomes):
        raise ValueError("Final outcomes still contain pending images")

    image_counts = Counter(row.status for row in final_outcomes)
    labels_by_image = Counter(row.image_id for row in final_labels)
    if any(
        outcome.generated_label_count != labels_by_image[outcome.image_id]
        for outcome in final_outcomes
    ):
        raise ValueError("Final image outcomes and generated-label counts disagree")

    counts_by_dataset = {}
    for dataset_id in sorted(plans):
        dataset_outcomes = [row for row in final_outcomes if row.dataset_id == dataset_id]
        dataset_labels = [row for row in final_labels if row.dataset_id == dataset_id]
        dataset_issues = [row for row in final_issues if row.image_id in {
            outcome.image_id for outcome in dataset_outcomes
        }]
        counts_by_dataset[dataset_id] = {
            "selected_images": len(dataset_outcomes),
            "complete_images": sum(row.status == "complete" for row in dataset_outcomes),
            "skipped_images": sum(row.status == "skipped" for row in dataset_outcomes),
            "failed_images": 0,
            "generated_labels": len(dataset_labels),
            "issues": len(dataset_issues),
        }

    execution_files = sorted(executions_dir.glob("execution-*.json"))
    execution_refs = [
        {
            "path": path.name,
            "sha256": _file_digest(path),
        }
        for path in execution_files
    ]
    output_final = output / "artifacts"
    if output_final.exists():
        raise FileExistsError(output_final)

    with tempfile.TemporaryDirectory(prefix=".artifacts-", dir=output) as temporary:
        stage = Path(temporary)
        output_rows = {
            "labels": (final_labels, GeneratedAnnotation),
            "outcomes": (final_outcomes, PrelabelImageOutcome),
            "issues": (final_issues, Issue),
        }
        output_refs = {}

        for name, (rows, record_type) in output_rows.items():
            path = stage / f"{name}.parquet"
            write_records(path, rows, record_type)
            verified = list(read_records(path, record_type))
            if len(verified) != len(rows):
                raise ValueError(f"Prelabel output verification failed: {name}")
            output_refs[name] = {
                "path": path.name,
                "sha256": _file_digest(path),
                "record_type": record_type.__name__,
                "record_count": len(verified),
            }

        run_record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "complete",
            "model": "YOLO26s",
            "checkpoint": input_refs["checkpoint"],
            "request_sha256": request_sha256,
            "inputs": input_refs,
            "selected_classes": {
                dataset_id: list(plan.missing_classes)
                for dataset_id, plan in sorted(plans.items())
            },
            "inference": asdict(settings),
            "device": device,
            "limit_per_dataset": limit_per_dataset,
            "counts": {
                "datasets": len(plans),
                "selected_images": len(final_outcomes),
                "complete_images": image_counts["complete"],
                "skipped_images": image_counts["skipped"],
                "failed_images": 0,
                "generated_labels": len(final_labels),
                "issues": len(final_issues),
                "by_dataset": counts_by_dataset,
            },
            "measurements": {
                "executions": execution_refs,
                "datasets": dataset_measurements,
            },
            "outputs": output_refs,
        }
        run_path = stage / "run.json"
        write_json(run_path, run_record)

        for name, (_, record_type) in output_rows.items():
            list(read_records(stage / output_refs[name]["path"], record_type))
            if _file_digest(stage / output_refs[name]["path"]) != output_refs[name]["sha256"]:
                raise ValueError(f"Prelabel output changed during finalization: {name}")

        marker = {
            "schema_version": 1,
            "run_id": run_id,
            "request_sha256": request_sha256,
            "run_sha256": _file_digest(run_path),
            "outputs": {
                name: {
                    "path": reference["path"],
                    "sha256": reference["sha256"],
                    "record_count": reference["record_count"],
                }
                for name, reference in output_refs.items()
            },
        }
        write_json(stage / "complete.json", marker)
        stage.rename(output_final)

    return run_record

def run_provisional_pipeline(
    root: Path,
    input_artifacts: dict,
    mapped_annotations: Path,
    taxonomy: Path,
    output: Path,
    *,
    seed: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    duplicate_application: Path | None = None,
    copy_images: bool = False,
    prelabel_run: Path | None = None,
    correction_application: Path | None = None,
) -> dict:
    # Run selection, saved random assignments and export in one fresh directory.
    root = Path(root).resolve(strict=True)
    output = Path(output).absolute()
    mapped_annotations = Path(mapped_annotations).resolve(strict=True)
    taxonomy = Path(taxonomy).resolve(strict=True)
    correction_application_ref = None
    effective_annotations = mapped_annotations

    if correction_application is not None:
        correction_application = Path(correction_application)
        if correction_application.is_symlink():
            raise ValueError("Correction application directory cannot be a symlink")
        correction_application = correction_application.resolve(strict=True)
        if not correction_application.is_dir():
            raise NotADirectoryError(correction_application)

        application_manifest_path = correction_application / "application_manifest.json"
        try:
            application_manifest = json.loads(
                application_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid correction application manifest: {exc}") from exc

        if (
            type(application_manifest) is not dict
            or application_manifest.get("schema") != "correction-application"
            or application_manifest.get("schema_version") != 1
            or type(application_manifest.get("revision")) is not str
            or application_manifest.get("review_complete") is not True
        ):
            raise ValueError("Correction application is invalid or review is incomplete")

        correction_source_root = application_manifest.get("source_root")
        if (
            type(correction_source_root) is not str
            or Path(correction_source_root).resolve(strict=True) != root
        ):
            raise ValueError("Correction application belongs to a different source root")

        base_ref = application_manifest.get("base_annotations_input_ref")
        if (
            type(base_ref) is not dict
            or type(base_ref.get("sha256")) is not str
            or base_ref["sha256"] != _file_digest(mapped_annotations)
        ):
            raise ValueError("Correction application does not match mapped annotations")

        application_artifacts = application_manifest.get("artifacts")
        if type(application_artifacts) is not dict:
            raise ValueError("Correction application is missing artifact references")
        artifact_ref = application_artifacts.get("effective_annotations.parquet")
        if type(artifact_ref) is not dict or type(artifact_ref.get("sha256")) is not str:
            raise ValueError("Correction application is missing effective annotations")

        effective_annotations = (
            correction_application / "effective_annotations.parquet"
        ).resolve(strict=True)
        if (
            not effective_annotations.is_relative_to(correction_application)
            or _file_digest(effective_annotations) != artifact_ref["sha256"]
        ):
            raise ValueError("Correction application annotations are missing or changed")

        correction_application_ref = {
            "path": str(application_manifest_path),
            "sha256": _file_digest(application_manifest_path),
            "revision": application_manifest["revision"],
        }

    if prelabel_run is not None:
        prelabel_run = Path(prelabel_run)
        if prelabel_run.is_symlink():
            raise ValueError("Prelabel run directory cannot be a symlink")
        prelabel_run = prelabel_run.resolve(strict=True)
        if not prelabel_run.is_dir():
            raise NotADirectoryError(prelabel_run)
    config = RandomSplitConfig(seed, train_fraction, val_fraction, test_fraction)

    if not root.is_dir() or not output.parent.is_dir():
        raise ValueError("Source root and output parent must exist as directories")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Fresh provisional pipeline requires a new directory: {output}")

    artifacts = validate_review_artifacts(input_artifacts)
    artifact_paths = [Path(value["path"]).resolve(strict=True) for value in artifacts.values()]
    protected = [
        root,
        mapped_annotations.parent,
        effective_annotations.parent,
        taxonomy.parent,
    ]
    if prelabel_run is not None:
        protected.append(prelabel_run)
    if correction_application is not None:
        protected.append(correction_application)
    protected.extend(path.parent for path in artifact_paths)

    if duplicate_application is not None:
        duplicate_application = Path(duplicate_application).resolve(strict=True)
        protected.append(duplicate_application.parent)

    resolved_output = output.resolve()

    if any(
        resolved_output.is_relative_to(path) or path.is_relative_to(resolved_output)
        for path in protected
    ):
        raise ValueError("Output must be outside source and input-artifact directories")
    if type(copy_images) is not bool:
        raise ValueError("copy_images must be a Boolean")

    output.mkdir()
    selection_path = select_export_images(
        root,
        artifacts,
        effective_annotations,
        taxonomy,
        output / "01_selection",
        duplicate_application=duplicate_application,
        prelabel_run=prelabel_run,
    )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest_ref = selection["manifest_ref"]
    images = list(read_records(Path(manifest_ref["path"]), ImageRecord))
    decision_ref = selection["outputs"]["image_decisions"]
    decisions = list(read_records(selection_path.parent / decision_ref["path"], ImageDecision))
    retained = {row.image_id for row in decisions if row.action == "retain"}
    image_by_id = {row.image_id: row for row in images}
    decision_by_id = {row.image_id: row for row in decisions}

    if (
        len(image_by_id) != len(images)
        or len(decision_by_id) != len(decisions)
        or image_by_id.keys() != decision_by_id.keys()
        or any(row.action not in ("retain", "hold", "exclude") for row in decisions)
    ):
        raise ValueError("Selection decisions must uniquely cover the complete manifest")
    if not retained:
        raise ValueError(
            "Provisional pipeline requires at least one retained image; selection is empty"
        )

    candidate_ref = selection["input_artifacts"]["candidates"]
    candidate_path = Path(candidate_ref["path"])
    candidates = list(read_records(candidate_path, DuplicateCandidate))

    if _file_digest(candidate_path) != candidate_ref["sha256"]:
        raise ValueError("Duplicate candidate artifact changed after selection")
    groups = []

    for candidate in candidates:
        if candidate.method == "sha256":
            members = [
                image_id
                for image_id in (candidate.left_image_id, candidate.right_image_id)
                if image_id in retained
            ]
            if len(members) > 1:
                groups.append(members)

    hashes = {}

    for image_id in retained:
        image_hash = image_by_id[image_id].image_hash
        if image_hash:
            hashes.setdefault(image_hash.lower(), []).append(image_id)

    groups.extend(members for members in hashes.values() if len(members) > 1)
    assignments = assign_random_splits(
        [image_by_id[image_id] for image_id in sorted(retained)],
        config,
        keep_together=groups,
    )
    split_dir = output / "02_splits"
    split_dir.mkdir()
    assignment_path = split_dir / "split_assignments.parquet"
    write_records(assignment_path, assignments, SplitAssignment)
    config_value = asdict(config)
    split_method = {
        "algorithm": "assign_random_splits",
        "version": "1",
        "ordering": (
            "image IDs sorted into duplicate components; components sorted before seeded shuffle"
        ),
        "rounding": (
            "indivisible groups assigned by largest remaining image deficit; requested fractions "
            "are approximate"
        ),
        "duplicate_grouping": (
            "transitive SHA-256 candidate edges plus equal recorded image hashes"
        ),
        "assignment_criterion": (
            "largest remaining image deficit; ties prefer train, then val, then test"
        ),
    }
    write_json(split_dir / "split_config.json", config_value)
    saved_assignments = list(read_records(assignment_path, SplitAssignment))
    saved_config = json.loads((split_dir / "split_config.json").read_text(encoding="utf-8"))
    RandomSplitConfig(**saved_config)
    assignment_by_id = {row.image_id: row.split for row in saved_assignments}

    if (
        saved_config != config_value
        or len(assignment_by_id) != len(saved_assignments)
        or assignment_by_id.keys() != retained
    ):
        raise ValueError("Saved split assignments do not cover retained images exactly once")

    for group in groups:
        sides = {assignment_by_id[image_id] for image_id in group if image_id in retained}
        if len(sides) > 1:
            raise ValueError("A known exact-duplicate group crosses provisional splits")

    fractions = {
        "train": config.train_fraction,
        "val": config.val_fraction,
        "test": config.test_fraction,
    }
    split_counts = {
        name: sum(value == name for value in assignment_by_id.values())
        for name in ("train", "val", "test")
    }
    empty_requested = [
        name for name in ("train", "val", "test") if fractions[name] > 0 and split_counts[name] == 0
    ]

    if empty_requested:
        empty_details = ", ".join(
            f"{name} (fraction={fractions[name]})" for name in empty_requested
        )
        raise ValueError(
            f"Requested positive-fraction partitions are empty: {empty_details}; "
            f"fractions={fractions}; counts={split_counts}. "
            "Adjust the split configuration manually; assignments and duplicate groups "
            "were not changed."
        )

    write_json(
        split_dir / "complete.json",
        {
            "stage": "02_splits",
            "assignment_count": len(saved_assignments),
            "assignment_sha256": _file_digest(assignment_path),
            "config_sha256": _file_digest(split_dir / "split_config.json"),
            "split_counts": split_counts,
        },
    )
    export_path = export_yolo(
        root,
        selection_path,
        assignment_path,
        config_value,
        split_method,
        output / "03_yolo",
        copy_images=copy_images,
    )
    deferred_stages = ["scene_grouping", "negative_identification"]
    limitations = [
        "Random partitions do not establish independence by scene, camera, video or location",
        "The provisional test partition is not a locked scientific test",
        "Selection is positive-only; empty or missing labels are not certified negatives",
    ]
    if correction_application_ref is None:
        deferred_stages.append("motorcycle_correction")
        limitations.append("Motorcycle correction review has not been applied")
    else:
        limitations.append(
            "Completed review does not independently certify all motorcycle-plus-rider boxes"
        )

    metadata = {
        "state": "complete",
        "schema_version": 1,
        "provisional": True,
        "correction_application_ref": correction_application_ref,
        "selection_ref": {
            "path": str(selection_path),
            "sha256": _file_digest(selection_path),
        },
        "assignments_ref": {
            "path": str(assignment_path),
            "sha256": _file_digest(assignment_path),
            "record_count": len(saved_assignments),
        },
        "split_config": config_value,
        "split_method": split_method,
        "export_ref": {"path": str(export_path), "sha256": _file_digest(export_path)},
        "counts": {
            "images": len(images),
            **selection["counts"],
            "assigned": len(saved_assignments),
        },
        "deferred_stages": deferred_stages,
        "limitations": limitations,
        "completion_meaning": (
            "Selection, saved assignments and verified export completed successfully."
        ),
        "operational_assumptions": [
            "One process uses this fresh output directory at a time",
            "Sources and input artifacts remain stable during execution",
            "Interrupted output requires manual cleanup before retrying",
        ],
    }
    write_json(output / "run.json", metadata)
    return metadata
