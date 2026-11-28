import hashlib
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .canonical import read_annotations
from .configuration import load_datasets
from .contracts import (
    Annotation,
    AnnotationObservation,
    DuplicateCandidate,
    DuplicateDecision,
    FileInventory,
    FormattingChange,
    ImageDecision,
    ImageRecord,
    Issue,
    MappingAction,
    RandomSplitConfig,
    ReviewItem,
    SourceFile,
    SourceInventory,
    SplitAssignment,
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
from .reporting import write_reports
from .selection import select_export_images
from .sources import freeze_sources
from .splits import assign_random_splits
from .storage import read_records, write_json, write_records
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
    config: Path,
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
    datasets = load_datasets(config)

    if not root.is_dir() or output.is_relative_to(root):
        raise ValueError("Output must be outside the runtime source tree")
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
            inventory = freeze_sources(root, dataset.spec)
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
) -> dict:
    # Run selection, saved random assignments and export in one fresh directory.
    root = Path(root).resolve(strict=True)
    output = Path(output).absolute()
    mapped_annotations = Path(mapped_annotations).resolve(strict=True)
    taxonomy = Path(taxonomy).resolve(strict=True)
    config = RandomSplitConfig(seed, train_fraction, val_fraction, test_fraction)

    if not root.is_dir() or not output.parent.is_dir():
        raise ValueError("Source root and output parent must exist as directories")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Fresh provisional pipeline requires a new directory: {output}")

    artifacts = validate_review_artifacts(input_artifacts)
    artifact_paths = [Path(value["path"]).resolve(strict=True) for value in artifacts.values()]
    protected = [root, mapped_annotations.parent, taxonomy.parent]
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
        mapped_annotations,
        taxonomy,
        output / "01_selection",
        duplicate_application=duplicate_application,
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
    metadata = {
        "state": "complete",
        "schema_version": 1,
        "provisional": True,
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
        "deferred_stages": [
            "scene_grouping",
            "negative_identification",
            "motorcycle_correction",
        ],
        "limitations": [
            "Random partitions do not establish independence by scene, camera, video or location",
            "The provisional test partition is not a locked scientific test",
            "Selection is positive-only; empty or missing labels are not certified negatives",
            "Motorcycle-plus-rider semantic compliance remains unverified",
        ],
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
