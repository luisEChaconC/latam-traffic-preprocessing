import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from .contracts import DatasetSpec


def write_reports(
    directory: Path,
    datasets: Sequence[DatasetSpec],
    tables: Mapping[str, Sequence],
    metadata: Mapping[str, object],
    *,
    dataset_metadata: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    # Summarize observed facts; label completeness and final taxonomy stay unapproved.
    required = (
        "source_files",
        "master_manifest",
        "annotations_canonical",
        "issues",
        "observations",
        "duplicate_candidates",
    )

    for name in required:
        if name not in tables:
            raise ValueError(f"Missing inventory result: {name}")
    if not isinstance(metadata.get("scope"), str) or not metadata["scope"].strip():
        raise ValueError("Report metadata requires a nonempty scope")

    provenance = {key: dict(value) for key, value in (dataset_metadata or {}).items()}
    # Validate caller metadata before creating any outputs.
    json.dumps({"run": dict(metadata), "datasets": provenance}, allow_nan=False)
    images = tables["master_manifest"]
    annotations = tables["annotations_canonical"]
    issues = tables["issues"]
    observations = tables["observations"]
    candidates = tables["duplicate_candidates"]
    by_image = {image.image_id: image for image in images}
    dataset_ids = {spec.dataset_id for spec in datasets}

    if len(dataset_ids) != len(datasets) or len(by_image) != len(images):
        raise ValueError("Dataset and image identities must be unique")
    if set(provenance) - dataset_ids:
        raise ValueError("Provenance refers to an undeclared dataset")
    if any(row.dataset_id not in dataset_ids for row in [*tables["source_files"], *images]):
        raise ValueError("Source entries and images require declared datasets")
    if any(row.image_id not in by_image for row in annotations):
        raise ValueError("Annotations require images in the supplied manifest")

    objects = Counter(row.image_id for row in annotations)
    per_dataset = defaultdict(list)
    source_owners = defaultdict(set)

    for row in tables["source_files"]:
        source_owners[row.path].add(row.dataset_id)

    def dataset_for(image_id, source_ref):
        if image_id in by_image:
            return by_image[image_id].dataset_id

        return _source_dataset(source_ref, source_owners)

    candidate_methods = Counter()
    incident_pairs = defaultdict(Counter)
    seen_pairs = set()
    method_runs = {}

    for row in candidates:
        if row.method not in ("sha256", "phash"):
            raise ValueError("Unknown duplicate candidate method")
        if row.left_image_id not in by_image or row.right_image_id not in by_image:
            raise ValueError("Duplicate candidates require both images in the supplied manifest")
        if row.left_image_id == row.right_image_id:
            raise ValueError("Duplicate candidate cannot refer twice to the same image")
        if row.method == "sha256" and row.distance is not None:
            raise ValueError("SHA-256 candidate distance must be None")
        if row.method == "phash" and (type(row.distance) is not int or not 0 <= row.distance <= 64):
            raise ValueError("pHash candidate distance must be an integer from 0 through 64")
        if not isinstance(row.run_id, str) or not row.run_id.strip():
            raise ValueError("Duplicate candidates require a nonempty run ID")
        if method_runs.setdefault(row.method, row.run_id) != row.run_id:
            raise ValueError("Candidate runs for the same method must not be mixed")

        key = (row.method, *sorted((row.left_image_id, row.right_image_id)))

        if key in seen_pairs:
            raise ValueError("Repeated candidate pair; reporting does not deduplicate inputs")

        seen_pairs.add(key)
        candidate_methods[row.method] += 1

        for dataset_id in {
            by_image[row.left_image_id].dataset_id,
            by_image[row.right_image_id].dataset_id,
        }:
            incident_pairs[dataset_id][row.method] += 1

    for image in images:
        per_dataset[image.dataset_id].append(image)

    summaries, classes, origins, errors = [], [], [], []

    for spec in datasets:
        info = provenance.get(spec.dataset_id, {})
        selected = per_dataset[spec.dataset_id]
        selected_ids = {image.image_id for image in selected}
        observed = [
            row
            for row in observations
            if dataset_for(row.image_id, row.source_ref) == spec.dataset_id
        ]
        states = Counter(row.label_state for row in observed)
        source_files = [row for row in tables["source_files"] if row.dataset_id == spec.dataset_id]
        counts = Counter(
            (row.raw_class_id, row.raw_class_name)
            for row in annotations
            if row.image_id in selected_ids
        )
        summaries.append(
            {
                "dataset": spec.dataset_id,
                "source_file_records": len(source_files),
                "images": len(selected),
                "source_bytes": sum(
                    row.size_bytes for row in source_files if row.size_bytes is not None
                ),
                "unknown_file_sizes": sum(row.size_bytes is None for row in source_files),
                "readable_images": sum(row.decode_state == "readable" for row in selected),
                "unreadable_images": sum(row.decode_state == "unreadable" for row in selected),
                "unchecked_images": sum(row.decode_state == "not_checked" for row in selected),
                "images_with_sha256_value": sum(row.image_hash is not None for row in selected),
                "images_with_phash_value": sum(row.perceptual_hash is not None for row in selected),
                "annotations": sum(objects[row.image_id] for row in selected),
                "missing_labels": states["missing"],
                "empty_labels": states["empty"],
                "invalid_observations": sum(row.parse_state == "invalid" for row in observed),
                "observation_records": len(observed),
                "finding_records": sum(
                    dataset_for(row.image_id, row.source_ref) == spec.dataset_id for row in issues
                ),
                "exact_candidate_pairs": incident_pairs[spec.dataset_id]["sha256"],
                "perceptual_candidate_pairs": incident_pairs[spec.dataset_id]["phash"],
                "original_splits": [
                    {"split": split, "images": count}
                    for split, count in Counter(row.original_split for row in selected).items()
                ],
                "resolutions": [
                    {"width": width, "height": height, "images": count}
                    for (width, height), count in Counter(
                        (row.width, row.height) for row in selected
                    ).items()
                ],
                "class_distribution": [
                    {"class_id": key[0], "raw_class_name": key[1], "annotations": count}
                    for key, count in counts.items()
                ],
            }
        )

        configured = set(spec.classes.items())

        for class_id, name in sorted(
            configured | counts.keys(), key=lambda key: tuple((v is not None, v or "") for v in key)
        ):
            classes.append(
                {
                    "dataset": spec.dataset_id,
                    "annotation_format": spec.annotation_format,
                    "class_id": class_id,
                    "raw_class_name": name,
                    "declaration": "configured"
                    if (class_id, name) in configured
                    else "observed_only",
                    "annotation_count": counts[(class_id, name)],
                    "class_definition_source": info.get("class_definition_source"),
                    "class_definition_confidence": info.get("class_definition_confidence"),
                }
            )

        origins.append(
            {
                "dataset": spec.dataset_id,
                "annotation_format": spec.annotation_format,
                "country": info.get("country"),
                "country_candidates": info.get("country_candidates"),
                "origin_confidence": info.get("origin_confidence"),
                "origin_source": info.get("origin_source"),
                "license": info.get("license"),
            }
        )

    for row in issues:
        image = by_image.get(row.image_id)
        errors.append(
            {
                "dataset": dataset_for(row.image_id, row.source_ref),
                "image_path": image.image_path if image else "",
                "source_ref": row.source_ref,
                "issue_id": row.issue_id,
                "stage": row.stage,
                "severity": row.severity,
                "error_type": row.code,
                "error_description": row.message,
                "image_id": row.image_id,
                "annotation_id": row.annotation_id,
                "source_text": row.source_text,
            }
        )

    directory = Path(directory)
    directory.mkdir()

    try:
        _write_reports(
            directory,
            tables,
            metadata,
            provenance,
            summaries,
            classes,
            origins,
            errors,
            candidate_methods,
            sum(dataset_for(row.image_id, row.source_ref) is None for row in observations),
        )
    except OSError as exc:
        raise OSError(
            f"Report write failed in {directory}; partial outputs may remain: {exc}"
        ) from exc


def _write_reports(
    directory,
    tables,
    metadata,
    provenance,
    summaries,
    classes,
    origins,
    errors,
    candidate_methods,
    unassigned_observations,
):
    _csv(
        directory / "dataset_summary.csv",
        summaries,
        [
            "dataset",
            "source_file_records",
            "images",
            "source_bytes",
            "unknown_file_sizes",
            "readable_images",
            "unreadable_images",
            "unchecked_images",
            "images_with_sha256_value",
            "images_with_phash_value",
            "annotations",
            "missing_labels",
            "empty_labels",
            "invalid_observations",
            "observation_records",
            "finding_records",
            "exact_candidate_pairs",
            "perceptual_candidate_pairs",
            "original_splits",
            "resolutions",
            "class_distribution",
        ],
    )
    _csv(
        directory / "dataset_classes.csv",
        classes,
        [
            "dataset",
            "annotation_format",
            "class_id",
            "raw_class_name",
            "declaration",
            "annotation_count",
            "class_definition_source",
            "class_definition_confidence",
        ],
    )
    _csv(
        directory / "dataset_metadata.csv",
        origins,
        [
            "dataset",
            "annotation_format",
            "country",
            "country_candidates",
            "origin_confidence",
            "origin_source",
            "license",
        ],
    )
    _csv(
        directory / "validation_errors.csv",
        errors,
        [
            "dataset",
            "image_path",
            "source_ref",
            "issue_id",
            "stage",
            "severity",
            "error_type",
            "error_description",
            "image_id",
            "annotation_id",
            "source_text",
        ],
    )
    _csv(
        directory / "duplicate_decisions.csv",
        (asdict(row) for row in tables.get("duplicate_decisions", ())),
        [
            "decision_id",
            "image_ids",
            "relationship",
            "representative_id",
            "label_conflict",
            "reason",
            "evidence_ref",
        ],
    )
    _csv(
        directory / "exact_duplicates.csv",
        (asdict(row) for row in tables["duplicate_candidates"] if row.method == "sha256"),
        ["left_image_id", "right_image_id", "method", "distance", "run_id"],
    )
    _csv(
        directory / "perceptual_candidates.csv",
        (asdict(row) for row in tables["duplicate_candidates"] if row.method == "phash"),
        ["left_image_id", "right_image_id", "method", "distance", "run_id"],
    )
    _csv(
        directory / "annotation_observations.csv",
        (asdict(row) for row in tables["observations"]),
        ["image_id", "source_ref", "declared_format", "parse_state", "label_state", "record_count"],
    )
    _json(directory / "run_metadata.json", {"run": dict(metadata), "datasets": provenance})
    summary = {
        "report_schema_version": 1,
        "source_file_records": len(tables["source_files"]),
        "images": len(tables["master_manifest"]),
        "annotations": len(tables["annotations_canonical"]),
        "observations": len(tables["observations"]),
        "issues": len(tables["issues"]),
        "distinct_issue_ids": len({row.issue_id for row in tables["issues"]}),
        "unassigned_issues": sum(row["dataset"] is None for row in errors),
        "unassigned_observations": unassigned_observations,
        "issue_codes": dict(Counter(row.code for row in tables["issues"])),
        "candidate_methods": dict(candidate_methods),
        "duplicate_decision_records": len(tables.get("duplicate_decisions", ())),
        "datasets": summaries,
        "original_classes": classes,
        "scope": metadata["scope"],
        "stage_coverage": metadata.get("stages"),
        "coverage": metadata.get("coverage"),
        "limitations": [
            "Counts describe supplied records; upstream stage completeness is caller-reported.",
            "Missing, empty and invalid observations do not establish negatives or completeness.",
            "Exact pairs are star edges, not counts of groups or every equal-file pair.",
            "Perceptual pairs retain producer SHA suppression; omitted pairs are not rebuilt.",
            "Per-dataset pair counts overlap for cross-dataset pairs.",
            "Observation counts are record counts; multiple observations may refer to one image.",
            "Hash-value counts do not verify validity, freshness or source-byte preservation.",
            "CSV nulls are blank; typed pipeline records remain authoritative.",
        ],
    }
    readiness = {
        "assessment": "not_performed_by_reporting",
        "duplicate_decision_records": len(tables.get("duplicate_decisions", ())),
        "review_item_records": len(tables.get("review_items", ())),
        "perceptual_candidate_pairs": candidate_methods["phash"],
    }
    _json(directory / "curation_readiness.json", readiness)
    lines = [
        "LATAM source inventory",
        f"Scope: {metadata['scope']}",
        f"Source file records: {summary['source_file_records']}",
        f"Images: {summary['images']}; objects: {summary['annotations']}; "
        f"findings: {summary['issues']}",
        f"Candidates by method: {summary['candidate_methods']}",
        f"Duplicate decision records supplied: {summary['duplicate_decision_records']}",
        "Stage coverage: " + json.dumps(summary["stage_coverage"], ensure_ascii=False),
        "Processing coverage: " + json.dumps(summary["coverage"], ensure_ascii=False),
        "Original partitions are metadata, not experimental splits.",
        "Reporting performs no semantic approval, duplicate resolution or negative assessment.",
        *summary["limitations"],
        "",
        "Up to five supplied image records:",
    ]

    objects = Counter(row.image_id for row in tables["annotations_canonical"])

    for image in tables["master_manifest"][:5]:
        lines.append(
            json.dumps(
                {**asdict(image), "annotation_count": objects[image.image_id]},
                ensure_ascii=False,
                allow_nan=False,
            )
        )

    with (directory / "inventory_report.txt").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")

    # A summary is published last; a failed write leaves an explicitly incomplete bundle.
    _json(directory / "summary.json", summary)


def _csv(path, rows, fallback):
    fields = fallback

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                    if isinstance(value, (list, tuple, dict))
                    else value
                    for key, value in row.items()
                }
            )


def _json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def _source_dataset(source_ref: str, owners: Mapping[str, set[str]]) -> str | None:
    # Prefer exact known paths, including literal # characters, over record locators.
    while True:
        if source_ref in owners:
            matches = owners[source_ref]
            return next(iter(matches)) if len(matches) == 1 else None

        source_ref, separator, fragment = source_ref.rpartition("#")

        if not separator or not fragment.startswith(("line=", "row=", "annotation_id=")):
            return None
