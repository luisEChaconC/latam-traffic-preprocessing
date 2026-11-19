import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path


def write_reports(directory: Path, datasets, tables: dict, metadata: dict) -> None:
    # Summarize observed facts; label completeness and final taxonomy stay unapproved.
    directory.mkdir()
    images = tables["master_manifest"]
    annotations = tables["annotations_canonical"]
    issues = tables["issues"]
    observations = tables["observations"]
    candidates = tables["duplicate_candidates"]
    by_image = {image.image_id: image for image in images}
    objects = Counter(row.image_id for row in annotations)
    per_dataset = defaultdict(list)

    for image in images:
        per_dataset[image.dataset_id].append(image)

    summaries, classes, origins, errors = [], [], [], []

    for dataset in datasets:
        spec = dataset.spec
        selected = per_dataset[spec.dataset_id]
        selected_ids = {image.image_id for image in selected}
        states = Counter(row.label_state for row in observations if row.image_id in selected_ids)
        distribution = Counter(
            row.raw_class_name if row.raw_class_name is not None else row.raw_class_id
            for row in annotations
            if row.image_id in selected_ids
        )
        summaries.append(
            {
                "dataset": spec.dataset_id,
                "images": len(selected),
                "source_bytes": sum(
                    row.size_bytes or 0
                    for row in tables["source_files"]
                    if row.dataset_id == spec.dataset_id
                ),
                "readable_images": sum(row.decode_state == "readable" for row in selected),
                "unreadable_images": sum(row.decode_state == "unreadable" for row in selected),
                "annotations": sum(objects[row.image_id] for row in selected),
                "missing_labels": states["missing"],
                "empty_labels": states["empty"],
                "invalid_observations": sum(
                    row.parse_state == "invalid"
                    for row in observations
                    if row.image_id in selected_ids
                ),
                "verified_negatives": 0,
                "original_splits": json.dumps(
                    dict(Counter(row.original_split for row in selected))
                ),
                "resolutions": json.dumps(
                    dict(Counter(f"{row.width}x{row.height}" for row in selected))
                ),
                "class_distribution": json.dumps(dict(distribution)),
            }
        )

        for class_id, name in spec.classes.items():
            classes.append(
                {
                    "dataset": spec.dataset_id,
                    "annotation_format": spec.annotation_format,
                    "class_id": "" if spec.annotation_format == "mio_tcd_csv" else class_id,
                    "raw_class_name": name,
                    "class_definition_source": dataset.metadata.get(
                        "class_definition_source", "config"
                    ),
                    "class_definition_confidence": "declared_source_classes",
                }
            )

        origins.append(
            {
                "dataset": spec.dataset_id,
                "annotation_format": spec.annotation_format,
                "country": dataset.metadata.get("country", "unknown"),
                "country_candidates": json.dumps(dataset.metadata.get("country_candidates", [])),
                "origin_confidence": dataset.metadata.get("origin_confidence", "unknown"),
                "origin_source": dataset.metadata.get("origin_source", "unknown"),
                "license": dataset.metadata.get("license", "unknown"),
            }
        )

    for row in issues:
        image = by_image.get(row.image_id)
        errors.append(
            {
                "dataset": image.dataset_id
                if image
                else next(
                    (
                        dataset.spec.dataset_id
                        for dataset in datasets
                        if row.source_ref.startswith(dataset.spec.root.rstrip("/") + "/")
                    ),
                    "",
                ),
                "image_path": image.image_path if image else "",
                "source_ref": row.source_ref,
                "issue_id": row.issue_id,
                "stage": row.stage,
                "severity": row.severity,
                "error_type": row.code,
                "error_description": row.message,
            }
        )

    _csv(
        directory / "dataset_summary.csv",
        summaries,
        [
            "dataset",
            "images",
            "source_bytes",
            "readable_images",
            "unreadable_images",
            "annotations",
            "missing_labels",
            "empty_labels",
            "invalid_observations",
            "verified_negatives",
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
        ],
    )
    _csv(
        directory / "exact_duplicates.csv",
        [asdict(row) for row in tables["duplicate_decisions"]],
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
        directory / "perceptual_candidates.csv",
        [asdict(row) for row in candidates if row.method == "phash"],
        ["left_image_id", "right_image_id", "method", "distance", "run_id"],
    )
    summary = {
        "images": len(images),
        "annotations": len(annotations),
        "issues": len(issues),
        "issue_codes": dict(Counter(row.code for row in issues)),
        "candidate_methods": dict(Counter(row.method for row in candidates)),
        "datasets": summaries,
        "scope": metadata["scope"],
        "curation": "unapproved: no representatives, exclusions or verified negatives",
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    readiness = {
        "taxonomy_approved": False,
        "mapping_approved": False,
        "duplicate_representatives_approved": False,
        "duplicate_groups_waiting_for_review": len(tables["review_items"]),
        "perceptual_pairs_waiting_for_review": sum(row.method == "phash" for row in candidates),
        "completeness_assessment": "unknown for every image; labels do not prove completeness",
        "verified_negative_images": 0,
        "motorcycle_policy": "box includes motorcycle and rider when present",
        "rider_corrections": "not applied; object association and ambiguous cases require review",
        "subsequent_stages": {
            "harmonization": "review taxonomy, class mappings, labels and duplicate evidence",
            "scenes": "later stage; no camera/video/scene identities inferred by inventory",
            "splits": "requires reviewed groups, duplicate audit and independently locked tests",
            "export": "requires approved taxonomy, valid geometry and completeness evidence",
            "experiments": "requires accepted export, model/resources/licenses and locked tests",
        },
    }
    (directory / "curation_readiness.json").write_text(
        json.dumps(readiness, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "LATAM source inventory",
        f"Scope: {metadata['scope']}",
        f"Images: {len(images)}; annotations: {len(annotations)}; issues: {len(issues)}",
        f"Candidates by method: {summary['candidate_methods']}",
        "Original partitions are metadata, not experimental splits.",
        f"Source entries verified by byte hashes: {metadata['source_hashes_verified']}; "
        f"unverified: {metadata['source_entries_unverified']}.",
        "No negatives, class mapping or duplicate exclusions approved.",
        "MIO example prediction CSV files are hashed as sources, never read as ground truth.",
        "UTUAV supplied labels are missing; unknown completeness is retained.",
        "Missing source images referenced by ground truth remain per-row orphan findings.",
        "See run.json for code/config/dependency profile and verified artifact digests.",
        "",
        "Five real examples from this execution:",
    ]

    for image in images[:5]:
        lines.append(json.dumps({**asdict(image), "annotation_count": objects[image.image_id]}))

    (directory / "inventory_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _csv(path, rows, fallback):
    fields = fallback

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, (list, tuple, dict)) else value
                    for key, value in row.items()
                }
            )
