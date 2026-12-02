import hashlib
import json
from pathlib import Path

from .contracts import (
    Annotation,
    AnnotationObservation,
    DuplicateCandidate,
    DuplicateDecision,
    ImageRecord,
    Issue,
    ReviewItem,
)
from .storage import read_records
from .viewers.duplicate_label_viewer.duplicate_label_viewer import (
    export_duplicate_label_review,
)

_TABLES = {
    "candidates": ("duplicate_candidates", DuplicateCandidate),
    "groups": ("duplicate_decisions", DuplicateDecision),
    "review_items": ("review_items", ReviewItem),
    "images": ("master_manifest", ImageRecord),
    "annotations": ("annotations_canonical", Annotation),
    "observations": ("observations", AnnotationObservation),
    "issues": ("issues", Issue),
}


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_inventory_review_inputs(run_dir):
    run_dir = Path(run_dir).resolve(strict=True)

    if not run_dir.is_dir():
        raise ValueError("Inventory run must be a directory")

    run_metadata_path = run_dir / "run.json"

    try:
        run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read completed inventory run: {run_metadata_path}") from exc

    if type(run_metadata) is not dict or run_metadata.get("state") != "complete":
        raise ValueError("Duplicate review export requires a completed inventory run")

    result_dir = run_dir / "06_result"
    marker_path = result_dir / "complete.json"

    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read final inventory stage marker: {marker_path}") from exc

    if type(marker) is not dict or marker.get("stage") != "06_result":
        raise ValueError("Inventory final-stage completion marker is invalid")

    tables, artifacts, records = marker.get("tables"), {}, {}

    if type(tables) is not list or not all(type(name) is str for name in tables):
        raise ValueError("Inventory final-stage table list is invalid")

    producer_ref = str(run_metadata_path)

    for role, (table, record_type) in _TABLES.items():
        if table not in tables:
            raise ValueError(f"Completed inventory is missing the {table} table")

        path = (result_dir / f"{table}.parquet").resolve(strict=True)
        records[role] = list(read_records(path, record_type))
        artifacts[role] = {
            "path": str(path),
            "sha256": _digest(path),
            "record_type": record_type.__name__,
            "schema_version": "1",
            "producer_ref": producer_ref,
        }

    return records, artifacts


def export_duplicate_review(root, run_dir, output_dir, preferences_csv):
    records, artifacts = _load_inventory_review_inputs(run_dir)
    index = export_duplicate_label_review(
        root,
        output_dir,
        preferences_csv,
        candidates=records["candidates"],
        groups=records["groups"],
        review_items=records["review_items"],
        images=records["images"],
        annotations=records["annotations"],
        observations=records["observations"],
        issues=records["issues"],
        input_artifacts=artifacts,
    )

    return {"index": str(index), "preferences_csv": str(preferences_csv)}
