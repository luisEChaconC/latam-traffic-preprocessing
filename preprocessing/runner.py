import csv
import fcntl
import hashlib
import json
import logging
import os
import resource
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import distribution, version
from pathlib import Path

from tqdm import tqdm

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
    ReviewItem,
    SourceFile,
    SourceInventory,
)
from .duplicates import (
    compute_perceptual_hashes,
    find_candidates,
    phash_profile,
    resolve_candidates,
)
from .inspection import inspect_images, inspect_sources
from .manifest import build_manifest
from .reporting import write_reports
from .sources import _collect_entries, freeze_sources
from .storage import read_records, write_json, write_records
from .utils import source_path, stable_id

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


def _file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def _row_digest(rows):
    digest = hashlib.sha256()
    count = 0

    for row in rows:
        # Nonfinite tokens here are digest inputs only; invalid numbers stay in Parquet.
        digest.update(json.dumps(asdict(row), sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
        count += 1

    return count, digest.hexdigest()


def source_snapshot(root, datasets):
    # Include additions/removals and metadata changes; hashes verify bytes separately.
    entries = []

    for dataset in datasets:
        directory = source_path(root, dataset.spec.root)

        for path, blocked in _collect_entries(directory, root):
            stat = path.lstat()
            entries.append(
                [
                    path.relative_to(root).as_posix(),
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    str(path.readlink()) if path.is_symlink() else None,
                    blocked,
                ]
            )

    return sorted(entries)


def _code_snapshot():
    package = Path(__file__).parent

    snapshot = {path.name: _file_hash(path) for path in sorted(package.glob("*.py"))}
    project = package.parent / "pyproject.toml"

    if project.is_file():
        snapshot["pyproject.toml"] = _file_hash(project)
    else:
        installed = distribution("latam-traffic-preprocessing")

        for name in ("METADATA", "entry_points.txt"):
            content = installed.read_text(name)

            if content is None:
                raise ValueError(f"Installed package metadata is missing: {name}")

            snapshot[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return snapshot


@contextmanager
def _run_lock(output):
    path = output / ".inventory.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)

    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Inventory output is locked by another process") from exc

        yield
    finally:
        # Keep this inode: unlinking it would let another process lock a different file.
        os.close(fd)


def _checkpoint(path, types, produce, run_id):
    # Completed local stages are immutable; only this run's partial stages can be retried.
    if path.is_symlink():
        raise ValueError(f"Checkpoint cannot be a symlink: {path}")

    complete = path / "complete.json"

    if complete.exists():
        metadata = json.loads(complete.read_text())

        if metadata["run_id"] != run_id or set(metadata["tables"]) != set(types):
            raise ValueError(f"Checkpoint identity mismatch: {path}")

        result = {}

        for name, record_type in types.items():
            file = path / f"{name}.parquet"
            info = metadata["tables"][name]

            if _file_hash(file) != info["sha256"]:
                raise ValueError(f"Corrupt completed checkpoint: {file}")

            rows = list(read_records(file, record_type))

            if list(_row_digest(rows)) != info["records"]:
                raise ValueError(f"Checkpoint row digest mismatch: {file}")

            result[name] = rows

        _LOG.info("Reused %s", path.name)

        return result

    owner = path / "owner.json"

    if path.exists():
        if not owner.exists() or json.loads(owner.read_text()).get("run_id") != run_id:
            raise ValueError(f"Unrecognized partial checkpoint; refusing to replace: {path}")

        shutil.rmtree(path)

    path.mkdir(parents=True)
    write_json(owner, {"run_id": run_id})
    result = produce()

    if set(result) != set(types):
        raise ValueError("Producer output does not match declared checkpoint tables")

    tables = {}

    for name, record_type in types.items():
        file = path / f"{name}.parquet"
        write_records(file, result[name], record_type)
        observed = _row_digest(read_records(file, record_type))

        if observed != _row_digest(result[name]):
            raise ValueError(f"Written records did not round-trip: {file}")

        tables[name] = {"sha256": _file_hash(file), "records": list(observed)}

    write_json(complete, {"run_id": run_id, "tables": tables})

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
    chunk_size: int = 256,
    max_candidates: int = 2_000_000,
    progress: bool = True,
) -> dict:
    # Run descriptive inventory only; curation and experimental decisions stay separate.
    root = root.resolve(strict=True)
    output = output.resolve()
    datasets = load_datasets(config)

    if not root.is_dir() or output.is_relative_to(root):
        raise ValueError("Output must be outside the runtime source tree")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Image limit must be a positive integer")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Chunk size must be a positive integer")
    if max_phash_distance is not None and (
        type(max_phash_distance) is not int or not 0 <= max_phash_distance <= 64
    ):
        raise ValueError("pHash threshold must be an integer between 0 and 64")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("Candidate limit must be a positive integer")
    if output.exists() and not resume:
        raise FileExistsError(f"Output exists; use --resume or a fresh path: {output}")
    if resume and not (output / "request.json").is_file():
        raise ValueError("Resume requires an existing inventory request")

    output.mkdir(parents=True, exist_ok=True)

    with _run_lock(output):
        return _run(
            root,
            config,
            output,
            datasets,
            resume,
            limit,
            max_phash_distance,
            chunk_size,
            max_candidates,
            progress,
        )


def _run(root, config, output, datasets, resume, limit, radius, chunk_size, maximum, progress):
    started = time.monotonic()
    snapshot = source_snapshot(root, datasets)
    request = {
        "schema_version": 1,
        "root": str(root),
        "python": sys.version,
        "config_sha256": _file_hash(config),
        "datasets": [asdict(dataset) for dataset in datasets],
        "source_snapshot": snapshot,
        "code": _code_snapshot(),
        "phash_profile": phash_profile() if radius is not None else None,
        "dependencies": {
            name: version(name)
            for name in ("Pillow", "pyarrow", "PyYAML", "ImageHash", "numpy", "scipy", "tqdm")
        },
        "limit_per_dataset": limit,
        "phash_threshold": radius,
        "chunk_size": chunk_size,
        "max_candidates": maximum,
    }
    request = json.loads(json.dumps(request))
    run_id = stable_id(json.dumps(request, sort_keys=True))

    if resume:
        if json.loads((output / "request.json").read_text()) != request:
            raise ValueError(
                "Sources, code, config or options changed; cannot reuse this inventory"
            )
    else:
        free = shutil.disk_usage(output).free
        required = max(128 * 1024 * 1024, len(snapshot) * 8192)

        if free < required:
            raise OSError(f"Insufficient disk for metadata: need approximately {required} bytes")

        write_json(output / "request.json", request)
        write_json(
            output / "preflight.json",
            {
                "source_entries": len(snapshot),
                "source_bytes": sum(row[3] for row in snapshot),
                "free_disk_bytes": free,
                "metadata_budget_estimate_bytes": required,
                "strategy": "sequential pixels; 256-image default checkpoints; no corpus copies",
            },
        )

    tables = {name: [] for name in _TABLES}

    for dataset in datasets:
        spec = dataset.spec
        directory = output / "checkpoints" / "datasets" / spec.dataset_id
        _LOG.info("Dataset %s", spec.dataset_id)

        def freeze(spec=spec):
            inventory = freeze_sources(root, spec)
            return {"files": inventory.files, "issues": inventory.issues}

        frozen = _checkpoint(
            directory / "sources", {"files": SourceFile, "issues": Issue}, freeze, run_id
        )

        def manifest(spec=spec, frozen=frozen, dataset=dataset):
            inventory = build_manifest(
                spec,
                FileInventory(frozen["files"], frozen["issues"]),
                layouts=dataset.layouts,
            )
            selected = _select(inventory.images, limit)
            selected_ids = {image.image_id for image in selected}

            return {
                "files": inventory.files,
                "images": selected,
                "issues": [
                    finding
                    for finding in inventory.issues
                    if finding.image_id is None or finding.image_id in selected_ids
                ],
            }

        built = _checkpoint(
            directory / "manifest",
            {
                "files": SourceFile,
                "images": ImageRecord,
                "issues": Issue,
            },
            manifest,
            run_id,
        )
        images = []
        image_issues = []

        for start in tqdm(
            range(0, len(built["images"]), chunk_size), desc=spec.dataset_id, disable=not progress
        ):
            selection = built["images"][start : start + chunk_size]

            def inspect(selection=selection):
                inventory = inspect_images(root, SourceInventory([], selection, []))
                if radius is None:
                    return {"images": inventory.images, "issues": inventory.issues}

                hashed, findings = compute_perceptual_hashes(root, inventory.images)
                return {"images": hashed, "issues": inventory.issues + findings}

            inspected = _checkpoint(
                directory / f"images-{start:08d}",
                {
                    "images": ImageRecord,
                    "issues": Issue,
                },
                inspect,
                run_id,
            )
            images.extend(inspected["images"])
            image_issues.extend(inspected["issues"])

        def canonicalize(spec=spec, images=images):
            result = read_annotations(root, spec, images)
            findings = inspect_sources(spec, SourceInventory([], images, []), result)
            return {
                "annotations": result.annotations,
                "observations": result.observations,
                "issues": result.issues + findings,
                "formatting_changes": result.formatting_changes,
            }

        canonical = _checkpoint(
            directory / "canonical",
            {
                "annotations": Annotation,
                "observations": AnnotationObservation,
                "issues": Issue,
                "formatting_changes": FormattingChange,
            },
            canonicalize,
            run_id,
        )
        tables["source_files"].extend(built["files"])
        tables["master_manifest"].extend(images)
        tables["annotations_canonical"].extend(canonical["annotations"])
        tables["observations"].extend(canonical["observations"])
        tables["formatting_changes"].extend(canonical["formatting_changes"])
        tables["issues"].extend(built["issues"] + image_issues + canonical["issues"])

    def duplicates():
        candidates, findings = find_candidates(
            root,
            tables["master_manifest"],
            radius,
            max_candidates=maximum,
        )
        decisions, actions, reviews = resolve_candidates(
            [row for row in candidates if row.method == "sha256"],
            tables["annotations_canonical"],
            [],
        )
        return {
            "duplicate_candidates": candidates,
            "duplicate_decisions": decisions,
            "image_decisions": actions,
            "review_items": reviews,
            "issues": findings,
        }

    duplicated = _checkpoint(
        output / "checkpoints" / "duplicates",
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
        run_id,
    )

    for key, rows in duplicated.items():
        tables[key].extend(rows)

    # Issue identities may repeat through preservation; differing payloads must not be lost.
    unique = {}

    for finding in tables["issues"]:
        if finding.issue_id in unique and unique[finding.issue_id] != finding:
            raise ValueError(f"Conflicting payload for issue ID {finding.issue_id}")

        unique[finding.issue_id] = finding

    tables["issues"] = sorted(unique.values(), key=lambda row: row.issue_id)
    final = _checkpoint(output / "result", _TABLES, lambda: tables, run_id)

    # Rehash original files to establish byte preservation across all processing stages.
    for dataset in datasets:
        current = freeze_sources(root, dataset.spec)
        expected = {
            row.path: row.sha256
            for row in tables["source_files"]
            if row.dataset_id == dataset.spec.dataset_id
        }

        if {row.path: row.sha256 for row in current.files} != expected:
            raise ValueError("Source bytes changed during inventory; result is not approved")

    verified_sources = sum(row.sha256 is not None for row in tables["source_files"])
    unverified_sources = len(tables["source_files"]) - verified_sources
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "state": "complete",
        "scope": "all images in configured local sources"
        if limit is None
        else f"pilot: at most {limit} images per dataset",
        "source_bytes_preserved": unverified_sources == 0,
        "source_entries": len(snapshot),
        "source_hashes_verified": verified_sources,
        "source_entries_unverified": unverified_sources,
        "images": len(final["master_manifest"]),
        "annotations": len(final["annotations_canonical"]),
        "issues": len(final["issues"]),
        "elapsed_seconds_this_invocation": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "phash_profile": request["phash_profile"],
        "phash_threshold": radius,
        "stages": {
            "sources": "complete",
            "manifest": "complete",
            "inspection": "complete",
            "canonical_and_shared_validation": "complete",
            "duplicates": "complete",
            "persistence_readback": "verified",
        },
        "coverage": {
            "selected_images": len(final["master_manifest"]),
            "configured_datasets": [dataset.spec.dataset_id for dataset in datasets],
            "all_configured_source_entries_hashed": unverified_sources == 0,
            "phash_requested": radius is not None,
            "phash_values": sum(
                row.perceptual_hash is not None for row in final["master_manifest"]
            ),
        },
        "curation_approved": False,
        "experimental_splits_created": False,
    }
    reports = output / "reports"

    if not (output / "run.json").exists():
        report_owner = output / "reports-owner.json"

        if reports.exists():
            if (
                reports.is_symlink()
                or not report_owner.is_file()
                or json.loads(report_owner.read_text()).get("run_id") != run_id
            ):
                raise ValueError("Unrecognized reports; refusing to replace existing output")

            shutil.rmtree(reports)
        if not report_owner.exists():
            write_json(report_owner, {"run_id": run_id})

        write_reports(
            reports,
            [dataset.spec for dataset in datasets],
            final,
            metadata,
            dataset_metadata={dataset.spec.dataset_id: dataset.metadata for dataset in datasets},
        )
        for path in reports.glob("*.json"):
            json.loads(path.read_text(encoding="utf-8"))

        for path in reports.glob("*.csv"):
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream, strict=True)

                if not next(reader, None):
                    raise ValueError(f"Report has no header: {path}")

                for _ in reader:
                    pass

        summary = json.loads((reports / "summary.json").read_text(encoding="utf-8"))

        if any(summary[key] != metadata[key] for key in ("images", "annotations", "issues")):
            raise ValueError("Report counts do not match verified records")

        if (
            source_snapshot(root, datasets) != snapshot
            or _code_snapshot() != request["code"]
            or _file_hash(config) != request["config_sha256"]
            or any(version(name) != value for name, value in request["dependencies"].items())
        ):
            raise ValueError("Sources or code changed while processing; no completed run published")

        metadata["artifacts"] = {
            path.relative_to(output).as_posix(): _file_hash(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != ".inventory.lock"
        }
        write_json(output / "run.json", metadata)
    else:
        metadata = json.loads((output / "run.json").read_text())

        if metadata.get("run_id") != run_id or metadata.get("state") != "complete":
            raise ValueError("Completed run metadata is incompatible")

        for name, digest in metadata["artifacts"].items():
            if _file_hash(output / name) != digest:
                raise ValueError(f"Completed run artifact was changed: {name}")

    _LOG.info("Complete: %s images, %s annotations", metadata["images"], metadata["annotations"])

    return metadata
