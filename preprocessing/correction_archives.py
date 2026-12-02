import hashlib
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import BadZipFile, ZipFile

import yaml

from .canonical import read_annotations
from .contracts import Annotation, DatasetSpec, FileInventory, ImageRecord, SourceFile
from .inspection import inspect_images, inspect_sources
from .manifest import build_manifest
from .mapping import apply_mapping, load_rules, load_taxonomy
from .utils import relative_path, source_path

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class _ArchiveDataset:
    spec: DatasetSpec
    archive_root: str


@dataclass
class CorrectionArchiveRecords:
    images: list[ImageRecord]
    annotations: list[Annotation]
    archives: list[dict]
    preflight: dict


def _read_catalog(archive: ZipFile, path: str) -> dict[str, str]:
    try:
        catalog = yaml.safe_load(archive.read(path).decode("utf-8"))
    except (KeyError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read YOLO class catalog {path!r}: {exc}") from exc

    if not isinstance(catalog, Mapping):
        raise ValueError(f"YOLO class catalog must be a mapping: {path!r}")

    names = catalog.get("names")
    if isinstance(names, list):
        classes = {str(index): name for index, name in enumerate(names)}
    elif isinstance(names, Mapping):
        classes = {}
        for class_id, name in names.items():
            if isinstance(class_id, bool) or not str(class_id).isdecimal():
                raise ValueError(f"Invalid class ID in YOLO catalog {path!r}: {class_id!r}")
            classes[str(class_id)] = name
    else:
        raise ValueError(f"YOLO class catalog has no valid 'names' field: {path!r}")

    if (
        not classes
        or set(classes) != {str(index) for index in range(len(classes))}
        or any(type(name) is not str or not name.strip() for name in classes.values())
    ):
        raise ValueError(f"YOLO catalog classes must be contiguous and named: {path!r}")

    return classes


def _load_datasets(root: Path, config_path: Path) -> list[_ArchiveDataset]:
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read correction archive config {config_path}: {exc}") from exc

    if (
        not isinstance(config, Mapping)
        or type(config.get("version")) is not int
        or config["version"] != 1
        or set(config) != {"version", "datasets"}
        or not isinstance(config.get("datasets"), list)
        or not config["datasets"]
    ):
        raise ValueError("Correction archive config must be a version 1 mapping with datasets")

    result = []
    dataset_ids = set()
    archive_refs = set()

    for entry in config["datasets"]:
        if not isinstance(entry, Mapping) or set(entry) != {
            "dataset_id",
            "archive",
            "archive_root",
        }:
            raise ValueError(
                "Each correction archive requires dataset_id, archive and archive_root"
            )

        dataset_id = entry["dataset_id"]
        archive_ref = entry["archive"]
        archive_root = entry["archive_root"]
        if any(type(value) is not str for value in (dataset_id, archive_ref, archive_root)):
            raise ValueError("Correction archive identifiers and paths must be strings")
        if (
            not dataset_id.strip()
            or "/" in dataset_id
            or "\\" in dataset_id
            or dataset_id in {".", ".."}
            or dataset_id in dataset_ids
        ):
            raise ValueError(f"Invalid or duplicate correction dataset ID: {dataset_id!r}")
        if relative_path(archive_ref) != archive_ref or not archive_ref.casefold().endswith(".zip"):
            raise ValueError(f"Archive must be a normalized relative ZIP path: {archive_ref!r}")
        if relative_path(archive_root) != archive_root or archive_root == ".":
            raise ValueError(f"Archive root must be a normalized relative path: {archive_root!r}")
        if archive_ref in archive_refs:
            raise ValueError(f"Archive is configured more than once: {archive_ref!r}")

        archive_path = source_path(root, archive_ref)
        if not archive_path.is_file():
            raise FileNotFoundError(f"Configured correction archive is missing: {archive_path}")

        catalog_path = (PurePosixPath(archive_root) / "data.yaml").as_posix()
        try:
            with ZipFile(archive_path) as archive:
                classes = _read_catalog(archive, catalog_path)
        except (BadZipFile, OSError) as exc:
            raise ValueError(f"Invalid correction archive {archive_path}: {exc}") from exc

        spec = DatasetSpec(
            dataset_id=dataset_id,
            root=archive_ref,
            images_dir=(PurePosixPath(archive_root) / "images").as_posix(),
            labels_dir=(PurePosixPath(archive_root) / "labels").as_posix(),
            classes=classes,
        )
        dataset_ids.add(dataset_id)
        archive_refs.add(archive_ref)
        result.append(_ArchiveDataset(spec, archive_root))

    return result


def _validate_archive_entries(archive: ZipFile) -> dict[str, object]:
    entries = {}

    for info in archive.infolist():
        name = info.filename.rstrip("/") if info.is_dir() else info.filename
        path = PurePosixPath(name)
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if (
            not name
            or "\\" in name
            or "\x00" in name
            or path.is_absolute()
            or PureWindowsPath(name).drive
            or ".." in path.parts
            or path.as_posix() != name
            or file_type not in (0, stat.S_IFREG, stat.S_IFDIR)
            or (info.is_dir() and file_type == stat.S_IFREG)
            or (not info.is_dir() and file_type == stat.S_IFDIR)
            or info.flag_bits & 1
        ):
            raise ValueError(f"Unsafe or unsupported ZIP member: {info.filename!r}")
        if name in entries:
            raise ValueError(f"Duplicate ZIP member: {name!r}")
        entries[name] = info

    return entries


def _hash_member(archive: ZipFile, info) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with archive.open(info) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    if size != info.file_size:
        raise BadZipFile(f"ZIP member size mismatch: {info.filename!r}")
    return digest.hexdigest(), size


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_correction_archive_records(
    root: Path,
    sources_path: Path,
    mapping_path: Path,
    taxonomy_path: Path,
) -> CorrectionArchiveRecords:
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)

    datasets = _load_datasets(root, Path(sources_path))
    taxonomy = load_taxonomy(Path(taxonomy_path))
    rules = load_rules(mapping_path, [dataset.spec for dataset in datasets], taxonomy)
    images = []
    annotations = []
    archive_refs = []
    dataset_reports = []
    source_issues = []

    for dataset in datasets:
        spec = dataset.spec
        archive_path = source_path(root, spec.root).resolve(strict=True)
        before = archive_path.stat()
        archive_hash = _file_sha256(archive_path)
        source_files = []
        archive_prefix = PurePosixPath(dataset.archive_root)
        images_prefix = archive_prefix / "images"
        labels_prefix = archive_prefix / "labels"

        try:
            with ZipFile(archive_path) as archive:
                entries = _validate_archive_entries(archive)
                if f"{dataset.archive_root}/data.yaml" not in entries:
                    raise ValueError(f"Missing YOLO class catalog in {archive_path}")

                for name, info in sorted(entries.items()):
                    path = PurePosixPath(name)
                    is_image = (
                        not info.is_dir()
                        and path.is_relative_to(images_prefix)
                        and path.suffix.casefold() in _IMAGE_EXTENSIONS
                    )
                    is_label = (
                        not info.is_dir()
                        and path.is_relative_to(labels_prefix)
                        and path.suffix.casefold() == ".txt"
                    )
                    if not (is_image or is_label):
                        continue

                    digest, size = _hash_member(archive, info)
                    source_files.append(
                        SourceFile(
                            dataset_id=spec.dataset_id,
                            path=f"{spec.root}/{name}",
                            kind="file",
                            sha256=digest,
                            size_bytes=size,
                            read_state="ok",
                        )
                    )

                if not any(
                    row.path.startswith(f"{spec.root}/{images_prefix.as_posix()}/")
                    for row in source_files
                ):
                    raise ValueError(f"No supported images found in {archive_path}")
                if not any(
                    row.path.startswith(f"{spec.root}/{labels_prefix.as_posix()}/")
                    for row in source_files
                ):
                    raise ValueError(f"No YOLO labels found in {archive_path}")

            after = archive_path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError(f"Correction archive changed while reading: {archive_path}")
        except (BadZipFile, OSError, RuntimeError) as exc:
            raise ValueError(f"Cannot read correction archive {archive_path}: {exc}") from exc

        inventory = build_manifest(spec, FileInventory(source_files, []))
        inspected = inspect_images(root, inventory)
        canonical = read_annotations(root, spec, inspected.images)
        inspection_issues = inspect_sources(spec, inspected, canonical)
        mapped, mapping_issues = apply_mapping(spec, canonical.annotations, rules, taxonomy)

        images.extend(inspected.images)
        annotations.extend(mapped)
        source_issues.extend(inventory.issues)
        source_issues.extend(inspected.issues)
        source_issues.extend(canonical.issues)
        source_issues.extend(inspection_issues)
        source_issues.extend(mapping_issues)
        archive_refs.append(
            {
                "path": str(archive_path),
                "sha256": archive_hash,
                "size_bytes": before.st_size,
            }
        )
        dataset_reports.append(
            {
                "dataset_id": spec.dataset_id,
                "archive": str(archive_path),
                "images": len(inspected.images),
                "readable_images": sum(row.decode_state == "readable" for row in inspected.images),
                "annotations": len(mapped),
                "associated_images": sum(
                    row.association_state == "associated" for row in inspected.images
                ),
                "missing_annotation_images": sum(
                    row.association_state == "missing" for row in inspected.images
                ),
                "ambiguous_annotation_images": sum(
                    row.association_state == "ambiguous" for row in inspected.images
                ),
            }
        )

    return CorrectionArchiveRecords(
        images=images,
        annotations=annotations,
        archives=archive_refs,
        preflight={
            "datasets": dataset_reports,
            "issues": [asdict(row) for row in source_issues],
            "issue_count": len(source_issues),
        },
    )


