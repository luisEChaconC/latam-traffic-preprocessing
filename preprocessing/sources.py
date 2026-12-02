import hashlib
import os
import stat
from pathlib import Path

from .contracts import DatasetSpec, FileInventory, SourceFile, issue
from .manifest import IMAGE_EXTENSIONS
from .utils import relative_path, source_path


def _signature(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def freeze_sources(
    root: Path, spec: DatasetSpec, *, exclude_path: Path | None = None
) -> FileInventory:
    # List and hash dataset files without decoding or constructing image records.
    base = root.resolve(strict=True)
    if not base.is_dir():
        raise NotADirectoryError(base)

    dataset = source_path(base, spec.root)
    if not dataset.is_dir():
        raise NotADirectoryError(dataset)

    result = FileInventory(files=[], issues=[])

    for path, blocked in _collect_entries(dataset, base, exclude_path):
        ref = path.relative_to(base).as_posix()
        digest, size = None, None
        failures = (
            [(blocked, "Entry was retained without reading its contents.")] if blocked else []
        )

        if not blocked:
            digest, size, failures = _hash_file(dataset, path)

        kind = {"symbolic_directory": "directory", "unsupported_file_type": "special"}.get(
            blocked, "file"
        )

        result.files.append(
            SourceFile(
                spec.dataset_id,
                ref,
                kind,
                digest,
                size,
                "ok" if digest is not None else "unreadable",
            )
        )
        result.issues.extend(issue("sources", code, ref, message) for code, message in failures)

    result.issues.sort(key=lambda finding: (finding.source_ref, finding.code, finding.issue_id))

    return result


def freeze_images(root: Path, spec: DatasetSpec) -> FileInventory:
    base = root.resolve(strict=True)
    if not base.is_dir():
        raise NotADirectoryError(base)

    dataset = source_path(base, spec.root)
    if not dataset.is_dir():
        raise NotADirectoryError(dataset)

    images_dir = Path(relative_path(spec.images_dir))
    current = dataset
    for part in images_dir.parts:
        if part == ".":
            continue

        current /= part
        if not stat.S_ISDIR(current.lstat().st_mode):
            raise NotADirectoryError(current)

    result = FileInventory(files=[], issues=[])
    image_root = Path(relative_path(spec.root)) / images_dir

    for path, blocked in _collect_entries(current, base, None, source_root=dataset):
        relative = path.relative_to(base)
        inside_images = relative.is_relative_to(image_root)
        if inside_images and blocked == "symbolic_directory":
            raise ValueError(f"Symlinked image directory is unsupported: {relative}")
        if not inside_images or relative.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if blocked is not None:
            raise ValueError(f"Unsupported image source path {relative}: {blocked}")

        ref = relative.as_posix()
        digest, size, failures = _hash_file(dataset, path)
        result.files.append(
            SourceFile(
                spec.dataset_id,
                ref,
                "file",
                digest,
                size,
                "ok" if digest is not None else "unreadable",
            )
        )
        result.issues.extend(
            issue("prelabel_sources", code, ref, message) for code, message in failures
        )

    return result


def _collect_entries(
    directory: Path,
    base: Path,
    exclude_path: Path | None,
    *,
    source_root: Path | None = None,
) -> list[tuple[Path, str | None]]:
    # List lexical entries deterministically without traversing directory links.
    entries: list[tuple[Path, str | None]] = []
    source_root = source_root or directory

    def walk(directory: Path) -> None:
        try:
            with os.scandir(directory) as iterator:
                children = sorted(iterator, key=lambda entry: entry.name)

            for entry in children:
                path = Path(entry.path)

                if path == exclude_path:
                    continue

                try:
                    mode = entry.stat(follow_symlinks=False).st_mode
                    if stat.S_ISDIR(mode):
                        walk(path)
                    elif stat.S_ISLNK(mode):
                        target = source_path(source_root, path.relative_to(source_root).as_posix())

                        if target.is_dir():
                            entries.append((path, "symbolic_directory"))
                        elif not target.is_file():
                            entries.append((path, "unreadable_file"))
                        else:
                            entries.append((path, None))
                    elif stat.S_ISREG(mode):
                        entries.append((path, None))
                    else:
                        entries.append((path, "unsupported_file_type"))
                except (ValueError, RuntimeError):
                    entries.append((path, "unsafe_source_path"))
                except OSError:
                    # Failure to classify a directory could hide an entire subtree.
                    raise
        except OSError as exc:
            raise OSError(
                f"Cannot inventory directory {directory.relative_to(base)}: {exc}"
            ) from exc

    walk(directory)

    return sorted(entries, key=lambda entry: entry[0].relative_to(base).as_posix())


def _hash_file(dataset: Path, path: Path) -> tuple[str | None, int | None, list[tuple[str, str]]]:
    # Hash one safe source file and report read failures or metadata changes.
    digest = None
    size = None
    before = None
    failures: list[tuple[str, str]] = []

    try:
        safe_path = source_path(dataset, path.relative_to(dataset).as_posix())

        with safe_path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            size = before.st_size
            checksum = hashlib.sha256()

            while chunk := stream.read(1024 * 1024):
                checksum.update(chunk)

            if _signature(before) != _signature(os.fstat(stream.fileno())):
                raise OSError("Source changed while hashing")

        digest = checksum.hexdigest()
    except (OSError, ValueError, RuntimeError) as exc:
        failures.append(("unreadable_file", str(exc)))

    if before is not None:
        try:
            after_path = source_path(dataset, path.relative_to(dataset).as_posix())
            if _signature(before) != _signature(after_path.stat()):
                raise OSError("Source changed during inventory")
        except (OSError, ValueError, RuntimeError) as exc:
            digest = None
            failures.append(("source_changed", str(exc)))

    return digest, size, failures
