import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


def stable_id(*parts: str | int) -> str:
    # Create an ID that stays the same whenever the same input values are used.
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_relative_path(value: str) -> str:
    # Check a relative path and write it consistently using forward slashes.
    if not value or "\x00" in value or "\\" in value:
        raise ValueError(f"Invalid relative source path: {value!r}")

    path = PurePosixPath(value)

    if path.is_absolute() or PureWindowsPath(value).drive or ".." in path.parts:
        raise ValueError(f"Source path must be relative to root: {value!r}")

    return path.as_posix()


relative_path = normalize_relative_path


def source_path(root: Path, relative: str) -> Path:
    # Locate a file while keeping access inside the source folder, including linked files.
    base = root.resolve(strict=True)
    candidate = base / normalize_relative_path(relative)

    try:
        resolved = candidate.resolve()
    except RuntimeError as exc:
        raise ValueError(f"Cyclic source link: {relative!r}") from exc

    if not resolved.is_relative_to(base):
        raise ValueError(f"Source path escapes root: {relative!r}")

    return resolved
