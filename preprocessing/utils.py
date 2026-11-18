import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


def stable_id(*parts: str | int) -> str:
    # Create an ID that stays the same whenever the same input values are used.
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def relative_path(value: str) -> str:
    """Validate a source-relative POSIX path without interpreting parent traversal."""
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Invalid source-relative path: {value!r}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or PureWindowsPath(value).drive
        or ".." in path.parts
        or path == PurePosixPath(".")
        or "#" in value
    ):
        raise ValueError(f"Unsafe source-relative path: {value!r}")
    return path.as_posix()


def source_path(root: Path, relative: str) -> Path:
    """Resolve a source path, rejecting links that escape an existing runtime root."""
    base = root.resolve(strict=True)
    if not base.is_dir():
        raise ValueError(f"Source root is not a directory: {root}")
    path = (base / relative_path(relative)).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Source path escapes runtime root: {relative!r}")
    return path
