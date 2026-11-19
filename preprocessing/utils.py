import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


def stable_id(*parts: str | int) -> str:
    # Create an ID that stays the same whenever the same input values are used.
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_relative_path(value: str) -> str:
    # Normalize a safe relative path, allowing a dataset root of dot.
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Invalid source-relative path: {value!r}")

    path = PurePosixPath(value)

    if path.is_absolute() or PureWindowsPath(value).drive or ".." in path.parts:
        raise ValueError(f"Unsafe source-relative path: {value!r}")

    return path.as_posix()


relative_path = normalize_relative_path


def source_path(root: Path, relative: str) -> Path:
    # Resolve a source path without escaping its root.
    base = root.resolve(strict=True)

    if not base.is_dir():
        raise ValueError(f"Source root is not a directory: {root}")

    try:
        path = (base / relative_path(relative)).resolve()
    except RuntimeError as exc:
        raise ValueError(f"Cyclic source link: {relative!r}") from exc

    if not path.is_relative_to(base):
        raise ValueError(f"Source path escapes runtime root: {relative!r}")

    return path
