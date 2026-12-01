import hashlib
import json
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO
from zipfile import ZipFile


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


class SourceFileReader:
    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"Source root is not a directory: {root}")
        self._archives: dict[Path, ZipFile] = {}

    @contextmanager
    def open(self, relative: str) -> Iterator[BinaryIO]:
        normalized = relative_path(relative)
        parts = PurePosixPath(normalized).parts
        archive_index = next(
            (index for index, part in enumerate(parts) if part.casefold().endswith(".zip")),
            None,
        )

        if archive_index is None:
            path = source_path(self.root, normalized)
            if not stat.S_ISREG(path.stat().st_mode):
                raise OSError(f"Source is not a regular file: {relative!r}")
            with path.open("rb") as stream:
                yield stream
            return

        archive_ref = PurePosixPath(*parts[: archive_index + 1]).as_posix()
        member = PurePosixPath(*parts[archive_index + 1 :]).as_posix()
        if not member or member == ".":
            raise ValueError(f"ZIP source reference has no member: {relative!r}")

        archive_path = source_path(self.root, archive_ref)
        if not archive_path.is_file():
            raise OSError(f"ZIP source is not a regular file: {archive_ref!r}")

        archive = self._archives.get(archive_path)
        if archive is None:
            archive = ZipFile(archive_path)
            self._archives[archive_path] = archive

        info = archive.getinfo(member)
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if (
            info.is_dir()
            or info.flag_bits & 1
            or file_type not in (0, stat.S_IFREG)
        ):
            raise OSError(f"ZIP member is not a readable regular file: {member!r}")
        with archive.open(info) as stream:
            yield stream

    def close(self) -> None:
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()


_ACTIVE_SOURCE_READER: ContextVar[SourceFileReader | None] = ContextVar(
    "active_source_reader", default=None
)


@contextmanager
def source_file_session(root: Path) -> Iterator[SourceFileReader]:
    base = Path(root).resolve(strict=True)
    active = _ACTIVE_SOURCE_READER.get()
    if active is not None and active.root == base:
        yield active
        return

    reader = SourceFileReader(base)
    token = _ACTIVE_SOURCE_READER.set(reader)
    try:
        yield reader
    finally:
        _ACTIVE_SOURCE_READER.reset(token)
        reader.close()


@contextmanager
def open_source_file(root: Path, relative: str) -> Iterator[BinaryIO]:
    with source_file_session(root) as reader:
        with reader.open(relative) as stream:
            yield stream


def source_sha256(root: Path, relative: str) -> str:
    with open_source_file(root, relative) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
