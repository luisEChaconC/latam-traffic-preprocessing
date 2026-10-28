from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeVar

from .contracts import (
    Annotation,
    AnnotationObservation,
    FormattingChange,
    ImageRecord,
    Issue,
    SourceFile,
)

Record = TypeVar(
    "Record", SourceFile, ImageRecord, Annotation, AnnotationObservation, Issue, FormattingChange
)


def write_records(path: Path, records: Iterable[Record], record_type: type[Record]) -> None:
    # Save records in Parquet format without replacing existing files.
    raise NotImplementedError


def read_records(path: Path, record_type: type[Record]) -> Iterator[Record]:
    # Read Parquet records and check that their fields and types match the expected record.
    raise NotImplementedError


def write_json(path: Path, value: object) -> None:
    # Save processing details as JSON without replacing existing files.
    raise NotImplementedError
