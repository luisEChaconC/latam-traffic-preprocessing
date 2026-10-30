from pathlib import Path

from .contracts import CanonicalResult, DatasetSpec, ImageRecord


def read_annotations(root: Path, spec: DatasetSpec, images: list[ImageRecord]) -> CanonicalResult:
    # Read labels into the common box format, keeping original classes and reading errors.
    raise NotImplementedError
