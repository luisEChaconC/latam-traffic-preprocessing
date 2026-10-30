from pathlib import Path

from .contracts import DatasetSpec, SourceInventory


def freeze_sources(root: Path, spec: DatasetSpec) -> SourceInventory:
    # List source files and calculate checksums without changing the originals.
    raise NotImplementedError
