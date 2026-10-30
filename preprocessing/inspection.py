from .contracts import CanonicalResult, DatasetSpec, Issue, SourceInventory


def inspect_sources(
    spec: DatasetSpec, inventory: SourceInventory, canonical: CanonicalResult
) -> list[Issue]:
    # Report unknown classes, unexpected formats and empty labels using the reader results.
    raise NotImplementedError
