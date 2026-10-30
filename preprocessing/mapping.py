from pathlib import Path

from .contracts import Annotation, ClassRule, DatasetSpec, Issue


def load_rules(
    path: Path, datasets: list[DatasetSpec], taxonomy: dict[int, str]
) -> list[ClassRule]:
    # Load class rules and check that the original and final classes exist.
    raise NotImplementedError


def apply_mapping(
    spec: DatasetSpec,
    annotations: list[Annotation],
    rules: list[ClassRule],
    taxonomy: dict[int, str],
) -> tuple[list[Annotation], list[Issue]]:
    # Apply class rules without changing label IDs or box positions.
    raise NotImplementedError
