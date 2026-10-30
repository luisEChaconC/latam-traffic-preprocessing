from collections.abc import Mapping
from pathlib import Path

from .contracts import Annotation, AnnotationChange, ImageRecord, ReviewDecision, ReviewItem


def propose_changes(
    root: Path,
    images: list[ImageRecord],
    annotations: list[Annotation],
    policy: Mapping[str, object],
    *,
    base_annotations_ref: str,
) -> tuple[list[AnnotationChange], list[ReviewItem]]:
    # Suggest rider label fixes using the agreed rules and send unclear cases for review.
    raise NotImplementedError


def apply_changes(
    annotations: list[Annotation],
    changes: list[AnnotationChange],
    decisions: list[ReviewDecision],
    *,
    base_annotations_ref: str,
) -> list[Annotation]:
    # Apply approved label changes to the right data version and record what changed.
    raise NotImplementedError
