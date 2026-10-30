from pathlib import Path

from .contracts import (
    Annotation,
    DuplicateCandidate,
    DuplicateDecision,
    ImageDecision,
    ImageRecord,
    Issue,
    ReviewDecision,
    ReviewItem,
)


def find_candidates(
    root: Path, images: list[ImageRecord], max_phash_distance: int
) -> tuple[list[DuplicateCandidate], list[Issue]]:
    # Find identical or nearly identical images using the chosen similarity limit.
    raise NotImplementedError


def resolve_candidates(
    candidates: list[DuplicateCandidate],
    annotations: list[Annotation],
    decisions: list[ReviewDecision],
) -> tuple[list[DuplicateDecision], list[ImageDecision], list[ReviewItem]]:
    # Check possible duplicates and their labels, then record what to keep or review.
    raise NotImplementedError
