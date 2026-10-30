from collections.abc import Mapping
from pathlib import Path

from .contracts import DuplicateDecision, ImageRecord, Issue, ReviewItem, SceneAssignment


def assign_scenes(
    root: Path,
    images: list[ImageRecord],
    duplicates: list[DuplicateDecision],
    config: Mapping[str, object],
) -> tuple[list[SceneAssignment], list[ReviewItem], list[Issue]]:
    # Group images from the same scene after inventory and send unclear cases for review.
    raise NotImplementedError
