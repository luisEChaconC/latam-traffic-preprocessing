from .contracts import (
    Annotation,
    AnnotationObservation,
    ImageAssessment,
    ImageRecord,
    ReviewDecision,
    ReviewItem,
)


def assess_images(
    images: list[ImageRecord],
    annotations: list[Annotation],
    observations: list[AnnotationObservation],
    decisions: list[ReviewDecision],
    *,
    base_annotations_ref: str,
    taxonomy_ref: str,
) -> tuple[list[ImageAssessment], list[ReviewItem]]:
    # Check label completeness. Empty label files alone do not prove no objects exist.
    raise NotImplementedError
