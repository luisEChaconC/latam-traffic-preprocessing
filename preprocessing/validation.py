import math

from .contracts import Annotation, ImageRecord, Issue, issue


def validate_annotations(images: list[ImageRecord], annotations: list[Annotation]) -> list[Issue]:
    # Validate common pixel geometry without repairing or removing records.
    by_id = {image.image_id: image for image in images}
    findings = []

    for annotation in annotations:
        image = by_id.get(annotation.image_id)
        box = annotation.bbox_xyxy
        reason = None

        if image is None:
            reason = "Annotation refers to an image outside this inventory."
        elif not all(type(size) is int and size > 0 for size in (image.width, image.height)):
            reason = "Original dimensions are unavailable; bounds remain unverified."
        elif not (
            len(box) == 4
            and all(math.isfinite(value) for value in box)
            and 0 <= box[0] < box[2] <= image.width
            and 0 <= box[1] < box[3] <= image.height
        ):
            reason = "Box violates finite, positive-extent or original-image bounds."

        if reason:
            findings.append(
                issue(
                    "validation",
                    "invalid_geometry",
                    annotation.source_ref,
                    reason,
                    image_id=annotation.image_id,
                    annotation_id=annotation.annotation_id,
                )
            )

    return findings
