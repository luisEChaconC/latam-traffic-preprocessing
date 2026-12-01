import math

from .contracts import GeneratedAnnotation, ImageRecord, Issue, issue
from .validation import valid_box


def admit_prediction(
    image: ImageRecord,
    *,
    annotation_id: str,
    target_class: str,
    bbox_xyxy: tuple[float, float, float, float],
    confidence: float,
    run_id: str,
) -> tuple[GeneratedAnnotation | None, Issue | None]:
    structurally_valid = (
        type(bbox_xyxy) is tuple
        and len(bbox_xyxy) == 4
        and all(
            type(value) in (int, float) and math.isfinite(value)
            for value in bbox_xyxy
        )
    )

    if not structurally_valid or not valid_box(bbox_xyxy, image.width, image.height):
        finding = issue(
            stage="prelabel",
            code="invalid_generated_geometry",
            source_ref=image.image_path,
            message="Generated box is invalid for the original image and was not accepted.",
            image_id=image.image_id,
            annotation_id=annotation_id,
            source_text=repr(bbox_xyxy),
        )
        return None, finding

    accepted_box = (
        float(bbox_xyxy[0]),
        float(bbox_xyxy[1]),
        float(bbox_xyxy[2]),
        float(bbox_xyxy[3]),
    )
    annotation = GeneratedAnnotation(
        annotation_id=annotation_id,
        image_id=image.image_id,
        dataset_id=image.dataset_id,
        target_class=target_class,
        bbox_xyxy=accepted_box,
        confidence=float(confidence),
        run_id=run_id,
    )
    return annotation, None