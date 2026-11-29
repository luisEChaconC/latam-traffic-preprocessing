import math
import sys
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Match:
    image_id: str
    class_id: int
    prediction_id: str | None
    box_index: int | None
    confidence: float | None
    iou: float | None


def _iou(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    overlap_width = max(0, min(x2, a2) - max(x1, a1))
    overlap_height = max(0, min(y2, b2) - max(y1, b1))

    if not overlap_width or not overlap_height:
        return 0.0

    width, height = x2 - x1, y2 - y1
    other_width, other_height = a2 - a1, b2 - b1
    intersection = overlap_width * overlap_height
    union = width * height + other_width * other_height - intersection

    if sys.float_info.min <= union < math.inf:
        return intersection / union

    # Use exact products when areas underflow or overflow in floating point.
    intersection = Fraction(overlap_width) * Fraction(overlap_height)
    union = Fraction(width) * Fraction(height) + Fraction(other_width) * Fraction(other_height)

    return float(intersection / (union - intersection))


def _match_group(image_id, class_id, truths, predictions, minimum_iou):
    unmatched = {truth.box_index: truth for truth in truths}

    for prediction in predictions:
        best_index = None
        best_iou = minimum_iou

        # Preordered boxes keep the lowest box index on equal IoU.
        for index, truth in unmatched.items():
            overlap = _iou(prediction.bbox_xyxy, truth.bbox_xyxy)
            if overlap > best_iou or (overlap == best_iou and best_index is None):
                best_index, best_iou = index, overlap

        if best_index is not None:
            del unmatched[best_index]

        yield Match(
            image_id,
            class_id,
            prediction.prediction_id,
            best_index,
            prediction.confidence,
            best_iou if best_index is not None else None,
        )

    for index in unmatched:
        yield Match(image_id, class_id, None, index, None, None)
