import math


def valid_dimensions(width: int | None, height: int | None) -> bool:
    # Pixel conversion requires original positive integer dimensions.
    return all(type(size) is int and size > 0 for size in (width, height))


def valid_box(
    bbox_xyxy: tuple[float, float, float, float],
    width: int | None,
    height: int | None,
) -> bool:
    # Check continuous pixel edges without changing the supplied box.
    if not valid_dimensions(width, height):
        return False

    x1, y1, x2, y2 = bbox_xyxy

    return (
        all(math.isfinite(value) for value in bbox_xyxy)
        and 0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )
