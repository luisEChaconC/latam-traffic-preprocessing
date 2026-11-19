import csv
import math
from collections import Counter
from pathlib import Path

from .contracts import (
    Annotation,
    AnnotationObservation,
    CanonicalResult,
    DatasetSpec,
    ImageRecord,
    issue,
)
from .utils import source_path, stable_id


def read_mio_annotations(
    root: Path, spec: DatasetSpec, images: list[ImageRecord], *, report_orphans: bool = False
) -> CanonicalResult:
    # Read only the configured six-column ground-truth CSV, never example predictions.
    result = CanonicalResult([], [], [], [])
    owners: dict[str, list[ImageRecord]] = {}
    refs = {ref for image in images for ref in image.annotation_refs}
    ambiguous = {
        image.image_id
        for image in images
        if image.association_state.strip().casefold() == "ambiguous"
    }

    if len(refs) > 1:
        raise ValueError("MIO-TCD expects one configured shared ground-truth CSV")

    for image in images:
        if image.annotation_refs:
            owners.setdefault(Path(image.image_path).stem, []).append(image)
        else:
            result.observations.append(
                AnnotationObservation(
                    image.image_id,
                    image.image_path,
                    spec.annotation_format,
                    "not_parsed",
                    "unknown" if image.image_id in ambiguous else "missing",
                    None,
                )
            )

    counts: Counter[str] = Counter()
    invalid: set[str] = set()

    for ref in sorted(refs):
        with source_path(root, ref).open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)

            for fields in reader:
                number = reader.line_num
                line_ref = f"{ref}#row={number}"
                candidates = owners.get(fields[0] if fields else "", [])

                if not candidates:
                    if report_orphans:
                        result.issues.append(
                            issue(
                                "canonical",
                                "orphan_annotation",
                                line_ref,
                                "CSV object has no image in the declared full selection.",
                                source_text=",".join(fields),
                            )
                        )

                    continue

                if len(candidates) != 1 or any(image.image_id in ambiguous for image in candidates):
                    for image in candidates:
                        ambiguous.add(image.image_id)

                    result.issues.append(
                        issue(
                            "canonical",
                            "ambiguous_association",
                            line_ref,
                            "CSV association is ambiguous; object retained as evidence.",
                            source_text=",".join(fields),
                        )
                    )
                    continue

                image = candidates[0]
                counts[image.image_id] += 1
                annotation_id = stable_id(spec.dataset_id, ref, number)

                try:
                    if len(fields) != 6 or not fields[1].strip():
                        raise ValueError("Expected image key, class name and four coordinates")

                    x1, y1, x2, y2 = map(float, fields[2:])
                except ValueError as exc:
                    invalid.add(image.image_id)
                    result.issues.append(
                        issue(
                            "canonical",
                            "invalid_csv_record",
                            line_ref,
                            str(exc),
                            image_id=image.image_id,
                            annotation_id=annotation_id,
                            source_text=",".join(fields),
                        )
                    )
                    continue

                # Official MIO evaluation uses inclusive endpoints (width = x2-x1+1).
                result.annotations.append(
                    Annotation(
                        annotation_id,
                        image.image_id,
                        line_ref,
                        None,
                        fields[1],
                        (x1, y1, x2 + 1.0, y2 + 1.0),
                    )
                )

                if not (
                    all(math.isfinite(value) and value.is_integer() for value in (x1, y1, x2, y2))
                    and 0 <= x1 <= x2
                    and 0 <= y1 <= y2
                ):
                    result.issues.append(
                        issue(
                            "canonical",
                            "invalid_geometry",
                            line_ref,
                            "MIO requires finite integer inclusive endpoints and ordered bounds.",
                            image_id=image.image_id,
                            annotation_id=annotation_id,
                            source_text=",".join(fields),
                        )
                    )

    for image in images:
        if not image.annotation_refs:
            continue

        if image.image_id in ambiguous:
            result.observations.append(
                AnnotationObservation(
                    image.image_id,
                    image.annotation_refs[0],
                    spec.annotation_format,
                    "not_parsed",
                    "unknown",
                    None,
                )
            )
            result.issues.append(
                issue(
                    "canonical",
                    "ambiguous_association",
                    image.image_path,
                    "Shared CSV association requires review; no missing-label inference made.",
                    image_id=image.image_id,
                )
            )
            continue

        count = counts[image.image_id]
        result.observations.append(
            AnnotationObservation(
                image.image_id,
                image.annotation_refs[0],
                spec.annotation_format,
                "invalid" if image.image_id in invalid else "parsed" if count else "not_parsed",
                "nonempty" if count else "missing",
                None if image.image_id in invalid or not count else count,
            )
        )

        if not count:
            result.issues.append(
                issue(
                    "canonical",
                    "missing_annotation",
                    image.image_path,
                    "No ground-truth CSV object is present; image is not a verified negative.",
                    image_id=image.image_id,
                )
            )

    return result
