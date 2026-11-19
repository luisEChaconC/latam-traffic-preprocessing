import math
import re
import stat
from collections import Counter
from pathlib import Path

from .contracts import (
    Annotation,
    AnnotationObservation,
    CanonicalResult,
    DatasetSpec,
    FormattingChange,
    ImageRecord,
    issue,
)
from .utils import relative_path, source_path, stable_id


def read_annotations(
    root: Path, spec: DatasetSpec, images: list[ImageRecord], *, report_orphans: bool = False
) -> CanonicalResult:
    # Read associated labels in order, preserving uncertain counts and source evidence.
    base = root.resolve(strict=True)

    if not base.is_dir():
        raise ValueError(f"Source root is not a directory: {root}")

    if not spec.annotation_format.strip():
        raise ValueError("Annotation format must not be empty")

    ids = [image.image_id for image in images]

    if len(ids) != len(set(ids)) or any(image.dataset_id != spec.dataset_id for image in images):
        raise ValueError("Invalid or duplicate image identity")

    if spec.annotation_format.strip().casefold() == "mio_tcd_csv":
        from .mio import read_mio_annotations

        return read_mio_annotations(base, spec, images, report_orphans=report_orphans)

    paths: dict[str, Path] = {}
    path_errors: dict[str, str] = {}
    owners: Counter[Path] = Counter()
    ids: set[str] = set()

    for image in images:
        if image.dataset_id != spec.dataset_id or image.image_id in ids:
            raise ValueError(f"Invalid or duplicate image identity: {image.image_id!r}")

        ids.add(image.image_id)

        for ref in image.annotation_refs:
            if relative_path(ref) != ref:
                raise ValueError(f"Annotation reference must be normalized: {ref!r}")

            try:
                paths[ref] = source_path(base, ref)
            except (ValueError, OSError) as exc:
                path_errors[ref] = str(exc)

        owners.update({paths[ref] for ref in image.annotation_refs if ref in paths})

    result = CanonicalResult([], [], [], [])

    for image in images:

        def finding(code: str, ref: str, message: str, image: ImageRecord = image) -> None:
            result.issues.append(issue("canonical", code, ref, message, image_id=image.image_id))

        def observation(
            ref: str,
            parse: str,
            label: str,
            count: int | None = None,
            image: ImageRecord = image,
        ) -> None:
            result.observations.append(
                AnnotationObservation(
                    image.image_id, ref, spec.annotation_format, parse, label, count
                )
            )

        if not image.annotation_refs:
            # Manifest ambiguity/unsupported formats may have no candidate references.
            # Use image evidence without inventing an associated label path.
            if spec.annotation_format.strip().casefold() != "yolo_bbox":
                observation(image.image_path, "unsupported", "unknown")
                finding(
                    "unsupported_format",
                    image.image_path,
                    f"Unsupported format: {spec.annotation_format!r}",
                )
            elif image.association_state.strip().casefold() == "ambiguous":
                observation(image.image_path, "not_parsed", "unknown")
                finding(
                    "ambiguous_association",
                    image.image_path,
                    "Annotation association requires review.",
                )
            else:
                observation(image.image_path, "not_parsed", "missing")
                finding(
                    "missing_annotation", image.image_path, "No annotation association supplied."
                )

            continue

        ambiguous = (
            image.association_state.strip().casefold() == "ambiguous"
            or len(image.annotation_refs) != 1
            or any(owners[paths[ref]] > 1 for ref in image.annotation_refs if ref in paths)
        )

        for ref in image.annotation_refs:
            if ref in path_errors:
                observation(ref, "invalid", "unknown")
                finding("unreadable_annotation", ref, path_errors[ref])
                continue

            if spec.annotation_format.strip().casefold() != "yolo_bbox":
                observation(ref, "unsupported", "unknown")
                finding(
                    "unsupported_format", ref, f"Unsupported format: {spec.annotation_format!r}"
                )
                continue

            if ambiguous:
                observation(ref, "not_parsed", "unknown")
                finding("ambiguous_association", ref, "Annotation association requires review.")
                continue

            try:
                if not stat.S_ISREG(paths[ref].stat().st_mode):
                    raise OSError(f"Annotation is not a regular file: {ref!r}")

                # Preserve physical line boundaries and original text apart from line terminators.
                with paths[ref].open(encoding="utf-8", newline="") as stream:
                    lines = stream.readlines()
            except FileNotFoundError as exc:
                observation(ref, "not_parsed", "missing")
                finding("missing_annotation", ref, f"Expected associated file is absent: {exc}")
                continue
            except (OSError, UnicodeError) as exc:
                observation(ref, "invalid", "unknown")
                finding("unreadable_annotation", ref, f"Cannot read associated label: {exc}")
                continue

            _read_yolo(spec, image, ref, lines, result)

    return result


def _read_yolo(
    spec: DatasetSpec,
    image: ImageRecord,
    ref: str,
    lines: list[str],
    result: CanonicalResult,
) -> None:
    dimensions_known = all(type(size) is int and size > 0 for size in (image.width, image.height))
    incomplete = False
    nonblank = 0

    for number, physical_line in enumerate(lines, 1):
        before = physical_line.rstrip("\r\n")
        fields = before.split()
        normalized = " ".join(fields)

        # Empty lines are removed; even an already empty line records that removal.
        if not fields or normalized != before:
            result.formatting_changes.append(FormattingChange(ref, number, before, normalized))

        if not fields:
            continue

        nonblank += 1
        line_ref = f"{ref}#line={number}"
        annotation_id = stable_id(spec.dataset_id, ref, number)

        def finding(
            code: str,
            message: str,
            line_ref: str = line_ref,
            annotation_id: str = annotation_id,
            before: str = before,
        ) -> None:
            result.issues.append(
                issue(
                    "canonical",
                    code,
                    line_ref,
                    message,
                    image_id=image.image_id,
                    annotation_id=annotation_id,
                    source_text=before,
                )
            )

        if len(fields) != 5 or re.fullmatch(r"[0-9]+", fields[0]) is None:
            incomplete = True
            finding("invalid_yolo_record", "Expected a nonnegative integer class and four numbers.")
            continue

        try:
            cx, cy, width, height = map(float, fields[1:])
        except ValueError:
            incomplete = True
            finding("invalid_yolo_record", "Box coordinates are not parseable numbers.")
            continue

        if not dimensions_known:
            incomplete = True
            finding(
                "missing_dimensions", "YOLO conversion requires positive integer image dimensions."
            )
            continue

        x1, y1, x2, y2 = (
            (cx - width / 2) * image.width,
            (cy - height / 2) * image.height,
            (cx + width / 2) * image.width,
            (cy + height / 2) * image.height,
        )
        box = (x1, y1, x2, y2)
        result.annotations.append(
            Annotation(
                annotation_id, image.image_id, line_ref, fields[0], spec.classes.get(fields[0]), box
            )
        )

        if not (
            all(math.isfinite(v) for v in (cx, cy, width, height, *box))
            and 0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < width <= 1
            and 0 < height <= 1
            and 0 <= cx - width / 2 < cx + width / 2 <= 1
            and 0 <= cy - height / 2 < cy + height / 2 <= 1
            and 0 <= x1 < x2 <= image.width
            and 0 <= y1 < y2 <= image.height
        ):
            finding(
                "invalid_geometry", "Box violates finite, positive-extent or image-boundary rules."
            )

    result.observations.append(
        AnnotationObservation(
            image.image_id,
            ref,
            spec.annotation_format,
            "invalid" if incomplete else "parsed",
            "nonempty" if nonblank else "empty",
            None if incomplete else nonblank,
        )
    )
