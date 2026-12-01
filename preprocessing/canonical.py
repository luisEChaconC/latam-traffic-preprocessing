import io
import math
import re
import stat
from collections import Counter
from pathlib import Path, PurePosixPath

from .contracts import (
    Annotation,
    AnnotationObservation,
    CanonicalResult,
    DatasetSpec,
    FormattingChange,
    ImageRecord,
    issue,
)
from .utils import open_source_file, relative_path, source_path, stable_id
from .validation import valid_box, valid_dimensions


def read_annotations(root: Path, spec: DatasetSpec, images: list[ImageRecord]) -> CanonicalResult:
    # Read associated labels in order, preserving uncertain counts and source evidence.
    base = root.resolve(strict=True)

    if not base.is_dir():
        raise ValueError(f"Source root is not a directory: {root}")

    if not spec.annotation_format.strip():
        raise ValueError("Annotation format must not be empty")

    paths: dict[str, Path | str] = {}
    owners: Counter[Path | str] = Counter()
    ids: set[str] = set()

    for image in images:
        if image.dataset_id != spec.dataset_id or image.image_id in ids:
            raise ValueError(f"Invalid or duplicate image identity: {image.image_id!r}")

        ids.add(image.image_id)

        for ref in image.annotation_refs:
            if relative_path(ref) != ref:
                raise ValueError(f"Annotation reference must be normalized: {ref!r}")

            if any(
                part.casefold().endswith(".zip")
                for part in PurePosixPath(ref).parts
            ):
                paths[ref] = ref
            else:
                paths[ref] = source_path(base, ref)

        owners.update({paths[ref] for ref in image.annotation_refs})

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
            or any(owners[paths[ref]] > 1 for ref in image.annotation_refs)
        )

        for ref in image.annotation_refs:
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
                path = paths[ref]
                if isinstance(path, Path) and not stat.S_ISREG(path.stat().st_mode):
                    raise OSError(f"Annotation is not a regular file: {ref!r}")

                with open_source_file(base, ref) as binary:
                    text = binary.read().decode("utf-8")
                lines = io.StringIO(text, newline="").readlines()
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
    dimensions_known = valid_dimensions(image.width, image.height)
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
            all(math.isfinite(v) for v in (cx, cy, width, height))
            and 0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < width <= 1
            and 0 < height <= 1
            and 0 <= cx - width / 2 < cx + width / 2 <= 1
            and 0 <= cy - height / 2 < cy + height / 2 <= 1
            and valid_box(box, image.width, image.height)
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
