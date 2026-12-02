import struct
from dataclasses import replace
from pathlib import Path

from .contracts import CanonicalResult, DatasetSpec, Issue, SourceInventory, issue
from .utils import open_source_file


def inspect_images(root: Path, inventory: SourceInventory) -> SourceInventory:
    # Decode unchecked images without changing source files or the input manifest.
    base = root.resolve(strict=True)

    if not base.is_dir():
        raise NotADirectoryError(base)

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "inspect_images requires Pillow; install the package dependencies"
        ) from exc

    result = SourceInventory(files=list(inventory.files), images=[], issues=list(inventory.issues))

    for record in inventory.images:
        if record.decode_state != "not_checked":
            result.images.append(record)
            continue

        try:
            with open_source_file(base, record.image_path) as stream:
                with Image.open(stream) as image:
                    width, height = image.size

                    if image.format == "TIFF":
                        # Pillow may expose oriented TIFF sizes; use the stored width/height tags.
                        tags = image.getexif()
                        width, height = tags[256], tags[257]

                    image.load()
        except (
            OSError,
            ValueError,
            SyntaxError,
            struct.error,
            Image.DecompressionBombError,
        ) as exc:
            result.images.append(
                replace(record, width=None, height=None, decode_state="unreadable")
            )
            result.issues.append(
                issue(
                    stage="image_inspection",
                    code="unreadable_image",
                    source_ref=record.image_path,
                    message=(
                        f"Cannot decode image {record.image_path!r}: {type(exc).__name__}: {exc}"
                    ),
                    image_id=record.image_id,
                )
            )
        else:
            result.images.append(
                replace(record, width=width, height=height, decode_state="readable")
            )

    return result


def inspect_sources(
    spec: DatasetSpec, inventory: SourceInventory, canonical: CanonicalResult
) -> list[Issue]:
    # Report unknown classes, unexpected formats and empty labels using the reader results.
    findings: list[Issue] = []
    know_class_ids = set(spec.classes)

    for annotation in canonical.annotations:
        if annotation.raw_class_id is not None:
            class_exists = annotation.raw_class_id in know_class_ids
        else:
            class_exists = annotation.raw_class_name in spec.classes.values()

        if not class_exists:
            class_description = (
                f"class_id = {annotation.raw_class_id!r}, "
                f"class_name = {annotation.raw_class_name!r}"
            )

            findings.append(
                issue(
                    stage="inspection",
                    code="unknown_class",
                    source_ref=annotation.source_ref,
                    message=(
                        f"Annotation references a class not declared in dataset "
                        f"{spec.dataset_id!r}: {class_description}."
                    ),
                    image_id=annotation.image_id,
                    annotation_id=annotation.annotation_id,
                    source_text=class_description,
                )
            )

    expected_format = spec.annotation_format.strip().casefold()

    for observation in canonical.observations:
        observed_format = observation.declared_format
        normalized_format = (
            observed_format.strip().casefold() if observed_format is not None else ""
        )

        if normalized_format != expected_format:
            display_format = observed_format if observed_format else "<missing>"

            findings.append(
                issue(
                    stage="inspection",
                    code="unexpected_format",
                    source_ref=observation.source_ref,
                    message=(
                        f"Expected annotation format {spec.annotation_format!r}, "
                        f"found {display_format!r}."
                    ),
                    image_id=observation.image_id,
                    source_text=display_format,
                )
            )

        if observation.label_state.strip().casefold() == "empty" or observation.record_count == 0:
            findings.append(
                issue(
                    stage="inspection",
                    code="empty_annotation",
                    source_ref=observation.source_ref,
                    message=(
                        "Annotation contains no objects; review it before treating "
                        "the image as a verified negative."
                    ),
                    image_id=observation.image_id,
                    source_text=observation.label_state,
                    severity="warning",
                )
            )

    return findings
