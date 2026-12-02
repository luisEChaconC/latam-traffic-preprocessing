from collections import defaultdict
from dataclasses import replace
from pathlib import PurePosixPath

from .contracts import DatasetSpec, FileInventory, ImageRecord, SourceInventory, issue
from .utils import relative_path, stable_id

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_ANNOTATION_EXTENSIONS = {".txt", ".json", ".xml"}
_SPLITS = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


def build_manifest(
    spec: DatasetSpec,
    inventory: FileInventory,
    *,
    associate_annotations: bool = True,
) -> SourceInventory:
    # Build image identities, original splits and optional YOLO associations
    if type(associate_annotations) is not bool:
        raise ValueError("associate_annotations must be Boolean")

    dataset = PurePosixPath(relative_path(spec.root))
    images_dir = dataset / relative_path(spec.images_dir)
    labels_dir = dataset / relative_path(spec.labels_dir)

    if images_dir == labels_dir:
        raise ValueError("Image and label directories must be different")
    if not spec.annotation_format.strip():
        raise ValueError("annotation_format must not be empty")

    result = SourceInventory(files=[], images=[], issues=list(inventory.issues))
    image_paths: dict[str, PurePosixPath] = {}
    label_paths: dict[str, PurePosixPath] = {}
    seen: set[str] = set()

    for record in sorted(inventory.files, key=lambda record: record.path):
        path = PurePosixPath(relative_path(record.path))

        if record.dataset_id != spec.dataset_id or not path.is_relative_to(dataset):
            raise ValueError(
                f"File does not belong to dataset {spec.dataset_id!r}: {record.path!r}"
            )
        if path.as_posix() in seen:
            raise ValueError(f"Duplicate source path: {record.path!r}")

        seen.add(path.as_posix())

        is_image = (
            record.kind == "file"
            and path.is_relative_to(images_dir)
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        is_label = (
            record.kind == "file"
            and path.is_relative_to(labels_dir)
            and path.suffix.lower() in _ANNOTATION_EXTENSIONS
        )
        kind = "image" if is_image else "annotation" if is_label else "metadata"
        result.files.append(replace(record, kind=kind))

        if associate_annotations and is_label:
            label_paths[record.path] = path
        if not is_image:
            continue

        if associate_annotations:
            image_paths[record.path] = path
        image_id = stable_id(spec.dataset_id, record.path)
        splits = {
            _SPLITS[part.casefold()]
            for part in path.relative_to(dataset).parts[:-1]
            if part.casefold() in _SPLITS
        }

        if len(splits) > 1:
            result.issues.append(
                issue(
                    "manifest",
                    "ambiguous_original_split",
                    record.path,
                    "Conflicting split directory names.",
                    image_id=image_id,
                )
            )

        result.images.append(
            ImageRecord(
                image_id=image_id,
                dataset_id=spec.dataset_id,
                image_path=record.path,
                original_split=next(iter(splits)) if len(splits) == 1 else None,
                annotation_refs=(),
                association_state="missing" if associate_annotations else "not_checked",
                width=None,
                height=None,
                decode_state="not_checked",
                image_hash=record.sha256,
            )
        )

    if associate_annotations:
        _associate(result, spec, image_paths, label_paths, images_dir, labels_dir)
    result.issues.sort(key=lambda finding: (finding.source_ref, finding.code, finding.issue_id))

    return result


def _associate(
    inventory: SourceInventory,
    spec: DatasetSpec,
    image_paths: dict[str, PurePosixPath],
    label_paths: dict[str, PurePosixPath],
    images_dir: PurePosixPath,
    labels_dir: PurePosixPath,
) -> None:
    images_by_key: dict[str, list[str]] = defaultdict(list)
    labels_by_key: dict[str, list[str]] = defaultdict(list)

    for ref, path in image_paths.items():
        images_by_key[path.relative_to(images_dir).with_suffix("").as_posix()].append(ref)

    for ref, path in label_paths.items():
        if path.suffix.lower() == ".txt":
            labels_by_key[path.relative_to(labels_dir).with_suffix("").as_posix()].append(ref)

    supported = spec.annotation_format.strip().casefold() == "yolo_bbox"

    for index, image in enumerate(inventory.images):
        key = image_paths[image.image_path].relative_to(images_dir).with_suffix("").as_posix()
        candidates = labels_by_key.get(key, [])
        state = "missing"
        refs: tuple[str, ...] = ()
        code = "missing_annotation"

        if not supported:
            state, code = "ambiguous", "unsupported_annotation_format"
        elif len(images_by_key[key]) > 1 or len(candidates) > 1:
            state, code = "ambiguous", "ambiguous_annotation"
        elif candidates:
            state, refs = "associated", tuple(candidates)

        inventory.images[index] = replace(image, annotation_refs=refs, association_state=state)

        if state != "associated":
            inventory.issues.append(
                issue(
                    "manifest",
                    code,
                    image.image_path,
                    f"Annotation association is {state} for format {spec.annotation_format!r}.",
                    image_id=image.image_id,
                )
            )

    if supported:
        for ref, path in label_paths.items():
            if path.suffix.lower() != ".txt":
                continue

            key = path.relative_to(labels_dir).with_suffix("").as_posix()

            if key not in images_by_key:
                inventory.issues.append(
                    issue("manifest", "orphan_annotation", ref, "No image has this relative stem.")
                )
