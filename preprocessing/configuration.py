from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from .contracts import DatasetSpec
from .utils import relative_path


@dataclass(frozen=True)
class InventoryDataset:
    spec: DatasetSpec
    layouts: list[tuple[str, str]]
    metadata: dict


def load_datasets(path: Path) -> list[InventoryDataset]:
    # Load explicit source layouts and original classes, without inferring target mappings.
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError("Inventory config must be a version 1 mapping")
    if not isinstance(config.get("datasets"), list) or not config["datasets"]:
        raise ValueError("Inventory config requires a nonempty dataset list")

    result = []
    ids = set()
    roots = []

    for entry in config["datasets"]:
        if not isinstance(entry, dict):
            raise ValueError("Each dataset must be a mapping")
        required = {"dataset_id", "root", "images_dir", "labels_dir", "classes"}

        if not required <= entry.keys():
            raise ValueError("Dataset is missing required configuration fields")

        spec = DatasetSpec(
            **{
                key: entry[key]
                for key in ("dataset_id", "root", "images_dir", "labels_dir", "classes")
            },
            annotation_format=entry.get("annotation_format", "yolo_bbox"),
        )

        if (
            not isinstance(spec.dataset_id, str)
            or relative_path(spec.dataset_id) != spec.dataset_id
        ):
            raise ValueError("Dataset IDs must be simple normalized names")
        if "/" in spec.dataset_id or spec.dataset_id == "." or spec.dataset_id in ids:
            raise ValueError("Dataset IDs must be unique simple names")
        if not isinstance(spec.classes, dict) or any(
            type(key) is not str or type(value) is not str or not key or not value
            for key, value in spec.classes.items()
        ):
            raise ValueError("Original class IDs and names must be nonempty strings")

        dataset_root = PurePosixPath(relative_path(spec.root))

        if any(
            dataset_root.is_relative_to(other) or other.is_relative_to(dataset_root)
            for other in roots
        ):
            raise ValueError("Dataset source roots must not overlap")

        ids.add(spec.dataset_id)
        roots.append(dataset_root)

        if spec.annotation_format != "yolo_bbox":
            raise ValueError(
                "Inventory supports yolo_bbox; other formats require a separate adapter"
            )
        if "annotation_file" in entry:
            raise ValueError("Shared annotation files require a separate adapter")

        layouts = []

        declared = entry.get("layouts", [[spec.images_dir, spec.labels_dir]])

        if not isinstance(declared, list):
            raise ValueError("Layouts must be a list")

        for layout in declared:
            if not isinstance(layout, list) or len(layout) != 2:
                raise ValueError("Each layout is [images_directory, labels_directory]")

            images, labels = map(relative_path, layout)

            if images == labels or any(
                PurePosixPath(images).is_relative_to(previous)
                or PurePosixPath(previous).is_relative_to(images)
                for previous, _ in layouts
            ):
                raise ValueError("Image layouts must be disjoint and separate from label roots")

            if any(
                PurePosixPath(labels).is_relative_to(previous)
                or PurePosixPath(previous).is_relative_to(labels)
                for _, previous in layouts
            ):
                raise ValueError("Label layouts must be disjoint")

            layouts.append((images, labels))

        if not layouts:
            raise ValueError("At least one layout is required")

        for images, _ in layouts:
            if any(
                PurePosixPath(images).is_relative_to(labels)
                or PurePosixPath(labels).is_relative_to(images)
                for _, labels in layouts
            ):
                raise ValueError("Image and label roots must not overlap")

        metadata = entry.get("metadata", {})

        if not isinstance(metadata, dict):
            raise ValueError("Dataset metadata must be a mapping")

        result.append(InventoryDataset(spec, layouts, metadata))

    return result
