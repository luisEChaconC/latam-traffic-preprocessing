from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from .contracts import DatasetSpec
from .utils import relative_path


@dataclass(frozen=True)
class InventoryDataset:
    spec: DatasetSpec
    layouts: list[tuple[str, str]]
    annotation_file: str | None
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
        layouts = []

        for layout in entry.get("layouts", [[spec.images_dir, spec.labels_dir]]):
            if not isinstance(layout, list) or len(layout) != 2:
                raise ValueError("Each layout is [images_directory, labels_directory]")

            images, labels = map(relative_path, layout)

            if images == labels or any(
                PurePosixPath(images).is_relative_to(previous)
                or PurePosixPath(previous).is_relative_to(images)
                for previous, _ in layouts
            ):
                raise ValueError("Image layouts must be disjoint and separate from label roots")

            layouts.append((images, labels))

        annotation_file = entry.get("annotation_file")

        if annotation_file is not None:
            annotation_file = relative_path(annotation_file)

        metadata = entry.get("metadata", {})

        if not isinstance(metadata, dict):
            raise ValueError("Dataset metadata must be a mapping")

        result.append(InventoryDataset(spec, layouts, annotation_file, metadata))

    return result
