from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from .contracts import DatasetSpec
from .utils import relative_path


@dataclass(frozen=True)
class InventoryDataset:
    spec: DatasetSpec
    metadata: dict


def load_datasets(path: Path) -> list[InventoryDataset]:
    # Read source declarations without discovery, conversion or class mapping.
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    if (
        not isinstance(config, dict)
        or type(config.get("version")) is not int
        or config["version"] != 1
    ):
        raise ValueError("Inventory config must be a version 1 mapping")
    if set(config) - {"version", "datasets"}:
        raise ValueError("Unsupported inventory configuration options")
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

        if set(entry) - (required | {"annotation_format", "metadata"}):
            raise ValueError("Unsupported dataset options; declare one images_dir/labels_dir pair")

        for name in ("dataset_id", "root", "images_dir", "labels_dir"):
            if not isinstance(entry[name], str):
                raise ValueError(f"{name} must be a string")

        annotation_format = entry.get("annotation_format", "yolo_bbox")

        if (
            not isinstance(annotation_format, str)
            or annotation_format.strip().casefold() != "yolo_bbox"
        ):
            raise ValueError(
                "Inventory supports yolo_bbox; other formats require a separate adapter"
            )

        for name in ("root", "images_dir", "labels_dir"):
            if relative_path(entry[name]) != entry[name]:
                raise ValueError(f"{name} must be a normalized relative path")

        spec = DatasetSpec(
            **{
                key: entry[key]
                for key in ("dataset_id", "root", "images_dir", "labels_dir", "classes")
            },
            annotation_format=annotation_format,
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

        metadata = entry.get("metadata", {})

        if not isinstance(metadata, dict):
            raise ValueError("Dataset metadata must be a mapping")

        result.append(InventoryDataset(spec, metadata))

    return result
