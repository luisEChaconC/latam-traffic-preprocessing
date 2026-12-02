import hashlib
import json
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

import yaml

from .contracts import DatasetSpec
from .storage import validate_json
from .utils import relative_path, source_path


@dataclass(frozen=True)
class InventoryDataset:
    spec: DatasetSpec
    metadata: dict


def load_datasets(path: Path) -> list[InventoryDataset]:
    # Read source declarations without discovery, conversion or class mapping.
    return _parse_datasets(yaml.safe_load(path.read_text(encoding="utf-8")))


class _UniqueKeyLoader(yaml.SafeLoader):
    def __init__(self, stream):
        super().__init__(stream)
        self.checked_mappings = set()

    def flatten_mapping(self, node):
        # Check explicit keys before PyYAML expands merge defaults.
        if node in self.checked_mappings:
            return super().flatten_mapping(node)

        self.checked_mappings.add(node)
        seen = set()
        merge_key = object()

        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                if merge_key in seen:
                    raise ValueError("Duplicate YAML merge key: '<<'")
                seen.add(merge_key)
                continue

            key = (
                key_node.value
                if key_node.tag == "tag:yaml.org,2002:value"
                else self.construct_object(key_node)
            )
            try:
                if key in seen:
                    raise ValueError(f"Duplicate YAML mapping key: {key!r}")
                seen.add(key)
            except TypeError as exc:
                raise ValueError("YAML mapping keys must be hashable") from exc

        return super().flatten_mapping(node)


def _read_inventory_config(path: Path, *, discovered: bool) -> tuple[list[InventoryDataset], dict]:
    try:
        if discovered and not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("Expected a regular, non-symlink sources.yaml file")

        contents = path.read_bytes()
        loader = _UniqueKeyLoader if discovered else yaml.SafeLoader

        try:
            declarations = yaml.load(contents.decode("utf-8"), Loader=loader)
        except (AttributeError, IndexError, KeyError, OverflowError, TypeError) as exc:
            raise ValueError(f"Malformed YAML value: {exc}") from exc

        datasets = _parse_datasets(declarations, discovered=discovered)

        if discovered:
            if datasets[0].spec.root != ".":
                raise ValueError("Discovered dataset must have root: .")
            validate_json(datasets[0].metadata, context="metadata")
            json.dumps(declarations, ensure_ascii=False).encode("utf-8")
    except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"Invalid inventory config {path}: {exc}") from exc

    return datasets, {"path": str(path.absolute()), "sha256": hashlib.sha256(contents).hexdigest()}


def load_inventory_configs(root: Path, config: Path | None) -> tuple[list[InventoryDataset], dict]:
    if config is not None:
        datasets, provenance = _read_inventory_config(config, discovered=False)
        return datasets, {"mode": "central", "files": [provenance]}

    datasets = []
    files = []
    unconfigured = []
    ids = set()
    roots = []

    for child in sorted(root.iterdir(), key=lambda path: path.name):
        mode = child.lstat().st_mode

        if stat.S_ISLNK(mode) and child.is_dir():
            raise ValueError(f"Symlinked dataset directory: {child}")
        if not stat.S_ISDIR(mode):
            continue

        try:
            str(child).encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"Dataset directory path is not valid UTF-8: {child!r}") from exc

        with os.scandir(child) as entries:
            path = next(
                (Path(entry.path) for entry in entries if entry.name == "sources.yaml"), None
            )

        if path is None:
            unconfigured.append(child.name)
            continue

        effective_root = source_path(root, child.name)
        declarations, provenance = _read_inventory_config(path, discovered=True)
        dataset = declarations[0]
        spec = dataset.spec

        if spec.dataset_id in ids:
            raise ValueError(f"{path}: Duplicate dataset ID {spec.dataset_id!r}")
        if any(
            effective_root.is_relative_to(other) or other.is_relative_to(effective_root)
            for other in roots
        ):
            raise ValueError(f"{path}: Dataset source roots must not overlap")

        for name in ("images_dir", "labels_dir"):
            try:
                source_path(effective_root, getattr(spec, name))
            except ValueError as exc:
                raise ValueError(f"{path}: Invalid {name}: {exc}") from exc

        ids.add(spec.dataset_id)
        roots.append(effective_root)
        datasets.append(replace(dataset, spec=replace(spec, root=child.name)))
        files.append(provenance)

    if not datasets:
        raise ValueError(f"No sources.yaml configurations found in immediate children of {root}")

    return datasets, {"mode": "discovery", "files": files, "unconfigured_directories": unconfigured}


def _parse_datasets(config: object, *, discovered: bool = False) -> list[InventoryDataset]:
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
    if discovered and len(config["datasets"]) != 1:
        raise ValueError("Expected exactly one dataset")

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
