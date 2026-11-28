import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

from .contracts import Annotation, ImageDecision, ImageRecord, RandomSplitConfig, SplitAssignment
from .mapping import load_taxonomy
from .storage import read_records, write_json
from .utils import source_path
from .validation import valid_box

_GEOMETRY_TOLERANCE_PIXELS = 1e-6
_SELECTION_PRODUCER = "provisional-export-selection-v1"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path):
    def unique_object(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")

            result[key] = value

        return result

    with path.open(encoding="utf-8") as stream:
        return json.load(
            stream,
            object_pairs_hook=unique_object,
            parse_constant=lambda value: _bad_json(value),
        )


def _bad_json(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _verify_ref(reference, base=None):
    if not isinstance(reference, dict) or not {"path", "sha256"} <= reference.keys():
        raise ValueError("Artifact reference must contain path and sha256")

    path = Path(reference["path"])

    if not path.is_absolute() and base is not None:
        path = base / path

    path = path.resolve(strict=True)

    if _digest(path) != reference["sha256"]:
        raise ValueError(f"Artifact digest mismatch: {path}")

    return path


def _write_file(path, content):
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)

    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)

        os.link(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _format_number(value):
    return format(value, ".17g")


def _yolo_line(annotation, class_ids, width, height):
    x1, y1, x2, y2 = annotation.bbox_xyxy
    class_id = class_ids[annotation.target_class]
    center_x = (x1 + x2) / (2 * width)
    center_y = (y1 + y2) / (2 * height)
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    return (
        f"{class_id} {_format_number(center_x)} {_format_number(center_y)} "
        f"{_format_number(box_width)} {_format_number(box_height)}"
    )


def _verify_label_file(path, expected, class_names, width, height):
    lines = path.read_text(encoding="utf-8").splitlines()

    if len(lines) != len(expected):
        raise ValueError(f"Label count mismatch after export: {path}")

    for index, (line, annotation) in enumerate(zip(lines, expected, strict=True)):
        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label row {path}:{index + 1}")

        try:
            class_id = int(parts[0])
            center_x, center_y, box_width, box_height = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO label value {path}:{index + 1}") from exc

        if (
            not 0 <= class_id < len(class_names)
            or class_names[class_id] != annotation.target_class
            or not all(
                math.isfinite(value) for value in (center_x, center_y, box_width, box_height)
            )
            or box_width <= 0
            or box_height <= 0
        ):
            raise ValueError(f"Invalid exported class or geometry: {path}:{index + 1}")

        reconstructed = (
            (center_x - box_width / 2) * width,
            (center_y - box_height / 2) * height,
            (center_x + box_width / 2) * width,
            (center_y + box_height / 2) * height,
        )

        if any(
            abs(actual - original) > _GEOMETRY_TOLERANCE_PIXELS
            for actual, original in zip(reconstructed, annotation.bbox_xyxy, strict=True)
        ):
            raise ValueError(f"Export geometry does not round-trip: {path}:{index + 1}")


def export_yolo(
    root: Path,
    selection: Path,
    assignments: Path,
    split_config: dict,
    split_method: dict,
    output_dir: Path,
    *,
    copy_images: bool = False,
) -> Path:
    # Export a saved positive selection and its explicit saved assignments.
    root = Path(root).resolve(strict=True)
    selection_path = Path(selection).resolve(strict=True)
    assignment_path = Path(assignments).resolve(strict=True)
    output = Path(output_dir).absolute()

    if not root.is_dir() or not output.parent.is_dir():
        raise ValueError("Source root and output parent must exist as directories")
    if os.path.lexists(output):
        raise FileExistsError(f"Destination already exists: {output}")
    if type(copy_images) is not bool:
        raise ValueError("copy_images must be a Boolean")
    if type(split_config) is not dict or type(split_method) is not dict:
        raise ValueError("Split configuration and method must be explicit dictionaries")

    config = RandomSplitConfig(**split_config)

    if any(
        type(split_method.get(key)) is not str or not split_method[key].strip()
        for key in ("algorithm", "version", "ordering", "rounding")
    ):
        raise ValueError("Split method must describe algorithm, version, ordering and rounding")

    selection_meta = _read_json(selection_path)

    if (
        type(selection_meta) is not dict
        or selection_meta.get("schema_version") != 1
        or selection_meta.get("provisional") is not True
        or selection_meta.get("producer") != _SELECTION_PRODUCER
    ):
        raise ValueError("Unsupported selection artifact")

    manifest_path = _verify_ref(selection_meta.get("manifest_ref"))

    if (
        selection_meta["manifest_ref"].get("record_type") != "ImageRecord"
        or selection_meta["manifest_ref"].get("schema_version") != "1"
    ):
        raise ValueError("Selection manifest reference must identify version-1 ImageRecord rows")

    taxonomy_path = _verify_ref(selection_meta.get("taxonomy_ref"))
    effective_ref = selection_meta.get("outputs", {}).get("annotations_effective", {})
    decision_ref = selection_meta.get("outputs", {}).get("image_decisions", {})
    effective_path = _verify_ref(
        {"path": effective_ref.get("path"), "sha256": effective_ref.get("sha256")},
        selection_path.parent,
    )
    decision_path = _verify_ref(
        {"path": decision_ref.get("path"), "sha256": decision_ref.get("sha256")},
        selection_path.parent,
    )
    input_paths = (
        selection_path,
        assignment_path,
        manifest_path,
        effective_path,
        decision_path,
        taxonomy_path,
    )
    initial_digests = {path: _digest(path) for path in input_paths}

    if (
        effective_ref.get("record_type") != "Annotation"
        or decision_ref.get("record_type") != "ImageDecision"
        or effective_ref.get("schema_version") != "1"
        or decision_ref.get("schema_version") != "1"
    ):
        raise ValueError("Selection output descriptors are incomplete or inconsistent")

    images = list(read_records(manifest_path, ImageRecord))
    decisions = list(read_records(decision_path, ImageDecision))
    annotations = list(read_records(effective_path, Annotation))
    split_rows = list(read_records(assignment_path, SplitAssignment))
    taxonomy = load_taxonomy(taxonomy_path)
    class_ids = {name: class_id for class_id, name in taxonomy.items()}
    class_names = [taxonomy[index] for index in range(len(taxonomy))]
    image_by_id = {image.image_id: image for image in images}
    decision_by_id = {decision.image_id: decision for decision in decisions}
    assignment_by_id = {row.image_id: row.split for row in split_rows}

    if (
        len(image_by_id) != len(images)
        or len(decision_by_id) != len(decisions)
        or (
            "record_count" in selection_meta["manifest_ref"]
            and (
                type(selection_meta["manifest_ref"]["record_count"]) is not int
                or selection_meta["manifest_ref"]["record_count"] != len(images)
            )
        )
        or effective_ref.get("record_count") != len(annotations)
        or decision_ref.get("record_count") != len(decisions)
        or selection_meta.get("counts")
        != {
            action: sum(row.action == action for row in decisions)
            for action in ("retain", "hold", "exclude")
        }
    ):
        raise ValueError("Manifest and selection decisions must have unique image IDs")
    if image_by_id.keys() != decision_by_id.keys():
        raise ValueError("Selection decisions must cover the complete manifest")

    retained = {image_id for image_id, row in decision_by_id.items() if row.action == "retain"}

    if any(row.action not in ("retain", "exclude", "hold") for row in decisions):
        raise ValueError("Unknown image decision action")
    if len(assignment_by_id) != len(split_rows) or assignment_by_id.keys() != retained:
        raise ValueError("Split assignments must cover retained images exactly once")

    annotations_by_image = {}
    annotation_ids = set()

    for annotation in annotations:
        if annotation.image_id not in retained:
            raise ValueError(
                f"Effective annotation belongs to a non-retained image: {annotation.image_id}"
            )
        if annotation.mapping_action.value != "map" or annotation.target_class not in class_ids:
            raise ValueError(
                f"Effective annotation has an invalid target: {annotation.annotation_id}"
            )
        if annotation.annotation_id in annotation_ids:
            raise ValueError(f"Duplicate annotation ID: {annotation.annotation_id}")
        annotation_ids.add(annotation.annotation_id)
        annotations_by_image.setdefault(annotation.image_id, {})
        annotations_by_image[annotation.image_id][annotation.annotation_id] = annotation

    if any(not annotations_by_image.get(image_id) for image_id in retained):
        raise ValueError(
            "Every retained image must have at least one effective positive annotation"
        )

    source_images = {}
    image_names = {}
    registered_image_names = set()
    protected = {
        root,
        selection_path.parent.resolve(),
        assignment_path.parent.resolve(),
        taxonomy_path.parent.resolve(),
    }
    protected.add(manifest_path.parent.resolve())

    for image_id in sorted(retained):
        image = image_by_id[image_id]

        if (
            image.decode_state != "readable"
            or not image.image_hash
            or not re.fullmatch(r"[a-fA-F0-9]{64}", image.image_hash)
        ):
            raise ValueError(f"Retained image lacks readable hash evidence: {image_id}")
        if (
            not image_id
            or image_id in (".", "..")
            or "/" in image_id
            or "\\" in image_id
            or "\x00" in image_id
        ):
            raise ValueError(f"Image ID cannot be used as a safe export basename: {image_id!r}")
        if image.width is None or image.height is None or image.width <= 0 or image.height <= 0:
            raise ValueError(f"Retained image lacks original dimensions: {image_id}")

        source = source_path(root, image.image_path)

        if not source.is_file() or _digest(source) != image.image_hash.lower():
            raise ValueError(f"Source image is missing or changed: {image.image_path}")

        with Image.open(source) as opened:
            actual_size = opened.size

            if opened.format == "TIFF":
                tags = opened.getexif()
                actual_size = (tags.get(256), tags.get(257))

            if actual_size != (image.width, image.height):
                raise ValueError(f"Source image dimensions changed: {image.image_path}")

        suffix = source.suffix.lower()

        if not suffix or any(char in suffix for char in "/\\"):
            raise ValueError(f"Source image has no safe extension: {image.image_path}")

        name = f"{image_id}{suffix}"

        if name in registered_image_names:
            raise ValueError(f"Image ID filename collision: {name}")

        image_names[image_id] = name
        registered_image_names.add(name)
        source_images[image_id] = source

        for annotation in annotations_by_image[image_id].values():
            if not valid_box(annotation.bbox_xyxy, image.width, image.height):
                raise ValueError(f"Invalid original box: {annotation.annotation_id}")

    output_resolved = output.resolve()

    if any(
        output_resolved.is_relative_to(path) or path.is_relative_to(output_resolved)
        for path in protected
    ):
        raise ValueError("Output must be outside the source and input-artifact directories")

    if any(_digest(path) != digest for path, digest in initial_digests.items()):
        raise ValueError("An input artifact changed while export inputs were being read")
    config_value = {
        "seed": config.seed,
        "train_fraction": config.train_fraction,
        "val_fraction": config.val_fraction,
        "test_fraction": config.test_fraction,
    }
    split_lists = {name: [] for name in ("train", "val", "test")}
    output.mkdir()
    (output / "images").mkdir()
    (output / "labels").mkdir()
    reverse_map = []
    counts = Counter()

    for image_id in sorted(retained):
        image = image_by_id[image_id]
        split = assignment_by_id[image_id]
        name = image_names[image_id]
        source = source_images[image_id]
        image_output = output / "images" / name

        if copy_images:
            _write_file(image_output, source.read_bytes())
        else:
            image_output.symlink_to(os.path.relpath(source, image_output.parent))

        labels = sorted(annotations_by_image[image_id].values(), key=lambda row: row.annotation_id)
        label_content = "".join(
            _yolo_line(annotation, class_ids, image.width, image.height) + "\n"
            for annotation in labels
        )
        label_output = output / "labels" / f"{image_id}.txt"
        _write_file(label_output, label_content.encode("utf-8"))
        split_lists[split].append(f"./images/{name}")
        counts[split] += 1
        reverse_map.append(
            {
                "image_id": image_id,
                "dataset_id": image.dataset_id,
                "source_path": image.image_path,
                "original_split": image.original_split,
                "export_image": f"images/{name}",
                "export_label": f"labels/{image_id}.txt",
                "split": split,
                "sha256": image.image_hash.lower(),
            }
        )

    for name, paths in split_lists.items():
        _write_file(output / f"{name}.txt", ("\n".join(paths) + ("\n" if paths else "")).encode())

    data_yaml = {
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "nc": len(class_names),
        "names": class_names,
    }
    _write_file(
        output / "data.yaml",
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True).encode(),
    )

    if _read_json(selection_path) != selection_meta:
        raise ValueError("Selection artifact changed during export")
    for path, digest in initial_digests.items():
        if _digest(path) != digest:
            raise ValueError(f"An input artifact changed during export: {path}")

    yaml_value = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))

    if yaml_value != data_yaml:
        raise ValueError("data.yaml failed readback verification")

    written_images = set()
    written_labels = set()
    exported_annotations = 0

    for image_id in sorted(retained):
        image = image_by_id[image_id]
        name = image_names[image_id]
        image_output = output / "images" / name
        label_output = output / "labels" / f"{image_id}.txt"

        if not image_output.is_file() or not label_output.is_file():
            raise ValueError(f"Missing exported image/label pair for {image_id}")
        if _digest(image_output) != image.image_hash.lower():
            raise ValueError(f"Exported image bytes differ from source: {image_id}")
        if not copy_images and image_output.resolve(strict=True) != source_images[image_id]:
            raise ValueError(f"Export image link points elsewhere: {image_id}")

        labels = sorted(annotations_by_image[image_id].values(), key=lambda row: row.annotation_id)
        _verify_label_file(label_output, labels, class_names, image.width, image.height)
        exported_annotations += len(labels)
        written_images.add(image_id)
        written_labels.add(image_id)

    listed_images = []
    expected_paths = {f"./images/{image_names[image_id]}" for image_id in retained}

    for name in split_lists:
        list_path = output / f"{name}.txt"
        rows = list_path.read_text(encoding="utf-8").splitlines()

        if len(rows) != len(set(rows)) or any(
            not row.startswith("./")
            or Path(row).is_absolute()
            or ".." in Path(row).parts
            or not (list_path.parent / row).is_file()
            for row in rows
        ):
            raise ValueError(f"Invalid or duplicate entries in {name}.txt")
        listed_images.extend(rows)

    if (
        len(listed_images) != len(set(listed_images))
        or written_images != retained
        or written_labels != retained
    ):
        raise ValueError("Export split lists, image pairs and retained selection do not match")

    if set(listed_images) != expected_paths:
        raise ValueError("Export split lists do not cover the retained images exactly")

    if sum(counts.values()) != len(retained) or exported_annotations != len(annotations):
        raise ValueError("Exported image or annotation counts do not match inputs")

    for image_id, source in source_images.items():
        if _digest(source) != image_by_id[image_id].image_hash.lower():
            raise ValueError(
                f"Source image changed during export: {image_by_id[image_id].image_path}"
            )

    write_json(output / "image_map.json", reverse_map)
    if _read_json(output / "image_map.json") != reverse_map:
        raise ValueError("Image identity map failed readback verification")

    report = {
        "schema_version": 1,
        "provisional": True,
        "producer": "yolo-export-v1",
        "manifest_ref": selection_meta["manifest_ref"],
        "selection_ref": {"path": str(selection_path), "sha256": initial_digests[selection_path]},
        "annotations_ref": {
            "path": str(effective_path),
            "sha256": initial_digests[effective_path],
        },
        "taxonomy_ref": {"path": str(taxonomy_path), "sha256": initial_digests[taxonomy_path]},
        "assignments_ref": {
            "path": str(assignment_path),
            "sha256": initial_digests[assignment_path],
        },
        "split_config": config_value,
        "split_method": split_method,
        "deferred_stages": ["scene_grouping", "negative_identification", "motorcycle_correction"],
        "copy_images": copy_images,
        "path_resolution": {
            "dataset_root": "directory containing data.yaml",
            "image_list_entries": "relative to their train/val/test text file",
        },
        "geometry_tolerance_pixels": _GEOMETRY_TOLERANCE_PIXELS,
        "image_count": len(retained),
        "annotation_count": exported_annotations,
        "classes": {str(class_id): taxonomy[class_id] for class_id in range(len(taxonomy))},
        "split_counts": {
            name: sum(assignment_by_id[key] == name for key in retained) for name in split_lists
        },
        "outputs": {},
        "limitations": [
            "Positive-only provisional export; empty annotations are not certified negatives",
            "Scene independence and final-test readiness are not established",
            "Motorcycle-plus-rider compliance remains unverified",
        ],
    }

    for name in ("data.yaml", "train.txt", "val.txt", "test.txt", "image_map.json"):
        path = output / name
        report["outputs"][name] = {"sha256": _digest(path), "size_bytes": path.stat().st_size}

    for name, directory in (("images", "images"), ("labels", "labels")):
        paths = sorted((output / directory).iterdir())
        report["outputs"][name] = {
            "file_count": len(paths),
            "sha256": hashlib.sha256(
                "\n".join(f"{path.name}:{_digest(path)}" for path in paths).encode()
            ).hexdigest(),
        }

    write_json(output / "export.json", report)

    return output / "export.json"
