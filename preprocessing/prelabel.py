import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .contracts import (
    ClassRule,
    DatasetSpec,
    GeneratedAnnotation,
    ImageRecord,
    Issue,
    MappingAction,
    issue,
)
from .utils import source_path, stable_id
from .validation import valid_box, valid_dimensions


@dataclass(frozen=True)
class PrelabelInferenceSettings:
    imgsz: int = 1280
    confidence: float = 0.50
    nms_iou: float = 0.50
    batch_size: int = 16

    def __post_init__(self) -> None:
        if type(self.imgsz) is not int or self.imgsz < 1:
            raise ValueError("imgsz must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        for name in ("confidence", "nms_iou"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be finite and between zero and one")


@dataclass(frozen=True)
class DatasetPrelabelPlan:
    dataset_id: str
    missing_classes: tuple[str, ...]
    model_names: tuple[tuple[int, str], ...]
    model_class_targets: tuple[tuple[int, str], ...]
    images: tuple[ImageRecord, ...]

    @property
    def model_class_ids(self) -> tuple[int, ...]:
        return tuple(class_id for class_id, _ in self.model_class_targets)


@dataclass(frozen=True)
class ImagePredictionResult:
    image_id: str
    annotations: tuple[GeneratedAnnotation, ...]
    issues: tuple[Issue, ...]


def _model_names(names: Mapping[int, str]) -> tuple[tuple[int, str], ...]:
    if not isinstance(names, Mapping) or not names:
        raise ValueError("Checkpoint must expose a nonempty class-ID/name mapping")

    normalized = []

    for class_id, name in names.items():
        if type(class_id) is not int or class_id < 0:
            raise ValueError(f"Invalid checkpoint class ID: {class_id!r}")
        if type(name) is not str or not name.strip():
            raise ValueError(f"Invalid checkpoint class name for ID {class_id!r}")
        normalized.append((class_id, name))

    if len({name for _, name in normalized}) != len(normalized):
        raise ValueError("Checkpoint class names must be unique")

    return tuple(sorted(normalized))


def _mapped_dataset_classes(
    spec: DatasetSpec,
    rules: Sequence[ClassRule],
    taxonomy_names: set[str],
) -> set[str]:
    if not spec.classes:
        raise ValueError(f"Dataset {spec.dataset_id!r} has no declared source classes")

    rules_by_key = {}

    for rule in rules:
        if type(rule) is not ClassRule:
            raise ValueError("Expected ClassRule records")
        if rule.dataset_id != spec.dataset_id:
            continue
        if rule.raw_class_key not in spec.classes:
            raise ValueError(
                f"Mapping references undeclared source class {rule.raw_class_key!r} "
                f"in dataset {spec.dataset_id!r}"
            )
        if rule.raw_class_key in rules_by_key:
            raise ValueError(
                f"Duplicate mapping for source class {rule.raw_class_key!r} "
                f"in dataset {spec.dataset_id!r}"
            )
        rules_by_key[rule.raw_class_key] = rule

    missing_rules = set(spec.classes) - set(rules_by_key)
    if missing_rules:
        raise ValueError(
            f"Dataset {spec.dataset_id!r} has source classes without mappings: "
            f"{sorted(missing_rules)}"
        )

    mapped_targets = set()

    for rule in rules_by_key.values():
        if rule.action == MappingAction.MAP:
            if rule.target_class not in taxonomy_names:
                raise ValueError(
                    f"Mapping for {spec.dataset_id!r}/{rule.raw_class_key!r} "
                    f"targets an unknown class: {rule.target_class!r}"
                )
            mapped_targets.add(rule.target_class)
        elif rule.target_class is not None:
            raise ValueError(
                f"Non-map rule for {spec.dataset_id!r}/{rule.raw_class_key!r} "
                "must not define a target class"
            )

    return mapped_targets


def plan_dataset_prelabel(
    spec: DatasetSpec,
    images: Sequence[ImageRecord],
    source_rules: Sequence[ClassRule],
    taxonomy: Mapping[int, str],
    model_names: Mapping[int, str],
    model_class_mapping: Mapping[int, str | None],
    *,
    joint_box_targets: frozenset[str] = frozenset(),
) -> DatasetPrelabelPlan | None:
    if not isinstance(taxonomy, Mapping) or not taxonomy:
        raise ValueError("Taxonomy must be a nonempty ID/name mapping")

    taxonomy_names = tuple(taxonomy.values())
    if any(type(name) is not str or not name.strip() for name in taxonomy_names):
        raise ValueError("Taxonomy class names must be nonempty strings")
    if len(set(taxonomy_names)) != len(taxonomy_names):
        raise ValueError("Taxonomy class names must be unique")

    mapped_classes = _mapped_dataset_classes(spec, source_rules, set(taxonomy_names))
    missing_classes = tuple(
        class_name for class_name in taxonomy_names if class_name not in mapped_classes
    )

    dataset_images = []
    image_ids = set()

    for image in images:
        if type(image) is not ImageRecord:
            raise ValueError("Expected ImageRecord rows")
        if image.image_id in image_ids:
            raise ValueError(f"Duplicate image ID in prelabel input: {image.image_id!r}")
        image_ids.add(image.image_id)
        if image.dataset_id == spec.dataset_id:
            dataset_images.append(image)

    if not missing_classes:
        return None

    names = _model_names(model_names)

    if not isinstance(model_class_mapping, Mapping):
        raise ValueError("An explicit checkpoint class mapping is required")
    if any(type(class_id) is not int for class_id in model_class_mapping):
        raise ValueError("Checkpoint mapping keys must be integer class IDs")
    if set(model_class_mapping) != {class_id for class_id, _ in names}:
        raise ValueError("Explicitly map every checkpoint class ID, using None if unsupported")

    for class_id, target_class in model_class_mapping.items():
        if target_class is not None and (
            type(target_class) is not str or target_class not in taxonomy_names
        ):
            raise ValueError(
                f"Checkpoint class {class_id} maps to an unknown target: {target_class!r}"
            )

    if not isinstance(joint_box_targets, (set, frozenset)) or any(
        type(name) is not str or name not in taxonomy_names for name in joint_box_targets
    ):
        raise ValueError("joint_box_targets must contain only approved taxonomy names")

    if "bicycle" in missing_classes and "bicycle" not in joint_box_targets:
        raise ValueError(
            "Dataset requires bicycle labels, but joint bicycle-and-cyclist "
            "box compatibility was not explicitly approved"
        )

    selected_class_targets = tuple(
        sorted(
            (
                class_id,
                target_class,
            )
            for class_id, target_class in model_class_mapping.items()
            if target_class in missing_classes
        )
    )
    available_targets = {target for _, target in selected_class_targets}
    unavailable = set(missing_classes) - available_targets

    if unavailable:
        raise ValueError(
            f"Checkpoint has no explicitly mapped output for required classes: "
            f"{sorted(unavailable)}"
        )

    return DatasetPrelabelPlan(
        dataset_id=spec.dataset_id,
        missing_classes=missing_classes,
        model_names=names,
        model_class_targets=selected_class_targets,
        images=tuple(sorted(dataset_images, key=lambda row: row.image_id)),
    )


def admit_prediction(
    image: ImageRecord,
    *,
    annotation_id: str,
    target_class: str,
    bbox_xyxy: tuple[float, float, float, float],
    confidence: float,
    run_id: str,
) -> tuple[GeneratedAnnotation | None, Issue | None]:
    structurally_valid = (
        type(bbox_xyxy) is tuple
        and len(bbox_xyxy) == 4
        and all(
            type(value) in (int, float) and math.isfinite(value)
            for value in bbox_xyxy
        )
    )

    if not structurally_valid or not valid_box(bbox_xyxy, image.width, image.height):
        finding = issue(
            stage="prelabel",
            code="invalid_generated_geometry",
            source_ref=image.image_path,
            message="Generated box is invalid for the original image and was not accepted.",
            image_id=image.image_id,
            annotation_id=annotation_id,
            source_text=repr(bbox_xyxy),
        )
        return None, finding

    accepted_box = (
        float(bbox_xyxy[0]),
        float(bbox_xyxy[1]),
        float(bbox_xyxy[2]),
        float(bbox_xyxy[3]),
    )
    annotation = GeneratedAnnotation(
        annotation_id=annotation_id,
        image_id=image.image_id,
        dataset_id=image.dataset_id,
        target_class=target_class,
        bbox_xyxy=accepted_box,
        confidence=float(confidence),
        run_id=run_id,
    )
    return annotation, None


def load_yolo26s(checkpoint: Path):
    checkpoint = Path(checkpoint).resolve(strict=True)
    if not checkpoint.is_file() or checkpoint.suffix.casefold() != ".pt":
        raise ValueError("YOLO26s checkpoint must be an existing local .pt file")

    try:
        import ultralytics
    except ImportError as exc:
        raise ImportError(
            "Prelabel inference requires Ultralytics; install the existing "
            "optional dependency with pip install .[experiments]"
        ) from exc

    if ultralytics.__version__ != "8.4.220":
        raise ValueError("Prelabel inference requires Ultralytics 8.4.220")

    model = ultralytics.YOLO(str(checkpoint))

    if getattr(model, "task", None) != "detect":
        raise ValueError("Expected an Ultralytics detection checkpoint")

    model_yaml = getattr(getattr(model, "model", None), "yaml", None)
    if not isinstance(model_yaml, dict):
        raise ValueError("Checkpoint does not expose a detection architecture")

    yaml_file = Path(str(model_yaml.get("yaml_file", ""))).name
    scale = model_yaml.get("scale")
    scale_file_matches = yaml_file == "yolo26s.yaml" and scale in (None, "s")
    family_file_matches = yaml_file == "yolo26.yaml" and scale == "s"

    if not (scale_file_matches or family_file_matches):
        raise ValueError("Checkpoint architecture does not match YOLO26s")

    _model_names(getattr(model, "names", None))
    return model


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def predict_batch(
    model,
    root: Path,
    plan: DatasetPrelabelPlan,
    images: Sequence[ImageRecord],
    *,
    run_id: str,
    settings: PrelabelInferenceSettings | None = None,
    device: str | int = "cpu",
) -> tuple[ImagePredictionResult, ...]:
    if settings is None:
        settings = PrelabelInferenceSettings()
    
    if not images:
        return ()
    if len(images) > settings.batch_size:
        raise ValueError("Image batch exceeds configured batch_size")
    if not run_id.strip():
        raise ValueError("run_id must be nonempty")

    planned_images = {image.image_id: image for image in plan.images}
    if len(planned_images) != len(plan.images):
        raise ValueError("Prelabel plan contains duplicate image IDs")

    image_paths = []
    for image in images:
        if planned_images.get(image.image_id) != image:
            raise ValueError(f"Image is not part of this dataset plan: {image.image_id}")
        if image.decode_state != "readable" or not valid_dimensions(image.width, image.height):
            raise ValueError(f"Image is not readable with valid dimensions: {image.image_id}")
        if (
            not isinstance(image.image_hash, str)
            or len(image.image_hash) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in image.image_hash)
        ):
            raise ValueError(f"Image has no valid frozen SHA-256: {image.image_id}")

        path = source_path(root, image.image_path)
        if _digest(path) != image.image_hash.lower():
            raise ValueError(f"Image changed after source discovery: {image.image_id}")
        image_paths.append(str(path))

    if _model_names(getattr(model, "names", None)) != plan.model_names:
        raise ValueError("Loaded checkpoint classes differ from the planned class mapping")

    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise ValueError("Loaded detection model does not provide predict()")

    raw_results = predict(
        source=image_paths,
        device=device,
        imgsz=settings.imgsz,
        conf=settings.confidence,
        iou=settings.nms_iou,
        batch=settings.batch_size,
        classes=list(plan.model_class_ids),
        save=False,
        stream=False,
        verbose=False,
    )
    results = list(raw_results)

    if len(results) != len(images):
        raise ValueError("Model result count does not match input batch")

    class_targets = dict(plan.model_class_targets)
    output = []

    for image, result in zip(images, results, strict=True):
        if tuple(getattr(result, "orig_shape", ())) != (image.height, image.width):
            raise ValueError(f"Model result is not in the original image frame: {image.image_id}")

        boxes = getattr(result, "boxes", None)
        raw_rows = [] if boxes is None else boxes.data.cpu().tolist()
        detections = []

        for row in raw_rows:
            if (
                not isinstance(row, (list, tuple))
                or len(row) != 6
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in row)
            ):
                raise ValueError(f"Malformed model box output for image {image.image_id}")

            source_class_value = float(row[5])
            if not source_class_value.is_integer():
                raise ValueError(f"Non-integer model class ID for image {image.image_id}")

            source_class_id = int(source_class_value)
            target_class = class_targets.get(source_class_id)
            if target_class is None or target_class not in plan.missing_classes:
                raise ValueError(
                    f"Model returned an unselected or unsupported class "
                    f"{source_class_id} for image {image.image_id}"
                )

            confidence = float(row[4])
            if confidence < settings.confidence:
                raise ValueError(
                    f"Model returned confidence below the configured threshold "
                    f"for image {image.image_id}"
                )

            box = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            detections.append((confidence, source_class_id, target_class, box))

        detections.sort(key=lambda row: (-row[0], row[1], *row[3]))
        annotations = []
        findings = []

        for index, (confidence, source_class_id, target_class, box) in enumerate(detections):
            annotation_id = stable_id(
                "prelabel-annotation-v1",
                run_id,
                image.image_id,
                source_class_id,
                index,
            )
            annotation, finding = admit_prediction(
                image,
                annotation_id=annotation_id,
                target_class=target_class,
                bbox_xyxy=box,
                confidence=confidence,
                run_id=run_id,
            )
            if annotation is not None:
                annotations.append(annotation)
            if finding is not None:
                findings.append(finding)

        output.append(
            ImagePredictionResult(
                image_id=image.image_id,
                annotations=tuple(annotations),
                issues=tuple(findings),
            )
        )

    return tuple(output)
