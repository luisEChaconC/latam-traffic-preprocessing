import math
from dataclasses import dataclass
from typing import Literal

SUPPORTED_ARCHITECTURES = frozenset({"yolov8s", "yolo11s", "yolo26s"})


def require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def require_integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def require_probability(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and between zero and one")


def validate_box(box, width, height):
    if len(box) != 4 or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in box
    ):
        raise ValueError("Box must contain four finite coordinates")

    x1, y1, x2, y2 = box

    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Box must have positive area within original image dimensions")


@dataclass(frozen=True)
class GroundTruth:
    box_index: int
    class_id: int
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class ExportImage:
    image_id: str
    dataset_id: str
    source_path: str
    original_split: str | None
    split: Literal["train", "val", "test"]
    image_path: str
    label_path: str
    sha256: str
    width: int
    height: int
    ground_truth: tuple[GroundTruth, ...]


@dataclass(frozen=True)
class Prediction:
    prediction_id: str
    image_id: str
    split: Literal["val", "test"]
    source_class_id: int
    target_class_id: int | None
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    def __post_init__(self):
        require_text(self.prediction_id, "prediction_id")
        require_text(self.image_id, "image_id")
        require_integer(self.source_class_id, "source_class_id")
        if self.target_class_id is not None:
            require_integer(self.target_class_id, "target_class_id")
        if self.split not in ("val", "test"):
            raise ValueError("Predictions must belong to val or test")
        require_probability(self.confidence, "confidence")
        validate_box(self.bbox_xyxy, math.inf, math.inf)


@dataclass(frozen=True)
class BaselineConfig:
    export_dir: str
    checkpoint: str
    checkpoint_sha256: str
    checkpoint_source: str
    checkpoint_version: str
    checkpoint_license: str
    checkpoint_classes: dict[int, str]
    class_mapping: dict[int, int | None]
    imgsz: int
    confidence_floor: float
    nms_iou: float
    max_detections: int
    class_agnostic_nms: bool
    precision: Literal["float32", "float16"]
    seed: int
    preprocessing: str
    architecture: str = "yolov8s"
    schema_version: int = 1

    def __post_init__(self):
        for name in (
            "export_dir",
            "checkpoint",
            "checkpoint_source",
            "checkpoint_version",
            "checkpoint_license",
            "preprocessing",
        ):
            require_text(getattr(self, name), name)
        if (
            not isinstance(self.architecture, str)
            or self.architecture not in SUPPORTED_ARCHITECTURES
            or type(self.schema_version) is not int
        ):
            raise ValueError("Unsupported baseline detection architecture")
        if self.schema_version != 1:
            raise ValueError("Unsupported configuration schema version")
        if (
            not isinstance(self.checkpoint_sha256, str)
            or len(self.checkpoint_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.checkpoint_sha256)
        ):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 digest")
        if not isinstance(self.checkpoint_classes, dict) or not self.checkpoint_classes:
            raise ValueError("checkpoint_classes must be an explicit nonempty mapping")
        for class_id, name in self.checkpoint_classes.items():
            require_integer(class_id, "checkpoint class ID")
            require_text(name, "checkpoint class name")
        if len(set(self.checkpoint_classes.values())) != len(self.checkpoint_classes):
            raise ValueError("Checkpoint class names must be unique")
        if not isinstance(self.class_mapping, dict):
            raise ValueError("class_mapping must be a mapping")
        if self.class_mapping.keys() != self.checkpoint_classes.keys():
            raise ValueError("Map every checkpoint class explicitly, using null for unsupported")
        for source_id, target_id in self.class_mapping.items():
            require_integer(source_id, "mapping source ID")
            if target_id is not None:
                require_integer(target_id, "mapping target ID")
        for name in ("imgsz", "max_detections"):
            require_integer(getattr(self, name), name, 1)
        require_integer(self.seed, "seed")
        require_probability(self.confidence_floor, "confidence_floor")
        require_probability(self.nms_iou, "nms_iou")
        if type(self.class_agnostic_nms) is not bool:
            raise ValueError("class_agnostic_nms must be Boolean")
        if self.precision not in ("float32", "float16"):
            raise ValueError("Unsupported precision")


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    code_ref: str
    export_sha256: str
    checkpoint_sha256: str
    configuration: dict
    environment: dict[str, str]
    status: Literal["prepared", "running", "failed", "completed"] = "prepared"
    provisional: bool = True
    schema_version: int = 1
    started_at_utc: str | None = None
    finished_at_utc: str | None = None

    def __post_init__(self):
        require_text(self.run_id, "run_id")
        require_text(self.code_ref, "code_ref")
        for value in (self.export_sha256, self.checkpoint_sha256):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError("Run artifact references must be SHA-256 digests")
        if self.status not in ("prepared", "running", "failed", "completed"):
            raise ValueError("Unknown run status")
        if self.provisional is not True or type(self.schema_version) is not int:
            raise ValueError("Baseline runs must be provisional and versioned")
        if self.schema_version != 1 or not isinstance(self.configuration, dict):
            raise ValueError("Invalid run schema or configuration")
        configuration = BaselineConfig(**self.configuration)

        if configuration.checkpoint_sha256 != self.checkpoint_sha256:
            raise ValueError("Run checkpoint digest disagrees with configuration")
        if not isinstance(self.environment, dict) or not self.environment:
            raise ValueError("Record explicit environment versions")
        for key, value in self.environment.items():
            require_text(key, "environment key")
            require_text(value, "environment value")
