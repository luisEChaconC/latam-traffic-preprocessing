import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol

from .contracts import require_integer, require_text, validate_box
from .evaluation import read_capture, verify_run
from .inputs import load_config, read_export, read_json

CASE_KINDS = ("tp", "fp", "fn")
MAX_EXPLANATION_CASES = 50


@dataclass(frozen=True)
class ExplanationCase:
    case_id: str
    image_id: str
    image_sha256: str
    image_width: int
    image_height: int
    split: Literal["val"]
    kind: Literal["tp", "fp", "fn"]
    prediction_id: str | None
    box_index: int | None
    source_class_id: int | None
    source_class_candidates: tuple[int, ...]
    target_class_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float | None

    def __post_init__(self):
        for name in ("case_id", "image_id"):
            require_text(getattr(self, name), name)
        if (
            not isinstance(self.image_sha256, str)
            or len(self.image_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.image_sha256)
        ):
            raise ValueError("image_sha256 must be a lowercase SHA-256 digest")
        require_integer(self.image_width, "image_width", 1)
        require_integer(self.image_height, "image_height", 1)
        require_integer(self.target_class_id, "target_class_id")
        if self.source_class_id is not None:
            require_integer(self.source_class_id, "source_class_id")
        if not isinstance(self.source_class_candidates, tuple) or any(
            type(class_id) is not int or class_id < 0 for class_id in self.source_class_candidates
        ):
            raise ValueError("source_class_candidates must be nonnegative class IDs")
        if tuple(sorted(set(self.source_class_candidates))) != self.source_class_candidates:
            raise ValueError("source_class_candidates must be unique and sorted")
        if (
            self.source_class_id is not None
            and self.source_class_id not in self.source_class_candidates
        ):
            raise ValueError("source_class_id must be an eligible target candidate")
        if self.split != "val" or self.kind not in CASE_KINDS:
            raise ValueError("Explanation cases must be supported validation matches")
        validate_box(self.bbox_xyxy, self.image_width, self.image_height)

        if self.kind in ("tp", "fp"):
            require_text(self.prediction_id, "prediction_id")
            require_integer(self.source_class_id, "source_class_id")
            if self.source_class_candidates != (self.source_class_id,):
                raise ValueError("Detection cases require their single source class candidate")
            if type(self.confidence) not in (int, float) or not math.isfinite(self.confidence):
                raise ValueError("Detection cases require a finite prediction confidence")
            if not 0 <= self.confidence <= 1:
                raise ValueError("Prediction confidence must be between zero and one")
        elif self.prediction_id is not None or self.confidence is not None:
            raise ValueError("False-negative cases identify a ground-truth box only")

        if self.kind in ("tp", "fn"):
            require_integer(self.box_index, "box_index")
        elif self.box_index is not None:
            raise ValueError("False-positive cases cannot identify a matched ground-truth box")


@dataclass(frozen=True)
class ExplanationTarget:
    score_rule: Literal[
        "raw_class_probability",
        "same_class_detection_confidence",
        "ground_truth_conditioned_class_probability",
    ]
    association_rule: Literal[
        "unique_post_nms_raw_candidate",
        "same_class_max_iou_to_original_box",
        "ground_truth_conditioned_candidate",
    ]
    association_iou: float | None
    source_class_id: int | None

    def __post_init__(self):
        if self.source_class_id is not None:
            require_integer(self.source_class_id, "target source_class_id")
        if self.score_rule not in (
            "raw_class_probability",
            "same_class_detection_confidence",
            "ground_truth_conditioned_class_probability",
        ) or self.association_rule not in (
            "unique_post_nms_raw_candidate",
            "same_class_max_iou_to_original_box",
            "ground_truth_conditioned_candidate",
        ):
            raise ValueError("Unsupported explanation target rule")
        if self.association_rule == "same_class_max_iou_to_original_box":
            if (
                type(self.association_iou) not in (int, float)
                or not math.isfinite(self.association_iou)
                or not 0 <= self.association_iou <= 1
                or self.score_rule != "same_class_detection_confidence"
            ):
                raise ValueError(
                    "LIME IoU association requires an explicit threshold and detection score"
                )
        elif self.association_rule == "ground_truth_conditioned_candidate":
            if self.score_rule != "ground_truth_conditioned_class_probability":
                raise ValueError(
                    "Ground-truth association requires a ground-truth-conditioned score"
                )
            if self.association_iou is not None and (
                type(self.association_iou) not in (int, float)
                or not math.isfinite(self.association_iou)
                or not 0 <= self.association_iou <= 1
            ):
                raise ValueError("Ground-truth association IoU must be between zero and one")
        elif self.association_iou is not None:
            raise ValueError("association_iou requires an IoU-based association rule")


@dataclass(frozen=True)
class ExplanationRequest:
    schema_version: int
    case: ExplanationCase
    method: Literal["gradcam", "lime"]
    target: ExplanationTarget
    parameters: dict
    seed: int

    def __post_init__(self):
        if self.schema_version != 1 or self.method not in ("gradcam", "lime"):
            raise ValueError("Unsupported explanation request")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Explanation seed must be a nonnegative integer")
        if not isinstance(self.target, ExplanationTarget):
            raise ValueError("Explanation request requires an explicit target definition")
        if self.method == "gradcam":
            expected = (
                ("ground_truth_conditioned_class_probability", "ground_truth_conditioned_candidate")
                if self.case.kind == "fn"
                else ("raw_class_probability", "unique_post_nms_raw_candidate")
            )
            if (
                self.target.score_rule,
                self.target.association_rule,
            ) != expected or self.target.source_class_id != self.case.source_class_id:
                raise ValueError("Grad-CAM target rules do not match the selected case")
        if self.method == "lime":
            expected = (
                "ground_truth_conditioned_candidate"
                if self.case.kind == "fn"
                else "same_class_max_iou_to_original_box"
            )
            if self.target.association_rule != expected:
                raise ValueError("LIME requires an association rule appropriate to its case")
            if self.target.source_class_id is None:
                raise ValueError("LIME requires an explicit detector source class")
            if self.target.source_class_id not in self.case.source_class_candidates:
                raise ValueError("LIME source class is not mapped to the selected target class")
            if (
                self.case.source_class_id is not None
                and self.target.source_class_id != self.case.source_class_id
            ):
                raise ValueError("LIME source class disagrees with the selected case")
            if self.case.kind == "fn" and self.target.association_iou is None:
                raise ValueError(
                    "LIME false-negative association requires an explicit IoU threshold"
                )
        if not isinstance(self.parameters, dict):
            raise ValueError("Explanation parameters must be an object")
        json.dumps(self.parameters, allow_nan=False, sort_keys=True)


@dataclass(frozen=True)
class ExplanationRecord:
    schema_version: int
    case: ExplanationCase
    method: str
    status: Literal["completed", "unsupported"]
    target: dict
    parameters: dict
    output: str | None
    output_sha256: str | None
    reason: str | None


class ExplanationStrategy(Protocol):
    method: str

    def explain(self, request: ExplanationRequest, context) -> ExplanationRecord: ...


def _case_from_match(match, images, predictions, config):
    prediction_id = match["prediction_id"]
    box_index = match["box_index"]
    kind = (
        "tp"
        if prediction_id is not None and box_index is not None
        else ("fp" if prediction_id is not None else "fn")
    )
    image = images[match["image_id"]]
    prediction = predictions.get(prediction_id)

    if prediction_id is not None and prediction is None:
        raise ValueError(f"Match refers to an unknown prediction: {prediction_id}")

    if box_index is not None:
        truth = next((row for row in image.ground_truth if row.box_index == box_index), None)
        if truth is None:
            raise ValueError(f"Match refers to an unknown ground-truth box: {box_index}")

    if prediction is None:
        target_id = match["class_id"]
        sources = [source for source, target in config.class_mapping.items() if target == target_id]
        source_id = sources[0] if len(sources) == 1 else None
        source_candidates = tuple(sorted(sources))
        bbox = truth.bbox_xyxy
        confidence = None
    else:
        target_id = prediction.target_class_id
        source_id = prediction.source_class_id
        source_candidates = (source_id,)
        bbox = prediction.bbox_xyxy
        confidence = prediction.confidence

    if target_id is None:
        raise ValueError("Unsupported-class predictions are not explainable cases")

    identity = prediction_id if prediction_id is not None else f"box:{box_index}"
    return ExplanationCase(
        f"val/{image.image_id}/{identity}",
        image.image_id,
        image.sha256,
        image.width,
        image.height,
        "val",
        kind,
        prediction_id,
        box_index,
        source_id,
        source_candidates,
        target_id,
        tuple(bbox),
        confidence,
    )


def select_cases(run_directory, *, kind=None, limit=None, case_ids=()):
    root = Path(run_directory)
    verification = verify_run(root)
    config = load_config(root / "configuration.json")
    export = read_export(config.export_dir)
    capture, _ = read_capture(root / "val/predictions.json", export, config, "val")
    device = capture["inference"]["device_requested"]
    baseline_environment = capture["environment"]
    predictions = {
        row["prediction_id"]: row for image in capture["images"] for row in image["predictions"]
    }
    from .contracts import Prediction

    predictions = {key: Prediction(**value) for key, value in predictions.items()}
    images = {image.image_id: image for image in export.images if image.split == "val"}
    matches = read_json(root / "val/matches.json")
    cases = [_case_from_match(row, images, predictions, config) for row in matches]
    cases.sort(key=lambda case: case.case_id)

    if not case_ids and (kind not in CASE_KINDS or type(limit) is not int or limit < 1):
        raise ValueError("Select cases by explicit IDs or by kind with a positive limit")
    if limit is not None and limit > MAX_EXPLANATION_CASES or len(case_ids) > MAX_EXPLANATION_CASES:
        raise ValueError(f"At most {MAX_EXPLANATION_CASES} explanation cases may be selected")
    if case_ids and (kind is not None or limit is not None):
        raise ValueError("Explicit case IDs cannot be combined with kind/limit selection")

    by_id = {case.case_id: case for case in cases}
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Duplicate explanation case ID")
    if case_ids:
        missing = sorted(set(case_ids) - by_id.keys())
        if missing:
            raise ValueError(f"Unknown validation case IDs: {', '.join(missing)}")
        selected = [by_id[case_id] for case_id in case_ids]
    else:
        selected = [case for case in cases if case.kind == kind][:limit]

    return verification, config, export, tuple(selected), device, baseline_environment


def _explanation_runtime(device):
    import cv2
    import numpy
    import torch
    import torchvision
    import ultralytics
    from PIL import __version__ as pillow_version

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "pillow": pillow_version,
        "cuda_runtime": torch.version.cuda or "none",
        "cuda_available": torch.cuda.is_available(),
        "requested_device": device,
    }


def _explanation_code_sha256():
    root = Path(__file__).resolve().parent
    project_root = root.parent
    files = [*root.glob("*.py"), project_root / "pyproject.toml"]
    return {
        path.relative_to(project_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }


def explain_cases(
    run_directory, *, kind=None, limit=None, case_ids=(), method, seed=0, parameters=None
):
    if method not in ("gradcam", "lime"):
        raise ValueError("Unsupported explanation method")
    verification, config, export, cases, device, baseline_environment = select_cases(
        run_directory, kind=kind, limit=limit, case_ids=case_ids
    )
    if not cases:
        raise ValueError("Case selection returned no cases")
    if method == "gradcam":
        from .gradcam import GradCAMStrategy

        strategy = GradCAMStrategy()
        explanation_parameters = {}
    else:
        from .lime import LimeStrategy, validate_lime_parameters

        strategy = LimeStrategy()
        explanation_parameters = validate_lime_parameters(parameters or {})

    root = Path(run_directory)
    output_root = root / "explanations"
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(output_root)
    records = []
    images = {image.image_id: image for image in export.images}

    with TemporaryDirectory(prefix=".explanations-", dir=root) as temporary:
        staging = Path(temporary)

        for case in cases:
            path = staging / f"{hashlib.sha256(case.case_id.encode()).hexdigest()}.png"
            if method == "lime" and case.kind == "fn" and case.source_class_id is None:
                record = ExplanationRecord(
                    1,
                    case,
                    method,
                    "unsupported",
                    {
                        "score_rule": "ground_truth_conditioned_class_probability",
                        "association_rule": "ground_truth_conditioned_candidate",
                        "source_class_candidates": case.source_class_candidates,
                    },
                    {"seed": seed, **explanation_parameters},
                    None,
                    None,
                    "False-negative target is unsupported because no unique source class maps to "
                    "the ground-truth class.",
                )
                records.append(asdict(record))
                continue

            if method == "lime":
                target = (
                    ExplanationTarget(
                        "ground_truth_conditioned_class_probability",
                        "ground_truth_conditioned_candidate",
                        explanation_parameters["association_iou"],
                        case.source_class_id,
                    )
                    if case.kind == "fn"
                    else ExplanationTarget(
                        "same_class_detection_confidence",
                        "same_class_max_iou_to_original_box",
                        explanation_parameters["association_iou"],
                        case.source_class_id,
                    )
                )
            else:
                target = (
                    ExplanationTarget(
                        "ground_truth_conditioned_class_probability",
                        "ground_truth_conditioned_candidate",
                        None,
                        case.source_class_id,
                    )
                    if case.kind == "fn"
                    else ExplanationTarget(
                        "raw_class_probability",
                        "unique_post_nms_raw_candidate",
                        None,
                        case.source_class_id,
                    )
                )
            request = ExplanationRequest(
                1,
                case,
                method,
                target,
                explanation_parameters,
                seed,
            )
            record = strategy.explain(request, (config, images[case.image_id], path, device))
            records.append(asdict(record))

        manifest = {
            "schema_version": 1,
            "provisional": True,
            "method": method,
            "method_version": 1,
            "seed": seed,
            "run_verification_sha256": hashlib.sha256(
                json.dumps(verification, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "export_sha256": export.export_sha256,
            "model": {
                "architecture": config.architecture,
                "checkpoint_sha256": config.checkpoint_sha256,
                "checkpoint_source": config.checkpoint_source,
                "checkpoint_version": config.checkpoint_version,
                "checkpoint_license": config.checkpoint_license,
            },
            "inference": {
                "device": device,
                "imgsz": config.imgsz,
                "confidence_floor": config.confidence_floor,
                "nms_iou": config.nms_iou,
                "max_detections": config.max_detections,
                "class_agnostic_nms": config.class_agnostic_nms,
                "precision": config.precision,
                "preprocessing": config.preprocessing,
            },
            "environment": _explanation_runtime(device),
            "baseline_environment": baseline_environment,
            "explanation_code_sha256": _explanation_code_sha256(),
            "selection": {"split": "val", "case_ids": [case.case_id for case in cases]},
            "cases": records,
            "limitations": [
                "Provisional positive-only evaluation; explanations are diagnostic, not causal "
                "evidence.",
                "False-negative Grad-CAM is recorded as unsupported in this delivery.",
                "LIME uses deterministic grid segments and a local weighted linear surrogate; "
                "perturbation scores are tied to the selected class and original box by IoU.",
            ],
        }
        with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
        staging.rename(output_root)

    return output_root
