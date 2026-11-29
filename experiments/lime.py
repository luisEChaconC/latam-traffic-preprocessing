import hashlib
import math
from dataclasses import asdict
from pathlib import Path

from .explainability import ExplanationRecord
from .inference import PREPROCESSING, _decode_image, _predict_image, _validate_model
from .inputs import digest

DEFAULT_PARAMETERS = {
    "num_samples": 200,
    "grid_size": 8,
    "kernel_width": 0.25,
    "ridge_alpha": 1.0,
    "top_features": 8,
    "association_iou": 0.5,
}


def validate_lime_parameters(parameters):
    if not isinstance(parameters, dict):
        raise ValueError("LIME parameters must be an object")
    unknown = set(parameters) - set(DEFAULT_PARAMETERS)

    if unknown:
        raise ValueError(f"Unknown LIME parameters: {', '.join(sorted(unknown))}")

    values = {**DEFAULT_PARAMETERS, **parameters}

    for name, minimum, maximum in (
        ("num_samples", 20, 2000),
        ("grid_size", 2, 16),
        ("top_features", 1, 64),
    ):
        value = values[name]

        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")

    if values["top_features"] > values["grid_size"] ** 2:
        raise ValueError("top_features cannot exceed the number of grid segments")

    for name in ("kernel_width", "ridge_alpha"):
        value = values[name]

        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")

    association_iou = values["association_iou"]

    if (
        type(association_iou) not in (int, float)
        or not math.isfinite(association_iou)
        or not 0 <= association_iou <= 1
    ):
        raise ValueError("association_iou must be between zero and one")

    return values


def _grid_segments(height, width, grid_size):
    import numpy as np

    rows = np.arange(height, dtype=np.int32) * grid_size // height
    columns = np.arange(width, dtype=np.int32) * grid_size // width
    return rows[:, None] * grid_size + columns[None, :]


def _box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


class LimeStrategy:
    method = "lime"

    def __init__(self):
        self.model = None
        self.checkpoint = None

    def explain(self, request, context):
        import cv2
        import numpy as np
        import torch
        import ultralytics

        config, image, output_path, device = context
        case = request.case
        parameters = validate_lime_parameters(request.parameters)

        if case.source_class_id is None:
            return ExplanationRecord(
                1,
                case,
                self.method,
                "unsupported",
                {"target": asdict(request.target)},
                {"seed": request.seed, **parameters},
                None,
                None,
                "No unique source class is available for the selected target class.",
            )
        if config.preprocessing != PREPROCESSING:
            raise ValueError("LIME requires the frozen baseline preprocessing policy")
        if ultralytics.__version__ != "8.4.220":
            raise ValueError("LIME requires Ultralytics 8.4.220")

        checkpoint = Path(config.checkpoint).resolve()

        if digest(checkpoint) != config.checkpoint_sha256:
            raise ValueError("Checkpoint digest changed before explanation")

        torch.manual_seed(request.seed % (1 << 64))

        if self.model is None:
            self.model = ultralytics.YOLO(str(checkpoint))
            self.checkpoint = checkpoint

            if digest(checkpoint) != config.checkpoint_sha256:
                raise ValueError("Checkpoint digest changed during loading")
            _validate_model(self.model, config.checkpoint_classes, config.architecture)
        elif self.checkpoint != checkpoint:
            raise ValueError("One LIME strategy cannot explain multiple checkpoints")

        model = self.model
        baseline = _predict_image(model, image, config, device)
        saved = None

        if case.kind in ("tp", "fp"):
            saved = next((row for row in baseline if row.prediction_id == case.prediction_id), None)

            if saved is None or (
                saved.source_class_id != case.source_class_id
                or saved.target_class_id != case.target_class_id
                or saved.bbox_xyxy != case.bbox_xyxy
                or saved.confidence != case.confidence
            ):
                raise ValueError("Saved prediction target no longer matches the checkpoint output")

        content = Path(image.image_path).read_bytes()

        if hashlib.sha256(content).hexdigest() != image.sha256:
            raise ValueError(f"Image digest changed before explanation: {image.image_id}")

        pixels = _decode_image(content)

        if pixels is None or pixels.shape[:2] != (image.height, image.width):
            raise ValueError(f"Decoded dimensions disagree with export: {image.image_id}")

        segment_map = _grid_segments(image.height, image.width, parameters["grid_size"])
        segment_count = parameters["grid_size"] ** 2
        masks = np.ones((parameters["num_samples"], segment_count), dtype=np.uint8)
        random = np.random.RandomState(request.seed % (1 << 32))
        masks[1:] = random.randint(0, 2, size=masks[1:].shape, dtype=np.uint8)
        segment_means = np.stack(
            [pixels[segment_map == index].mean(axis=0) for index in range(segment_count)]
        )
        scores = []
        associations = []

        for index, mask in enumerate(masks):
            perturbed = pixels.copy()

            for segment_id in np.flatnonzero(mask == 0):
                perturbed[segment_map == segment_id] = segment_means[segment_id]

            detections = _predict_perturbed(model, perturbed, image, config, device)
            association, score = _associate(
                detections,
                case.source_class_id,
                case.bbox_xyxy,
                parameters["association_iou"],
                case,
                index,
                saved,
            )
            association["perturbation_index"] = index
            association["mask"] = "".join(str(value) for value in mask.tolist())
            associations.append(association)
            scores.append(score)

        distances = np.sqrt(np.mean((1 - masks) ** 2, axis=1))
        weights = np.exp(-((distances / parameters["kernel_width"]) ** 2))
        design = np.column_stack((np.ones(len(masks)), masks.astype(np.float64)))
        weighted_design = design * np.sqrt(weights[:, None])
        weighted_scores = np.asarray(scores, dtype=np.float64) * np.sqrt(weights)
        gram = weighted_design.T @ weighted_design
        penalty = np.eye(gram.shape[0]) * parameters["ridge_alpha"]
        penalty[0, 0] = 0
        coefficients = np.linalg.solve(gram + penalty, weighted_design.T @ weighted_scores)
        feature_weights = coefficients[1:]
        selected = sorted(
            range(segment_count), key=lambda index: (-abs(feature_weights[index]), index)
        )[: parameters["top_features"]]
        maximum = max((abs(feature_weights[index]) for index in selected), default=0.0)
        overlay = pixels.copy()

        for segment_id in selected:
            strength = abs(float(feature_weights[segment_id])) / maximum if maximum else 0.0
            color = (0, 220, 0) if feature_weights[segment_id] >= 0 else (0, 0, 220)
            region = segment_map == segment_id
            overlay[region] = cv2.addWeighted(
                overlay[region],
                1 - 0.4 * strength,
                np.full_like(overlay[region], color),
                0.4 * strength,
                0,
            )

        box = tuple(round(value) for value in case.bbox_xyxy)
        cv2.rectangle(overlay, box[:2], box[2:], (255, 255, 255), max(1, round(image.width / 800)))

        if Path(output_path).exists():
            raise FileExistsError(output_path)
        if not cv2.imwrite(str(output_path), overlay):
            raise OSError(f"Could not write LIME artifact: {output_path}")

        target = {
            "original_prediction_id": case.prediction_id,
            "ground_truth_box_index": case.box_index if case.kind == "fn" else None,
            "source_class_id": case.source_class_id,
            "target_class_id": case.target_class_id,
            "score_rule": request.target.score_rule,
            "score_definition": (
                "confidence from the associated same-class post-NMS YOLO detection"
            ),
            "association_rule": request.target.association_rule,
            "association_iou": parameters["association_iou"],
            "zero_score_rule": (
                "zero when no same-class post-NMS candidate meets the original-box IoU threshold"
            ),
            "bbox_xyxy_original": case.bbox_xyxy,
        }
        selected_features = [
            {
                "segment_id": index,
                "weight": float(feature_weights[index]),
                "rank": rank,
            }
            for rank, index in enumerate(selected, start=1)
        ]

        return ExplanationRecord(
            1,
            case,
            self.method,
            "completed",
            {**target, "perturbed_output_associations": associations},
            {
                "seed": request.seed,
                **parameters,
                "segmentation": "uniform_grid",
                "baseline_color": "truncated_per_segment_mean_bgr",
                "distance": "root_mean_square_missing_segment_fraction",
                "kernel": "exp_negative_squared_distance_over_width_squared",
                "surrogate": "weighted_ridge_with_unpenalized_intercept",
                "feature_selection": "highest_absolute_coefficient",
                "selected_features": selected_features,
                "output_coordinate_space": "original_image_pixels",
                "output_size": [image.width, image.height],
            },
            Path(output_path).name,
            digest(output_path),
            None,
        )


def _predict_perturbed(model, pixels, image, config, device):
    results = model.predict(
        source=pixels,
        device=device,
        imgsz=config.imgsz,
        rect=False,
        batch=1,
        quantize=16 if config.precision == "float16" else 32,
        conf=config.confidence_floor,
        iou=config.nms_iou,
        nms=True,
        agnostic_nms=config.class_agnostic_nms,
        max_det=config.max_detections,
        classes=None,
        augment=False,
        tile=False,
        compile=False,
        embed=None,
        visualize=False,
        save=False,
        verbose=False,
    )

    if len(results) != 1 or results[0].orig_shape != (image.height, image.width):
        raise ValueError("Perturbed detector output has unexpected image coordinates")

    boxes = results[0].boxes

    if boxes is None:
        return []

    detections = []

    for candidate_index, row in enumerate(boxes.data.cpu().tolist()):
        x1, y1, x2, y2, confidence, source_id = row

        if not source_id.is_integer() or int(source_id) not in config.class_mapping:
            raise ValueError(f"Unexpected checkpoint class {source_id}: {image.image_id}")

        detections.append(
            {
                "candidate_index": candidate_index,
                "source_class_id": int(source_id),
                "bbox_xyxy": (x1, y1, x2, y2),
                "confidence": confidence,
            }
        )

    return detections


def _associate(
    detections, source_class_id, target_box, minimum_iou, case, perturbation_index, saved
):
    candidates = [
        {
            **row,
            "iou_to_original_box": _box_iou(row["bbox_xyxy"], target_box),
        }
        for row in detections
        if row["source_class_id"] == source_class_id
    ]
    candidates.sort(
        key=lambda row: (
            -row["iou_to_original_box"],
            -row["confidence"],
            row["bbox_xyxy"],
            row["candidate_index"],
        )
    )
    best = candidates[0] if candidates else None
    matched = best if best and best["iou_to_original_box"] >= minimum_iou else None
    associated_id = None

    if matched is not None:
        if perturbation_index == 0 and saved is not None:
            if (
                tuple(matched["bbox_xyxy"]) != saved.bbox_xyxy
                or matched["confidence"] != saved.confidence
                or matched["source_class_id"] != saved.source_class_id
            ):
                raise ValueError("LIME original perturbation did not reproduce its saved target")
            associated_id = saved.prediction_id
        else:
            associated_id = (
                f"perturbation:{perturbation_index}:candidate:{matched['candidate_index']}"
            )

    record = {
        "original_target": case.prediction_id or f"box:{case.box_index}",
        "associated_prediction_id": associated_id,
        "association_status": (
            "associated" if matched else ("below_association_iou" if best else "no_candidate")
        ),
        "candidate": (
            {
                "candidate_index": best["candidate_index"],
                "source_class_id": best["source_class_id"],
                "bbox_xyxy_original": best["bbox_xyxy"],
                "confidence": best["confidence"],
                "iou_to_original_box": best["iou_to_original_box"],
            }
            if best
            else None
        ),
        "score": matched["confidence"] if matched else 0.0,
    }
    return record, record["score"]
