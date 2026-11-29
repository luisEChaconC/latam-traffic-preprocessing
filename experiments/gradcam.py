import hashlib
from dataclasses import asdict
from pathlib import Path

from .explainability import ExplanationRecord
from .inference import PREPROCESSING, _decode_image, _predict_image, _validate_model
from .inputs import digest


class GradCAMStrategy:
    method = "gradcam"

    def __init__(self):
        self.model = None
        self.checkpoint = None

    def explain(self, request, context):
        import cv2
        import numpy as np
        import torch
        import ultralytics
        from ultralytics.utils.ops import scale_boxes, xywh2xyxy

        config, image, output_path, device = context
        case = request.case

        if case.kind == "fn":
            return ExplanationRecord(
                1,
                case,
                self.method,
                "unsupported",
                {
                    "target": asdict(request.target),
                    "rule": "ground_truth_conditioned_target_not_implemented",
                },
                {},
                None,
                None,
                "False-negative Grad-CAM requires a ground-truth-conditioned target.",
            )
        if config.architecture != "yolov8s":
            raise ValueError("Grad-CAM currently supports YOLOv8s checkpoints only")
        if case.prediction_id is None or case.source_class_id is None:
            raise ValueError("Grad-CAM detection cases require prediction and source class IDs")
        if config.preprocessing != PREPROCESSING:
            raise ValueError("Grad-CAM requires the frozen baseline preprocessing policy")
        if ultralytics.__version__ != "8.4.220":
            raise ValueError("Grad-CAM requires Ultralytics 8.4.220")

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
            raise ValueError("One Grad-CAM strategy cannot explain multiple checkpoints")

        model = self.model
        detections = _predict_image(model, image, config, device)
        saved = next((row for row in detections if row.prediction_id == case.prediction_id), None)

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
        predictor = model.predictor
        input_tensor = predictor.preprocess(predictor.pre_transform([pixels]))
        input_tensor.requires_grad_(True)
        detector = predictor.model.model
        detector.eval()
        detector.to(device=input_tensor.device, dtype=input_tensor.dtype)
        head = detector.model[-1]
        layer_indices = (21, 18, 15)
        activations = {}
        handles = [
            detector.model[index].register_forward_hook(
                lambda _, __, output, layer_index=index: activations.__setitem__(
                    layer_index, output
                )
            )
            for index in layer_indices
        ]

        try:
            head.shape = None
            with torch.enable_grad():
                output = detector(input_tensor)
                if not isinstance(output, tuple) or len(output) != 2:
                    raise ValueError("YOLOv8s detection model did not expose raw inference outputs")
                raw = output[1]
                if not isinstance(raw, dict) or not isinstance(raw.get("scores"), torch.Tensor):
                    raise ValueError(
                        "YOLOv8s detection head did not expose differentiable raw scores"
                    )

                scores = raw["scores"][0].sigmoid()
                decoded = xywh2xyxy(head._get_decode_boxes(raw)[0].transpose(0, 1))
                original_boxes = scale_boxes(
                    tuple(input_tensor.shape[2:]), decoded.clone(), (image.height, image.width)
                )
                confidence_delta = (scores[case.source_class_id] - case.confidence).abs()
                overlaps = _iou_rows(original_boxes, case.bbox_xyxy)
                candidates = torch.where((confidence_delta <= 1e-4) & (overlaps >= 0.999))[0]

                if candidates.numel() != 1:
                    raise ValueError(
                        "Could not uniquely map the saved post-NMS detection to one raw YOLOv8s "
                        "candidate"
                    )
                candidate_index = int(candidates.item())
                target_score = scores[case.source_class_id, candidate_index]
                gradients = torch.autograd.grad(
                    target_score,
                    tuple(activations[index] for index in layer_indices),
                    retain_graph=False,
                )
                cam = None
                selected_layer = None

                for layer_index, gradient in zip(layer_indices, gradients, strict=True):
                    activation = activations[layer_index]
                    weights = gradient.mean(dim=(2, 3), keepdim=True)
                    candidate_cam = torch.relu((weights * activation).sum(dim=1))[0]

                    if torch.isfinite(candidate_cam).all() and float(
                        candidate_cam.detach().max()
                    ) > float(candidate_cam.detach().min()):
                        cam = candidate_cam
                        selected_layer = layer_index
                        break

            if cam is None:
                raise ValueError("Grad-CAM target produced a nonfinite or constant heatmap")
            cam = (cam - cam.min()) / (cam.max() - cam.min())
            cam = torch.nn.functional.interpolate(
                cam[None, None],
                size=tuple(input_tensor.shape[2:]),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam = cam.detach().cpu().numpy()
        finally:
            for handle in handles:
                handle.remove()

        letterbox_height, letterbox_width = cam.shape
        scale = min(letterbox_width / image.width, letterbox_height / image.height)
        resized_width = round(image.width * scale)
        resized_height = round(image.height * scale)
        pad_x = (letterbox_width - resized_width) // 2
        pad_y = (letterbox_height - resized_height) // 2
        cam = cam[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width]
        heatmap = cv2.resize(cam, (image.width, image.height), interpolation=cv2.INTER_LINEAR)
        heatmap = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
        overlay = cv2.addWeighted(
            pixels,
            0.55,
            cv2.applyColorMap(heatmap, cv2.COLORMAP_JET),
            0.45,
            0,
        )
        box = tuple(round(value) for value in case.bbox_xyxy)
        cv2.rectangle(overlay, box[:2], box[2:], (255, 255, 255), max(1, round(image.width / 800)))

        if Path(output_path).exists():
            raise FileExistsError(output_path)
        if not cv2.imwrite(str(output_path), overlay):
            raise OSError(f"Could not write Grad-CAM artifact: {output_path}")

        return ExplanationRecord(
            1,
            case,
            self.method,
            "completed",
            {
                "prediction_id": case.prediction_id,
                "source_class_id": case.source_class_id,
                "target_class_id": case.target_class_id,
                "raw_candidate_index": candidate_index,
                "score": float(target_score.detach().cpu()),
                "score_rule": request.target.score_rule,
                "association_rule": request.target.association_rule,
                "association_tolerances": {"confidence_abs": 1e-4, "bbox_iou_min": 0.999},
                "layer": f"model.{selected_layer}",
                "bbox_xyxy_original": case.bbox_xyxy,
            },
            {
                "seed": request.seed,
                "preprocessing": config.preprocessing,
                "layer_candidates": [f"model.{index}" for index in layer_indices],
                "output_coordinate_space": "original_image_pixels",
                "output_size": [image.width, image.height],
                "activation_weighting": "mean_gradient_spatially_then_relu_weighted_sum",
                "heatmap_normalization": "per_case_min_max",
            },
            Path(output_path).name,
            digest(output_path),
            None,
        )


def _iou_rows(boxes, target):
    import torch

    target_box = boxes.new_tensor(target)
    left_top = torch.maximum(boxes[:, :2], target_box[:2])
    right_bottom = torch.minimum(boxes[:, 2:], target_box[2:])
    intersection = (right_bottom - left_top).clamp(min=0).prod(dim=1)
    area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=1)
    target_area = (target_box[2:] - target_box[:2]).clamp(min=0).prod()
    return intersection / (area + target_area - intersection).clamp(min=1e-12)
