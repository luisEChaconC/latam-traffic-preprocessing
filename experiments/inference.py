import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from platform import python_version
from tempfile import NamedTemporaryFile

from .contracts import Prediction, require_text
from .inputs import digest, validate_inputs, validate_predictions

PREPROCESSING = "ultralytics-square-letterbox-bgr-v1"


def _decode_image(content):
    import cv2
    import numpy as np
    from PIL import Image

    pixels = cv2.imdecode(
        np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )

    # OpenCV's TIFF decoder applies orientation despite IMREAD_IGNORE_ORIENTATION.
    with Image.open(BytesIO(content)) as opened:
        if opened.format != "TIFF":
            return pixels

        orientation = opened.getexif().get(274, 1)

        # Some TIFF sample types lack an OpenCV color decoder. Pillow converts
        # these to eight-bit RGB, clipping numeric grayscale samples to [0, 255].
        if pixels is None:
            pixels = cv2.cvtColor(np.asarray(opened.convert("RGB")), cv2.COLOR_RGB2BGR)

    transforms = {
        2: lambda: cv2.flip(pixels, 1),
        3: lambda: cv2.rotate(pixels, cv2.ROTATE_180),
        4: lambda: cv2.flip(pixels, 0),
        5: lambda: cv2.transpose(pixels),
        6: lambda: cv2.rotate(pixels, cv2.ROTATE_90_COUNTERCLOCKWISE),
        7: lambda: cv2.flip(cv2.transpose(pixels), -1),
        8: lambda: cv2.rotate(pixels, cv2.ROTATE_90_CLOCKWISE),
    }

    if pixels is not None and orientation in transforms:
        return transforms[orientation]()

    return pixels


def _predict_image(model, image, config, device):
    content = Path(image.image_path).read_bytes()

    if hashlib.sha256(content).hexdigest() != image.sha256:
        raise ValueError(f"Image digest changed before inference: {image.image_id}")

    pixels = _decode_image(content)
    expected_shape = (image.height, image.width)

    if pixels is None or pixels.shape[:2] != expected_shape:
        raise ValueError(f"Decoded dimensions disagree with export: {image.image_id}")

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

    if len(results) != 1 or results[0].orig_shape != expected_shape or results[0].boxes is None:
        raise ValueError(f"Expected one detection result in original coordinates: {image.image_id}")

    rows = results[0].boxes.data.cpu().tolist()
    predictions = []

    if len(rows) > config.max_detections:
        raise ValueError(f"Detection limit exceeded: {image.image_id}")

    for x1, y1, x2, y2, confidence, source_id in rows:
        if not source_id.is_integer() or int(source_id) not in config.class_mapping:
            raise ValueError(f"Unexpected checkpoint class {source_id}: {image.image_id}")

        predictions.append((confidence, int(source_id), (x1, y1, x2, y2)))

    predictions.sort(key=lambda row: (-row[0], row[1], row[2]))

    return [
        Prediction(
            f"{image.image_id}:{index}",
            image.image_id,
            image.split,
            source_id,
            config.class_mapping[source_id],
            confidence,
            box,
        )
        for index, (confidence, source_id, box) in enumerate(predictions)
    ]


def _validate_model(model, checkpoint_classes, architecture):
    from ultralytics.nn.modules import C2f, Conv, Detect
    from ultralytics.nn.tasks import DetectionModel

    if model.task != "detect" or model.names != checkpoint_classes:
        raise ValueError("Checkpoint task or class names disagree with baseline configuration")
    if not isinstance(model.model, DetectionModel):
        raise ValueError("Expected an Ultralytics detection checkpoint")

    if architecture in ("yolo11s", "yolo26s"):
        model_yaml = model.model.yaml
        yaml_file = Path(str(model_yaml.get("yaml_file", ""))).name
        family = architecture.removesuffix("s")
        scale = model_yaml.get("scale")
        scale_specific_file = f"{architecture}.yaml"
        family_file = f"{family}.yaml"

        matches_scale_specific_file = yaml_file == scale_specific_file and scale in (None, "s")
        matches_family_file = yaml_file == family_file and scale == "s"

        if not (matches_scale_specific_file or matches_family_file):
            raise ValueError(f"Checkpoint architecture does not match {architecture}")

        return

    if architecture != "yolov8s":
        raise ValueError("Unsupported detection architecture")

    # Check the loaded graph, including legacy checkpoints without a scale field.
    layers = model.model.model
    blocks = (2, 4, 6, 8, 12, 15, 18, 21)

    if (
        len(layers) != 23
        or type(layers[0]) is not Conv
        or layers[0].conv.out_channels != 32
        or any(type(layers[index]) is not C2f for index in blocks)
        or tuple(len(layers[index].m) for index in blocks) != (1, 2, 2, 1, 1, 1, 1, 1)
        or type(layers[-1]) is not Detect
        or getattr(model.model, "end2end", False)
    ):
        raise ValueError("Expected a YOLOv8s detection checkpoint with standard NMS")


def _write_capture(path, payload):
    path = Path(path)
    temporary = None

    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, allow_nan=False, sort_keys=True, separators=(",", ":"))
            stream.write("\n")

        # Publish only complete captures and reject an existing destination.
        path.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink()


def _validate_device(device):
    require_text(device, "device")
    cuda_index = device.removeprefix("cuda:")

    if device != "cpu" and not (cuda_index.isascii() and cuda_index.isdecimal()):
        raise ValueError("Expected cpu or a single CUDA device index")


def _load_model(config, device):
    _validate_device(device)
    checkpoint = Path(config.checkpoint).resolve()

    if checkpoint.suffix != ".pt":
        raise ValueError("Expected a local PyTorch .pt checkpoint")
    if config.preprocessing != PREPROCESSING:
        raise ValueError(f"Expected preprocessing policy {PREPROCESSING}")

    import cv2
    import torch
    import torchvision
    import ultralytics
    from PIL import __version__ as pillow_version

    # Import torchvision explicitly so Ultralytics uses the same NMS backend in every caller.
    if ultralytics.__version__ != "8.4.220":
        raise ValueError("Prediction capture requires Ultralytics 8.4.220")

    if digest(checkpoint) != config.checkpoint_sha256:
        raise ValueError("Checkpoint changed before loading")

    # Preserve the full range of seeds accepted by BaselineConfig.
    torch_seed = config.seed % (1 << 64)
    torch.manual_seed(torch_seed)

    model = ultralytics.YOLO(str(checkpoint))

    if digest(checkpoint) != config.checkpoint_sha256:
        raise ValueError("Checkpoint changed during loading")

    _validate_model(model, config.checkpoint_classes, config.architecture)

    return model, torch_seed, cv2, torch, torchvision, ultralytics, pillow_version


def _capture_images(config, export, images, *, device, model, split):
    images = tuple(images)
    expected_images = {image.image_id: image for image in export.images if image.split == split}

    if not images or {image.image_id for image in images} != expected_images.keys():
        raise ValueError("Inference images must cover the selected partition exactly")
    if any(
        image.split != split or expected_images.get(image.image_id) != image for image in images
    ):
        raise ValueError("Inference images disagree with the selected export partition")

    image_rows = []
    all_predictions = []

    for image in images:
        predictions = _predict_image(model, image, config, device)

        if model.predictor.model.fp16 != (config.precision == "float16"):
            raise ValueError("Backend precision disagrees with baseline configuration")

        all_predictions.extend(predictions)
        image_rows.append(
            {
                "image_id": image.image_id,
                "width": image.width,
                "height": image.height,
                "at_detection_limit": len(predictions) == config.max_detections,
                "predictions": [asdict(prediction) for prediction in predictions],
            }
        )

    validate_predictions(all_predictions, export, config, split)

    return image_rows, all_predictions


def _capture_metadata(
    model, device, torch_seed, cv2, torch, torchvision, ultralytics, pillow_version
):
    runtime_device = model.predictor.device

    if runtime_device.type not in ("cpu", "cuda"):
        raise ValueError("Prediction capture requires a CPU or CUDA device")

    return {
        "inference": {
            "torch_seed": torch_seed,
            "device": str(runtime_device),
            "device_requested": device,
            "effective_imgsz": list(model.predictor.imgsz),
            "batch_size": 1,
            "rect": False,
            "augment": False,
            "decode": "opencv_bgr_stored_orientation_with_tiff_correction",
            "tiff_fallback": "pillow_rgb8_clipping_numeric_grayscale",
            "letterbox": "centered_aspect_preserving_bilinear_padding_114",
            "tensor": "rgb_chw_uint8_div_255",
            "tile": False,
            "compile": False,
            "nms_backend": "torchvision",
            "nms": True,
            "nms_max_candidates": 30000,
            "nms_multi_label": False,
            "nms_time_limit_seconds": 2.05,
            "confidence_comparison": "strictly_greater_in_backend_precision",
            "unsupported_classes": "retain_with_null_target_after_nms_and_detection_limit",
            "prediction_order": "confidence_desc_source_class_asc_xyxy_asc",
        },
        "environment": {
            "python": python_version(),
            "ultralytics": ultralytics.__version__,
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "opencv": cv2.__version__,
            "pillow": pillow_version,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if runtime_device.type == "cuda" else None,
            "device_name": (
                torch.cuda.get_device_name(runtime_device)
                if runtime_device.type == "cuda"
                else None
            ),
        },
    }


def capture_partition_images(config, export, images, *, device):
    _validate_device(device)

    if device == "cpu" and config.precision == "float16":
        raise ValueError("Float16 prediction capture requires CUDA")

    model, torch_seed, cv2, torch, torchvision, ultralytics, pillow_version = _load_model(
        config, device
    )
    image_rows, predictions = _capture_images(
        config, export, images, device=device, model=model, split="val"
    )
    metadata = _capture_metadata(
        model, device, torch_seed, cv2, torch, torchvision, ultralytics, pillow_version
    )

    return image_rows, predictions, metadata


def capture_predictions(config, split, output_path, *, device):
    # Capture one explicitly selected saved partition and publish one JSON artifact.
    if split not in ("val", "test"):
        raise ValueError("Prediction capture requires val or test")

    _validate_device(device)

    output_path = Path(output_path)

    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    if not output_path.parent.is_dir():
        raise FileNotFoundError(output_path.parent)

    export = validate_inputs(config)

    if device == "cpu" and config.precision == "float16":
        raise ValueError("Float16 prediction capture requires CUDA")

    model, torch_seed, cv2, torch, torchvision, ultralytics, pillow_version = _load_model(
        config, device
    )
    selected_images = tuple(image for image in export.images if image.split == split)
    image_rows, _ = _capture_images(
        config, export, selected_images, device=device, model=model, split=split
    )
    metadata = _capture_metadata(
        model, device, torch_seed, cv2, torch, torchvision, ultralytics, pillow_version
    )

    payload = {
        "schema_version": 1,
        "provisional": True,
        "split": split,
        "export_sha256": export.export_sha256,
        "target_classes": export.classes,
        "configuration": asdict(config),
        "inference": metadata["inference"],
        "environment": metadata["environment"],
        "images": image_rows,
    }

    _write_capture(output_path, payload)
