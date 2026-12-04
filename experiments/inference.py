import hashlib
import json
import re
from dataclasses import asdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from platform import python_version
from tempfile import NamedTemporaryFile

from preprocessing.slurm import prepare_slurm_job, request_from_dict

from .contracts import Prediction, require_text
from .inputs import digest, validate_inputs, validate_predictions

PREPROCESSING = "ultralytics-square-letterbox-bgr-v1"


def prepare_evaluation_slurm_job(request_path, package_dir):
    request_bytes = Path(request_path).read_bytes()
    request = json.loads(request_bytes)

    if not isinstance(request, dict) or set(request) != {"evaluation", "job"}:
        raise ValueError("Fold package request must contain evaluation and job objects")

    evaluation = request["evaluation"]
    fields = {"config", "release", "release_sha256", "fold_index", "device"}
    if not isinstance(evaluation, dict) or set(evaluation) != fields:
        raise ValueError("Evaluation request has missing or unexpected fields")

    config = _remote_path(evaluation["config"], "evaluation.config")
    release = _remote_path(evaluation["release"], "evaluation.release")
    release_sha256 = evaluation["release_sha256"]
    if not isinstance(release_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", release_sha256
    ):
        raise ValueError("evaluation.release_sha256 must be a lowercase SHA-256 digest")
    fold_index = evaluation["fold_index"]
    if type(fold_index) is not int or fold_index < 0:
        raise ValueError("evaluation.fold_index must be a nonnegative integer")
    device = evaluation["device"]
    if not isinstance(device, str) or (
        device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", device)
    ):
        raise ValueError("evaluation.device must be cpu or an explicit CUDA device")

    job = request["job"]
    if not isinstance(job, dict):
        raise ValueError("job must be an object")
    job_fields = {
        "working_directory",
        "remote_package",
        "log_directory",
        "job_name",
        "resources",
        "remote_python",
        "python_environment",
        "uploads",
        "downloads",
        "upload_paths",
        "stage_argv",
        "collect_argv",
    }
    if not set(job) <= job_fields:
        raise ValueError("job contains unsupported fields")
    required = {
        "working_directory",
        "remote_package",
        "log_directory",
        "job_name",
        "resources",
        "remote_python",
        "python_environment",
    }
    if not required <= set(job):
        raise ValueError("Fold Slurm request is missing required job fields")
    working_directory = _remote_path(job["working_directory"], "job.working_directory")
    remote_package = _remote_path(job["remote_package"], "job.remote_package")
    if PurePosixPath(remote_package).is_relative_to(PurePosixPath(working_directory)):
        raise ValueError("job.remote_package must be outside the code working directory")
    if PurePosixPath(remote_package).is_relative_to(PurePosixPath(release).parent):
        raise ValueError("job.remote_package must be outside the pinned release directory")

    environment = job["python_environment"]
    if not isinstance(environment, dict) or not isinstance(environment.get("venv"), str):
        raise ValueError("Fold jobs require the shared CUDA Python environment")
    if not isinstance(job["resources"], dict):
        raise ValueError("job.resources must be an object")

    resources = job["resources"]
    gpu_count = resources.get("gpu_count")
    gpu_type = resources.get("gpu_type")
    if device == "cpu" and gpu_count is not None:
        raise ValueError("CPU evaluation must not request a Slurm GPU")
    if device != "cpu" and (type(gpu_count) is not int or gpu_count < 1 or not gpu_type):
        raise ValueError("CUDA evaluation requires an explicit typed Slurm GPU allocation")
    if device.startswith("cuda:") and int(device.partition(":")[2]) >= gpu_count:
        raise ValueError("evaluation.device selects more CUDA devices than Slurm allocates")

    python = str(PurePosixPath(environment["venv"]) / "bin" / "python")
    argv = [
        python,
        "-m",
        "experiments.fold_slurm",
        "run",
        "--config",
        config,
        "--release",
        release,
        "--release-sha256",
        release_sha256,
        "--fold-index",
        str(fold_index),
        "--device",
        device,
    ]
    slurm_request = request_from_dict({**job, "argv": argv})
    package = prepare_slurm_job(slurm_request, Path(package_dir))
    request_copy = package.directory / "evaluation-request.json"
    request_copy.write_bytes(request_bytes)
    request_sha256 = hashlib.sha256(request_bytes).hexdigest()

    with package.readme.open("a", encoding="utf-8") as stream:
        stream.write(
            "\n## Scientific fold evaluation\n\n"
            f"- Package request: `{request_copy.name}` (SHA-256 `{request_sha256}`)\n"
            f"- Evaluation configuration: `{config}`\n"
            f"- Pinned scientific release: `{release}` (SHA-256 `{release_sha256}`)\n"
            f"- Development fold index: `{fold_index}`\n"
            f"- Evaluation device: `{device}`\n"
            "- Evaluation resolves the selected fold from the pinned release and uses only its "
            "Development validation rows; locked regional tests are not evaluated.\n"
            "- Results are written under `LATAM_JOB_OUTPUT/evaluation`, keyed by Slurm job ID.\n"
            "- The offline workload profile must hash-pin Ultralytics 8.4.220 and all required "
            "wheels. `job.sh prepare` initializes the shared `.venv` from those paths.\n"
            "- Initialize the shared CUDA environment with `python -m preprocessing.init_cluster` "
            "using a verified lock and intended cluster paths. It connects through SSH alias "
            "`cluster`, stores verified assets under `.cluster-bootstrap`, and invokes "
            "`preprocessing.bootstrap_cluster`. Use its returned `remote_python` and base "
            "environment paths in the package request. Its `python_environment.requirements` "
            "points to the CUDA base profile; set that field to a separate, complete, "
            "hash-locked workload profile with Ultralytics 8.4.220 and its dependencies, "
            "and verify the profile and wheelhouse paths are staged before packaging.\n"
            "- The generic collector supports text artifacts only; binary model and dataset "
            "artifacts remain on cluster storage.\n"
        )

    return package


def _remote_path(value, name):
    if not isinstance(value, str) or not value or any(char in value for char in "\x00\r\n"):
        raise ValueError(f"{name} must be an absolute cluster path")

    path = PurePosixPath(value)
    if value.startswith("//") or not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError(f"{name} must be an absolute cluster path without parent traversal")

    return value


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
