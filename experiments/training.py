import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .contracts import SUPPORTED_ARCHITECTURES
from .scientific_release import read_development_fold

_CONFIG_FIELDS = {
    "schema_version",
    "initial_checkpoint",
    "initial_checkpoint_sha256",
    "checkpoint_source",
    "checkpoint_version",
    "checkpoint_license",
    "architecture",
    "checkpoint_classes",
    "epochs",
    "patience",
    "batch",
    "imgsz",
    "seed",
    "workers",
    "augment",
    "optimizer",
    "lr0",
}
_OPTIMIZERS = {"SGD", "Adam", "AdamW"}
_YOLO_AUGMENTATION = {
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "close_mosaic": 10,
    "multi_scale": 0.0,
}
_NO_AUGMENTATION = {key: 0 for key in _YOLO_AUGMENTATION}


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_value(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    path = Path(path)
    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _working_tree_sha256(root):
    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-ext-diff", "--binary", "HEAD"],
        check=True,
        capture_output=True,
    ).stdout
    untracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    working_tree = hashlib.sha256(diff)

    for raw_path in sorted(path for path in untracked if path):
        path = root / os.fsdecode(raw_path)
        if path.is_file():
            working_tree.update(raw_path)
            working_tree.update(b"\0")
            working_tree.update(bytes.fromhex(_sha256(path)))

    return working_tree.hexdigest()


def _validate_config(config):
    if type(config) is not dict or set(config) != _CONFIG_FIELDS:
        raise ValueError("Training configuration fields do not match schema version 1")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported training configuration schema")

    for name in (
        "initial_checkpoint",
        "checkpoint_source",
        "checkpoint_version",
        "checkpoint_license",
    ):
        if type(config[name]) is not str or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty string")

    digest = config["initial_checkpoint_sha256"]
    if (
        type(digest) is not str
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("initial_checkpoint_sha256 must be a lowercase SHA-256 digest")
    if config["architecture"] not in SUPPORTED_ARCHITECTURES:
        raise ValueError("Unsupported training architecture")
    classes = config["checkpoint_classes"]
    if (
        type(classes) is not dict
        or not classes
        or set(classes) != {str(index) for index in range(len(classes))}
        or any(type(value) is not str or not value.strip() for value in classes.values())
        or len(set(classes.values())) != len(classes)
    ):
        raise ValueError("checkpoint_classes must map contiguous IDs to unique names")
    for name, minimum in (
        ("epochs", 1),
        ("patience", 0),
        ("batch", 1),
        ("imgsz", 32),
        ("seed", 0),
        ("workers", 0),
    ):
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if type(config["augment"]) is not bool:
        raise ValueError("augment must be Boolean")
    if config["optimizer"] not in _OPTIMIZERS:
        raise ValueError("Unsupported optimizer")
    if (
        type(config["lr0"]) not in (int, float)
        or not math.isfinite(config["lr0"])
        or config["lr0"] <= 0
    ):
        raise ValueError("lr0 must be a positive finite number")


def _runtime():
    import torch
    import ultralytics

    root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    if ultralytics.__version__ != "8.4.220":
        raise ValueError("Training requires Ultralytics 8.4.220")

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "code_revision": revision,
        "code_dirty": dirty,
        "code_working_tree_sha256": _working_tree_sha256(root),
    }


def _dataset_names(release_path):
    from yaml import safe_load

    release = _json_value(release_path)
    export_path = Path(release_path).parent / release["dataset_export_ref"]["path"]
    export = _json_value(export_path)
    data_path = export_path.parent / "data.yaml"
    data = safe_load(data_path.read_text(encoding="utf-8"))
    names = data.get("names")
    class_count = data.get("nc")

    if type(class_count) is not int or class_count < 1:
        raise ValueError("Scientific export must declare a positive class count")
    if type(names) is list:
        names = {index: value for index, value in enumerate(names)}
    elif type(names) is dict:
        names = {int(key): value for key, value in names.items()}

    if (
        type(names) is not dict
        or set(names) != set(range(class_count))
        or any(type(value) is not str or not value.strip() for value in names.values())
    ):
        raise ValueError("Scientific export class names must cover every class ID")

    return export, data_path, names


def _release_reference_identity(release_path, reference_name):
    release = _json_value(release_path)
    reference = release[reference_name]
    artifact_path = (Path(release_path).parent / reference["path"]).resolve(strict=True)
    artifact_sha256 = _sha256(artifact_path)
    if artifact_sha256 != reference["sha256"]:
        raise ValueError(f"Scientific {reference_name} digest disagrees with the release")

    return str(artifact_path), artifact_sha256


def _fold_files(run_dir, fold, data_path, names):
    training_list = run_dir / "training_images.txt"
    validation_list = run_dir / "validation_images.txt"
    image_dir = run_dir / "dataset" / "images"
    label_dir = run_dir / "dataset" / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir()
    training = [
        _link_image(row, index, image_dir, label_dir) for index, row in enumerate(fold.training)
    ]
    validation = [
        _link_image(row, index + len(training), image_dir, label_dir)
        for index, row in enumerate(fold.validation)
    ]
    training_list.write_text(
        "".join(f"{row['training_image_path']}\n" for row in training), encoding="utf-8"
    )
    validation_list.write_text(
        "".join(f"{row['training_image_path']}\n" for row in validation), encoding="utf-8"
    )
    data = {
        "path": str(run_dir.resolve()),
        "train": str(training_list.resolve()),
        "val": str(validation_list.resolve()),
        "nc": len(names),
        "names": names,
    }
    data_file = run_dir / "fold_data.yaml"

    from yaml import safe_dump

    data_file.write_text(safe_dump(data, sort_keys=True), encoding="utf-8")

    assignment = {
        "release_path": fold.release_path,
        "release_sha256": fold.release_sha256,
        "fold_index": fold.fold_index,
        "training": training,
        "validation": validation,
        "source_data_yaml": str(data_path.resolve()),
    }
    _write_json(run_dir / "fold.json", assignment)

    return data_file


def _link_image(row, index, image_dir, label_dir):
    source_image = Path(row.image_path).resolve(strict=True)
    source_label = Path(row.label_path).resolve(strict=True)
    if _sha256(source_image) != row.image_sha256:
        raise ValueError(f"Image digest changed before training: {row.image_id}")

    name = f"{index:06d}{source_image.suffix.lower()}"
    image_path = image_dir / name
    label_path = label_dir / f"{index:06d}.txt"
    image_path.symlink_to(source_image)
    label_path.symlink_to(source_label)

    return {
        "image_id": row.image_id,
        "image_sha256": row.image_sha256,
        "group_id": row.group_id,
        "source_image_path": str(source_image),
        "source_label_path": str(source_label),
        "training_image_path": str(image_path),
    }


def _verify_fold_files(run_dir, fold, data_file, names, source_data_path):
    manifest = _json_value(run_dir / "fold.json")
    if (
        manifest.get("release_path") != fold.release_path
        or manifest.get("release_sha256") != fold.release_sha256
        or manifest.get("fold_index") != fold.fold_index
        or manifest.get("source_data_yaml") != str(source_data_path.resolve())
    ):
        raise ValueError("Resume fold manifest disagrees with the pinned release")

    for name, rows, offset in (
        ("training", fold.training, 0),
        ("validation", fold.validation, len(fold.training)),
    ):
        saved = manifest.get(name)
        if type(saved) is not list or len(saved) != len(rows):
            raise ValueError(f"Resume {name} membership differs from the Development fold")

        for index, row in enumerate(rows, offset):
            image = (
                run_dir / "dataset" / "images" / f"{index:06d}{Path(row.image_path).suffix.lower()}"
            )
            label = run_dir / "dataset" / "labels" / f"{index:06d}.txt"
            expected = {
                "image_id": row.image_id,
                "image_sha256": row.image_sha256,
                "group_id": row.group_id,
                "source_image_path": str(Path(row.image_path).resolve()),
                "source_label_path": str(Path(row.label_path).resolve()),
                "training_image_path": str(image),
            }
            if (
                saved[index - offset] != expected
                or not image.is_symlink()
                or not label.is_symlink()
            ):
                raise ValueError(f"Resume {name} file mapping differs: {row.image_id}")
            if (
                image.resolve() != Path(row.image_path).resolve()
                or label.resolve() != Path(row.label_path).resolve()
            ):
                raise ValueError(f"Resume {name} symlink target differs: {row.image_id}")

        expected_list = [
            str(
                run_dir / "dataset" / "images" / f"{index:06d}{Path(row.image_path).suffix.lower()}"
            )
            for index, row in enumerate(rows, offset)
        ]
        list_path = run_dir / f"{name}_images.txt"
        if list_path.read_text(encoding="utf-8").splitlines() != expected_list:
            raise ValueError(f"Resume {name} image list differs from the Development fold")

    from yaml import safe_load

    data = safe_load(data_file.read_text(encoding="utf-8"))
    if (
        type(data) is not dict
        or set(data) != {"path", "train", "val", "nc", "names"}
        or data["path"] != str(run_dir)
        or data["train"] != str((run_dir / "training_images.txt").resolve())
        or data["val"] != str((run_dir / "validation_images.txt").resolve())
        or data["nc"] != len(names)
        or data["names"] != names
    ):
        raise ValueError("Resume dataset config must contain only fold training and validation")


def _status(run_dir, status, *, error=None, last_checkpoint=None):
    value = {"status": status}
    if error is not None:
        value["error"] = error
    if last_checkpoint is not None:
        value["last_checkpoint"] = last_checkpoint
    _write_json(run_dir / "status.json", value)


def _verify_resume(
    run_dir,
    config,
    fold,
    device,
    configuration_path,
    configuration_sha256,
    dataset_export_path,
    dataset_export_sha256,
    fold_index_path,
    fold_index_sha256,
):
    if not run_dir.is_dir() or (run_dir / "complete.json").exists():
        raise ValueError("Resume requires an existing incomplete training run")
    if _json_value(run_dir / "training_config.json") != config:
        raise ValueError("Resume configuration differs from the original run")

    provenance = _json_value(run_dir / "provenance.json")
    if (
        provenance.get("release_path") != fold.release_path
        or provenance.get("release_sha256") != fold.release_sha256
        or provenance.get("fold_index") != fold.fold_index
        or provenance.get("device") != device
        or provenance.get("initial_checkpoint_sha256") != config["initial_checkpoint_sha256"]
        or provenance.get("configuration_path") != configuration_path
        or provenance.get("configuration_sha256") != configuration_sha256
        or provenance.get("dataset_export_path") != dataset_export_path
        or provenance.get("dataset_export_sha256") != dataset_export_sha256
        or provenance.get("fold_index_path") != fold_index_path
        or provenance.get("fold_index_sha256") != fold_index_sha256
    ):
        raise ValueError("Resume release, fold, device, or initial checkpoint differs")

    status = _json_value(run_dir / "status.json")
    if status.get("status") not in ("interrupted", "failed"):
        raise ValueError("Resume requires a failed or interrupted run with no active process")
    checkpoint = run_dir / "trainer" / "weights" / "last.pt"
    expected = status.get("last_checkpoint")
    if not checkpoint.is_file() or type(expected) is not str or _sha256(checkpoint) != expected:
        raise ValueError("Resume requires the unchanged recorded last.pt checkpoint")
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if type(state) is not dict or not state.get("optimizer") or type(state.get("epoch")) is not int:
        raise ValueError("Resume checkpoint is missing optimizer or epoch state")

    return checkpoint


def run_scientific_training(
    config,
    output_dir,
    *,
    release_path,
    release_sha256,
    fold_index,
    configuration_path=None,
    configuration_sha256=None,
    device="cpu",
    allow_candidate=False,
    resume=False,
):
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("Training must run on the main thread to record SIGTERM interruption")

    run_dir = Path(output_dir).resolve()
    active_run = {"owned": False}

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    previous_sigterm = signal.signal(signal.SIGTERM, terminate)
    try:
        return _run_scientific_training(
            config,
            output_dir,
            release_path=release_path,
            release_sha256=release_sha256,
            fold_index=fold_index,
            configuration_path=configuration_path,
            configuration_sha256=configuration_sha256,
            device=device,
            allow_candidate=allow_candidate,
            resume=resume,
            active_run=active_run,
        )
    except KeyboardInterrupt:
        if active_run["owned"] and not (run_dir / "complete.json").exists():
            last = run_dir / "trainer" / "weights" / "last.pt"
            _status(
                run_dir,
                "interrupted",
                last_checkpoint=_sha256(last) if last.is_file() else None,
            )
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


def _run_scientific_training(
    config,
    output_dir,
    *,
    release_path,
    release_sha256,
    fold_index,
    configuration_path,
    configuration_sha256,
    device="cpu",
    allow_candidate=False,
    resume=False,
    active_run,
):
    _validate_config(config)
    if type(device) is not str or not device.strip():
        raise ValueError("device must be a nonempty string")
    if type(allow_candidate) is not bool or type(resume) is not bool:
        raise ValueError("allow_candidate and resume must be Boolean")

    if (configuration_path is None) != (configuration_sha256 is None):
        raise ValueError("configuration_path and configuration_sha256 must be provided together")
    if configuration_path is not None:
        configuration_path = str(Path(configuration_path).resolve(strict=True))
        if _sha256(configuration_path) != configuration_sha256:
            raise ValueError("Training configuration digest does not match the JSON file")
        if _json_value(configuration_path) != config:
            raise ValueError("Training configuration values disagree with the JSON file")

    checkpoint = Path(config["initial_checkpoint"]).resolve(strict=True)
    if _sha256(checkpoint) != config["initial_checkpoint_sha256"]:
        raise ValueError("Initial checkpoint digest does not match the training configuration")
    fold = read_development_fold(
        release_path,
        expected_release_sha256=release_sha256,
        fold_index=fold_index,
        allow_candidate=allow_candidate,
    )
    dataset_export_path, dataset_export_sha256 = _release_reference_identity(
        fold.release_path, "dataset_export_ref"
    )
    fold_index_path, fold_index_sha256 = _release_reference_identity(
        fold.release_path, "assignments_ref"
    )
    runtime = _runtime()
    run_dir = Path(output_dir).resolve()
    repository_root = Path(__file__).resolve().parents[1]
    release_root = Path(fold.release_path).parent
    if repository_root == run_dir or repository_root in run_dir.parents:
        raise ValueError("Training outputs must stay outside the code repository")
    if release_root == run_dir or release_root in run_dir.parents:
        raise ValueError("Training outputs must stay outside the pinned dataset release")

    if resume:
        resume_checkpoint = _verify_resume(
            run_dir,
            config,
            fold,
            device,
            configuration_path,
            configuration_sha256,
            dataset_export_path,
            dataset_export_sha256,
            fold_index_path,
            fold_index_sha256,
        )
        provenance = _json_value(run_dir / "provenance.json")
        if provenance.get("runtime") != runtime:
            raise ValueError("Resume runtime or code revision differs from the original run")
        _, source_data_path, names = _dataset_names(fold.release_path)
        data_file = run_dir / "fold_data.yaml"
        _verify_fold_files(run_dir, fold, data_file, names, source_data_path)
        active_run["owned"] = True
        start_checkpoint = resume_checkpoint
    else:
        _, source_data_path, names = _dataset_names(fold.release_path)
        run_dir.mkdir(parents=True, exist_ok=False)
        active_run["owned"] = True
        try:
            _status(run_dir, "prepared")
            data_file = _fold_files(run_dir, fold, source_data_path, names)
            resume_checkpoint = None
            start_checkpoint = checkpoint
            provenance = {
                "schema_version": 1,
                "release_path": fold.release_path,
                "release_sha256": fold.release_sha256,
                "fold_index": fold.fold_index,
                "dataset_export_path": dataset_export_path,
                "dataset_export_sha256": dataset_export_sha256,
                "fold_index_path": fold_index_path,
                "fold_index_sha256": fold_index_sha256,
                "initial_checkpoint_path": str(checkpoint),
                "initial_checkpoint_sha256": config["initial_checkpoint_sha256"],
                "checkpoint_source": config["checkpoint_source"],
                "checkpoint_version": config["checkpoint_version"],
                "checkpoint_license": config["checkpoint_license"],
                "architecture": config["architecture"],
                "configuration": config,
                "configuration_path": configuration_path,
                "configuration_sha256": configuration_sha256,
                "device": device,
                "runtime": runtime,
            }
            _write_json(run_dir / "training_config.json", config)
            _write_json(run_dir / "provenance.json", provenance)

            if (
                configuration_path is not None
                and _sha256(configuration_path) != configuration_sha256
            ):
                raise ValueError("Training configuration changed before training")
            if _sha256(checkpoint) != config["initial_checkpoint_sha256"]:
                raise ValueError("Initial checkpoint changed before training")
            if threading.current_thread() is not threading.main_thread():
                raise ValueError(
                    "Training must run on the main thread to record SIGTERM interruption"
                )
            _status(run_dir, "running")
        except Exception as error:
            _status(run_dir, "failed", error=f"{type(error).__name__}: {error}")
            raise

    if resume:
        if threading.current_thread() is not threading.main_thread():
            raise ValueError("Training must run on the main thread to record SIGTERM interruption")
        _status(run_dir, "running")

    try:
        from ultralytics import YOLO

        model = YOLO(str(start_checkpoint))
        expected_classes = (
            names
            if resume
            else {int(key): value for key, value in config["checkpoint_classes"].items()}
        )
        if model.task != "detect" or model.names != expected_classes:
            raise ValueError(
                "Initial checkpoint task or classes disagree with training configuration"
            )

        model_yaml = model.model.yaml
        yaml_file = Path(str(model_yaml.get("yaml_file", ""))).name
        family = config["architecture"].removesuffix("s")
        scale = model_yaml.get("scale")
        if yaml_file not in (f"{config['architecture']}.yaml", f"{family}.yaml"):
            raise ValueError(
                "Initial checkpoint architecture disagrees with training configuration"
            )
        if scale not in (None, "s") and yaml_file == f"{config['architecture']}.yaml":
            raise ValueError("Initial checkpoint scale disagrees with training configuration")
        if scale != "s" and yaml_file == f"{family}.yaml":
            raise ValueError("Initial checkpoint scale disagrees with training configuration")

        if resume:
            results = model.train(resume=True, device=device, verbose=False)
        else:
            results = model.train(
                data=str(data_file),
                epochs=config["epochs"],
                patience=config["patience"],
                batch=config["batch"],
                imgsz=config["imgsz"],
                seed=config["seed"],
                workers=config["workers"],
                optimizer=config["optimizer"],
                lr0=config["lr0"],
                **(_YOLO_AUGMENTATION if config["augment"] else _NO_AUGMENTATION),
                device=device,
                deterministic=True,
                val=True,
                save=True,
                project=str(run_dir),
                name="trainer",
                exist_ok=False,
                plots=False,
                cache=False,
                verbose=False,
            )

        last = run_dir / "trainer" / "weights" / "last.pt"
        best = run_dir / "trainer" / "weights" / "best.pt"
        args_file = run_dir / "trainer" / "args.yaml"
        log_file = run_dir / "trainer" / "results.csv"
        if not all(path.is_file() for path in (last, best, args_file, log_file)):
            raise ValueError("Training must save best.pt, last.pt, args.yaml, and results.csv")
        if _sha256(checkpoint) != config["initial_checkpoint_sha256"]:
            raise ValueError("Initial checkpoint changed during training")

        metrics = getattr(results, "results_dict", {})
        summary = {
            key: float(value)
            for key, value in metrics.items()
            if type(value) in (int, float) and math.isfinite(value)
        }
        completed = {
            "best_checkpoint": {"path": str(best), "sha256": _sha256(best)},
            "last_checkpoint": {"path": str(last), "sha256": _sha256(last)},
            "effective_arguments": {"path": str(args_file), "sha256": _sha256(args_file)},
            "epoch_log": {"path": str(log_file), "sha256": _sha256(log_file)},
            "results": summary,
        }
        _write_json(run_dir / "complete.json", completed)
        _status(run_dir, "completed", last_checkpoint=_sha256(last))

        return str(run_dir)
    except KeyboardInterrupt:
        last = run_dir / "trainer" / "weights" / "last.pt"
        _status(
            run_dir,
            "interrupted",
            last_checkpoint=_sha256(last) if last.is_file() else None,
        )
        raise
    except Exception as error:
        last = run_dir / "trainer" / "weights" / "last.pt"
        _status(
            run_dir,
            "failed",
            error=f"{type(error).__name__}: {error}",
            last_checkpoint=_sha256(last) if last.is_file() else None,
        )
        raise
