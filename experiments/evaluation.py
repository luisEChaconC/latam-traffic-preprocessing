import hashlib
import json
import platform
import subprocess
from contextlib import suppress
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from .contracts import Prediction, RunRecord
from .inference import _write_capture, capture_predictions
from .inputs import (
    digest,
    load_config,
    prepare_run,
    read_json,
    validate_inputs,
    validate_predictions,
)
from .metrics import METRICS_PROTOCOL, Counts, DetectionMetrics


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


def _measurement_context(export):
    benchmark = export.metadata.get("benchmark_repartition")
    if benchmark is None:
        return None
    return {
        "purpose": "throughput_only",
        "quality_metrics_valid": False,
        "repartition": benchmark,
    }


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def read_capture(path, export, config, split):
    payload = read_json(path)
    expected = {
        "schema_version": 1,
        "provisional": True,
        "split": split,
        "export_sha256": export.export_sha256,
        "target_classes": export.classes,
        "configuration": asdict(config),
    }
    measurement = _measurement_context(export)
    if measurement is not None:
        expected["measurement"] = measurement

    for key, value in expected.items():
        if payload.get(key) != _json_value(value):
            raise ValueError(f"Capture {key} disagrees with run: {split}")
    if not isinstance(payload.get("inference"), dict) or not payload["inference"]:
        raise ValueError("Missing inference settings")
    if not isinstance(payload.get("environment"), dict) or not payload["environment"]:
        raise ValueError("Missing inference environment")

    images = {image.image_id: image for image in export.images if image.split == split}
    seen = set()
    predictions = []

    for row in payload["images"]:
        image_id = row["image_id"]
        image = images.get(image_id)

        if image is None or image_id in seen:
            raise ValueError("Capture image membership or identity mismatch")
        if row["width"] != image.width or row["height"] != image.height:
            raise ValueError("Capture dimensions disagree with export")
        rows = [Prediction(**prediction) for prediction in row["predictions"]]

        if len(rows) > config.max_detections:
            raise ValueError("Capture exceeds detection limit")
        if type(row["at_detection_limit"]) is not bool or row["at_detection_limit"] != (
            len(rows) == config.max_detections
        ):
            raise ValueError("Capture detection-limit flag disagrees with counts")
        if any(prediction.image_id != image_id for prediction in rows):
            raise ValueError("Prediction is nested under the wrong image")

        seen.add(image_id)
        predictions.extend(rows)

    if seen != images.keys():
        raise ValueError("Capture does not cover every partition image")

    validate_predictions(predictions, export, config, split)

    return payload, tuple(predictions)


def _freeze(config, export, capture, predictions, capture_path):
    metrics = DetectionMetrics(export, config, predictions, "val")
    measurement = _measurement_context(export)
    protocol = {
        "schema_version": 1,
        "provisional": True,
        "configuration": asdict(config),
        "export_sha256": export.export_sha256,
        "target_classes": export.classes,
        "metrics_protocol": METRICS_PROTOCOL,
        "inference": capture["inference"],
        "environment": capture["environment"],
        "thresholds": metrics.select_thresholds(),
        "calibration_split": "val",
        "calibration_image_ids": sorted(
            image.image_id for image in export.images if image.split == "val"
        ),
        "calibration_capture_sha256": digest(capture_path),
        "explanations": "not_requested_A5_pending",
        "limitations": [
            "Provisional positive-only partitions; no regional independence claim.",
            "Motorcycle boxes should include riders; export compliance is unverified.",
            "Source annotations and checkpoint provenance require operational review.",
        ],
    }
    if measurement is not None:
        protocol["measurement"] = measurement
    return protocol


def _evaluate(config, export, predictions, split, thresholds):
    metrics = DetectionMetrics(export, config, predictions, split)
    operating = metrics.operating_point(thresholds)
    total_images = sum(operating.counts_by_image.values(), Counts(0, 0, 0))
    total_classes = sum(operating.counts_by_class.values(), Counts(0, 0, 0))

    if total_images != total_classes or (
        operating.micro_counts is not None and total_classes != operating.micro_counts
    ):
        raise ValueError("Per-image and class aggregates do not reconcile")

    errors = []

    for match in operating.matches:
        if match.prediction_id is None or match.box_index is None:
            errors.append(
                {
                    "split": split,
                    "kind": "fn" if match.prediction_id is None else "fp",
                    **asdict(match),
                }
            )

    for prediction in predictions:
        if prediction.target_class_id is None:
            errors.append(
                {
                    "split": split,
                    "kind": "unsupported_prediction",
                    "image_id": prediction.image_id,
                    "prediction_id": prediction.prediction_id,
                    "source_class_id": prediction.source_class_id,
                }
            )

    summary = {
        "schema_version": 1,
        "provisional": True,
        "split": split,
        "operating_point": asdict(operating),
        "average_precision": asdict(metrics.average_precision()),
        "unsupported_prediction_ids": metrics.unsupported_prediction_ids,
        "unavailable_threshold_class_ids": sorted(set(export.classes) - thresholds.keys()),
    }
    measurement = _measurement_context(export)
    if measurement is not None:
        summary["measurement"] = measurement
    matches = summary["operating_point"].pop("matches")

    curves = {key: [asdict(point) for point in points] for key, points in metrics.curves().items()}

    return summary, matches, curves, errors


def _results(config, export, root, protocol):
    thresholds = {int(key): value for key, value in protocol["thresholds"].items()}
    outputs = {}
    errors = []
    measurement = _measurement_context(export)
    if measurement is not None:
        outputs["measurement.json"] = measurement

    for split in ("val", "test"):
        capture, predictions = read_capture(
            root / split / "predictions.json", export, config, split
        )

        if capture["inference"] != protocol["inference"]:
            raise ValueError("Inference settings changed after protocol freeze")
        if capture["environment"] != protocol["environment"]:
            raise ValueError("Inference environment changed after protocol freeze")

        summary, matches, curves, split_errors = _evaluate(
            config, export, predictions, split, thresholds
        )
        outputs[f"{split}/metrics.json"] = summary
        outputs[f"{split}/matches.json"] = matches
        outputs[f"{split}/curves.json"] = (
            {"measurement": measurement, "curves": curves}
            if measurement is not None
            else curves
        )
        errors.extend(
            {**error, "measurement": measurement} if measurement is not None else error
            for error in split_errors
        )

    outputs["errors.json"] = errors

    return outputs


def _verify_outputs(root, config, export):
    protocol = read_json(root / "frozen_protocol.json")
    capture_path = root / "val/predictions.json"
    capture, predictions = read_capture(capture_path, export, config, "val")
    expected = _freeze(config, export, capture, predictions, capture_path)

    if protocol != _json_value(expected):
        raise ValueError("Frozen protocol differs from validation-only calibration")
    for name, value in _results(config, export, root, protocol).items():
        if read_json(root / name) != _json_value(value):
            raise ValueError(f"Saved evaluation disagrees with recomputation: {name}")

    names = ["configuration.json", "provenance.json", "frozen_protocol.json", "errors.json"]
    if _measurement_context(export) is not None:
        names.append("measurement.json")
    names += [
        f"{split}/{name}.json"
        for split in ("val", "test")
        for name in ("predictions", "metrics", "matches", "curves")
    ]

    verification = {
        "schema_version": 1,
        "provisional": True,
        "verified": True,
        "checks": [
            "capture_coverage_and_validity",
            "validation_only_calibration",
            "frozen_inference_settings",
            "aggregate_reconciliation",
            "metrics_matches_curves_errors_recomputed",
        ],
        "artifacts": {name: digest(root / name) for name in names},
    }
    measurement = _measurement_context(export)
    if measurement is not None:
        verification["measurement"] = measurement
    return verification


def verify_run(directory):
    root = Path(directory)
    config = load_config(root / "configuration.json")
    export = validate_inputs(config)
    provenance = read_json(root / "provenance.json")
    record_values = dict(provenance)
    record_values["configuration"] = asdict(config)
    record = RunRecord(**record_values)

    if record.status != "completed" or provenance["configuration"] != _json_value(asdict(config)):
        raise ValueError("Run provenance is not completed or configuration disagrees")
    if record.export_sha256 != export.export_sha256:
        raise ValueError("Run provenance export digest disagrees")
    verification = _verify_outputs(root, config, export)

    if read_json(root / "verification.json") != verification:
        raise ValueError("Verification record disagrees with current artifacts")
    expected = {
        "schema_version": 1,
        "provisional": True,
        "run_id": record.run_id,
        "status": "completed",
        "verification_sha256": digest(root / "verification.json"),
    }
    measurement = _measurement_context(export)
    if measurement is not None:
        expected["measurement"] = measurement

    if read_json(root / "complete.json") != expected:
        raise ValueError("Completion marker disagrees with verified run")

    return verification


def code_identity():
    root = Path(__file__).resolve().parent.parent
    if (root / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        changes = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=root)
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=root, text=True
        ).split("\0")
        identity = hashlib.sha256(changes)

        for name in sorted(untracked):
            path = root / name
            if path.suffix in {".py", ".sh"} or name == "pyproject.toml":
                identity.update(name.encode())
                identity.update(path.read_bytes())

        return f"{commit}:dirty:{identity.hexdigest()}" if changes or any(untracked) else commit

    files = sorted((root / "experiments").rglob("*.py"))
    files.extend(sorted((root / "preprocessing").rglob("*.py")))
    files.extend(
        (
            root / "pyproject.toml",
            root / "scripts/run_baseline_ucr.sh",
            root / "scripts/ucr_pilot_remote.sh",
        )
    )
    identity = hashlib.sha256()

    for path in sorted(files):
        if path.is_file():
            identity.update(path.relative_to(root).as_posix().encode())
            identity.update(b"\0")
            identity.update(path.read_bytes())
            identity.update(b"\0")

    return f"sha256:{identity.hexdigest()}"


def run_baseline(config, directory, *, device, code_ref=None):
    root = Path(directory)
    record, export = prepare_run(
        config,
        root.name,
        code_identity() if code_ref is None else code_ref,
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    )
    measurement = _measurement_context(export)
    if measurement is not None:
        record = replace(
            record,
            environment={**record.environment, "benchmark_purpose": measurement["purpose"]},
        )
    record = replace(record, status="running", started_at_utc=datetime.now(UTC).isoformat())
    root.mkdir(parents=False, exist_ok=False)

    try:
        _write(root / "configuration.json", asdict(config))
        _write(root / "provenance.json", asdict(record))
        (root / "val").mkdir()
        (root / "test").mkdir()
        capture_path = root / "val/predictions.json"
        capture_predictions(config, "val", capture_path, device=device)
        capture, predictions = read_capture(capture_path, export, config, "val")
        protocol = _freeze(config, export, capture, predictions, capture_path)
        _write(root / "frozen_protocol.json", protocol)

        # Test inference starts only after the validation protocol is saved.
        capture_predictions(config, "test", root / "test/predictions.json", device=device)
        protocol = read_json(root / "frozen_protocol.json")

        for name, value in _results(config, export, root, protocol).items():
            _write(root / name, value)

        record = replace(record, status="completed", finished_at_utc=datetime.now(UTC).isoformat())
        (root / "provenance.json").unlink()
        _write(root / "provenance.json", asdict(record))
        _write(root / "verification.json", _verify_outputs(root, config, export))
        complete = {
            "schema_version": 1,
            "provisional": True,
            "run_id": record.run_id,
            "status": "completed",
            "verification_sha256": digest(root / "verification.json"),
        }
        if measurement is not None:
            complete["measurement"] = measurement
        _write_capture(root / "complete.json", complete)
    except BaseException:
        with suppress(OSError):
            (root / "complete.json").unlink(missing_ok=True)
            (root / "provenance.json").unlink(missing_ok=True)
            failed = replace(record, status="failed", finished_at_utc=datetime.now(UTC).isoformat())
            _write(root / "provenance.json", asdict(failed))
        raise

    return root
