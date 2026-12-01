#!/usr/bin/env bash
set -euo pipefail

# Slurm entry point: validate the run, check CUDA inside the allocation, then measure once.
if [[ $# -ne 3 ]]; then
    echo "Usage: sbatch [resource options] $0 CONFIG.json ABSOLUTE_RUN_DIR VENV_DIR" >&2
    exit 2
fi

config=$1
run_dir=$2
venv_dir=$3
evaluation_image_cap=100
repo_root=${SLURM_SUBMIT_DIR:-}

if [[ -z "$repo_root" || ! -f "$repo_root/pyproject.toml" \
    || ! -f "$repo_root/experiments/cli.py" || ! -f "$repo_root/scripts/run_baseline_ucr.sh" ]]; then
    echo "Submit this script from the preprocessing repository root" >&2
    exit 2
fi

repo_root=$(cd "$repo_root" && pwd -P)

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this entry point with sbatch; it must run inside a Slurm allocation" >&2
    exit 2
fi

if [[ ! "$config" = /* || ! "$run_dir" = /* || ! "$venv_dir" = /* ]]; then
    echo "Configuration, run directory, and environment paths must be absolute" >&2
    exit 2
fi

if [[ -e "$run_dir" || -L "$run_dir" \
    || -e "${run_dir}.execution.json" || -L "${run_dir}.execution.json" ]]; then
    echo "Run output or telemetry path already exists" >&2
    exit 2
fi

if [[ ! -d "$(dirname "$run_dir")" ]]; then
    echo "Run output parent directory must already exist" >&2
    exit 2
fi

# Keep one exit handler so early failures and completed runs use the same telemetry format.
start_ns=$(date +%s%N)
evaluation_start_ns=0
evaluation_end_ns=0

finalize() {
    exit_status=$?
    trap - EXIT
    end_ns=$(date +%s%N)
    elapsed_ns=$((end_ns - start_ns))

    telemetry_root=$run_dir
    if [[ ! -d "$run_dir" ]]; then
        telemetry_root=$(dirname "$run_dir")
    fi

    SLURM_BASELINE_RUN_DIR="$run_dir" \
        SLURM_BASELINE_TELEMETRY_ROOT="$telemetry_root" \
        SLURM_BASELINE_ELAPSED_NS="$elapsed_ns" \
        SLURM_BASELINE_EXIT_STATUS="$exit_status" \
        SLURM_BASELINE_IMAGE_CAP="$evaluation_image_cap" \
        SLURM_BASELINE_END_NS="$end_ns" \
        SLURM_BASELINE_EVALUATION_START_NS="$evaluation_start_ns" \
        SLURM_BASELINE_EVALUATION_END_NS="$evaluation_end_ns" \
        python3 - <<'PY' || exit_status=1
import hashlib
import json
import os
from pathlib import Path

run_root = Path(os.environ["SLURM_BASELINE_RUN_DIR"])
telemetry_root = Path(os.environ["SLURM_BASELINE_TELEMETRY_ROOT"])
run_exists = run_root.is_dir()

fields = {
    "job_id": "SLURM_JOB_ID",
    "job_name": "SLURM_JOB_NAME",
    "node_list": "SLURM_JOB_NODELIST",
    "partition": "SLURM_JOB_PARTITION",
    "qos": "SLURM_JOB_QOS",
    "cpus_per_task": "SLURM_CPUS_PER_TASK",
    "memory_per_node_request": "SLURM_MEM_PER_NODE",
    "gpu_request": "SLURM_JOB_GRES",
    "visible_devices": "CUDA_VISIBLE_DEVICES",
}
image_count = 0
output_bytes = 0
complete_sha256 = None
allocated_peaks = []
reserved_peaks = []
device_uuids = set()
device_names = set()
device_memory = set()

if run_exists:
    for split in ("val", "test"):
        capture = run_root / split / "predictions.json"
        if capture.is_file():
            payload = json.loads(capture.read_text(encoding="utf-8"))
            image_count += len(payload["images"])
            resources = payload.get("resource_usage", {})
            if resources.get("cuda_peak_memory_allocated_bytes") is not None:
                allocated_peaks.append(resources["cuda_peak_memory_allocated_bytes"])
            if resources.get("cuda_peak_memory_reserved_bytes") is not None:
                reserved_peaks.append(resources["cuda_peak_memory_reserved_bytes"])
            environment = payload.get("environment", {})
            if environment.get("device_uuid"):
                device_uuids.add(environment["device_uuid"])
            if environment.get("device_name"):
                device_names.add(environment["device_name"])
            if environment.get("device_memory_bytes") is not None:
                device_memory.add(environment["device_memory_bytes"])

    output_bytes = sum(path.stat().st_size for path in run_root.rglob("*") if path.is_file())
    complete = run_root / "complete.json"
    if complete.is_file():
        complete_sha256 = hashlib.sha256(complete.read_bytes()).hexdigest()

elapsed_seconds = int(os.environ["SLURM_BASELINE_ELAPSED_NS"]) / 1_000_000_000
evaluation_start_ns = int(os.environ["SLURM_BASELINE_EVALUATION_START_NS"])
evaluation_end_ns = int(os.environ["SLURM_BASELINE_EVALUATION_END_NS"])
evaluation_elapsed_ns = (
    evaluation_end_ns if evaluation_end_ns else int(os.environ["SLURM_BASELINE_END_NS"])
) - evaluation_start_ns if evaluation_start_ns else 0
evaluation_elapsed_seconds = max(0, evaluation_elapsed_ns) / 1_000_000_000
record = {
    "schema_version": 1,
    "status": "completed" if os.environ["SLURM_BASELINE_EXIT_STATUS"] == "0" else "failed",
    "exit_status": int(os.environ["SLURM_BASELINE_EXIT_STATUS"]),
    "benchmark_purpose": "throughput_only",
    "throughput_basis": "end_to_end_evaluation_images_per_second",
    "run_complete_sha256": complete_sha256,
    "elapsed_seconds": elapsed_seconds,
    "evaluation_elapsed_seconds": evaluation_elapsed_seconds,
    "evaluation_image_count": image_count,
    "evaluation_image_cap": int(os.environ["SLURM_BASELINE_IMAGE_CAP"]),
    "throughput_images_per_second": (
        image_count / evaluation_elapsed_seconds
        if os.environ["SLURM_BASELINE_EXIT_STATUS"] == "0" and evaluation_elapsed_seconds > 0
        else None
    ),
    "run_output_bytes_before_execution_record": output_bytes,
    "cuda_peak_memory_allocated_bytes": max(allocated_peaks, default=None),
    "cuda_peak_memory_reserved_bytes": max(reserved_peaks, default=None),
    "cuda_device_uuids": sorted(device_uuids),
    "cuda_device_names": sorted(device_names),
    "cuda_device_memory_bytes": sorted(device_memory),
    "slurm": {key: os.environ.get(value) for key, value in fields.items()},
}
record["end_to_end_evaluation_images_per_second"] = record["throughput_images_per_second"]

telemetry_root.mkdir(parents=False, exist_ok=True)
metadata_path = telemetry_root / "execution.json" if run_exists else (
    telemetry_root / f"{run_root.name}.execution.json"
)
serialized = ""
while True:
    serialized = json.dumps(record, allow_nan=False, indent=2, sort_keys=True) + "\n"
    total = output_bytes + len(serialized.encode("utf-8"))
    if record.get("run_output_bytes_including_execution_record") == total:
        break
    record["run_output_bytes_including_execution_record"] = total

with metadata_path.open("x", encoding="utf-8") as stream:
    stream.write(serialized)
PY

    exit "$exit_status"
}

trap finalize EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# Validate the 100-image input and the allocated GPU before starting inference.
if [[ ! -x "$venv_dir/bin/python" ]]; then
    echo "Installed experiment environment is missing" >&2
    exit 2
fi

if [[ ! -f "$config" ]]; then
    echo "Configuration is missing" >&2
    exit 2
fi

if [[ ! "${SLURM_CPUS_PER_TASK:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo "SLURM_CPUS_PER_TASK must be set by the explicit Slurm request" >&2
    exit 2
fi

for command in nvidia-smi srun; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required command is unavailable in the allocation: $command" >&2
        exit 2
    fi
done

cd "$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export LATAM_EXPERIMENT_TRACEBACK=1

SLURM_BASELINE_IMAGE_CAP="$evaluation_image_cap" "$venv_dir/bin/python" - "$config" <<'PY'
import os
import sys

from experiments.inputs import load_config, validate_inputs

config = load_config(sys.argv[1])
export = validate_inputs(config)
count = sum(image.split in ("val", "test") for image in export.images)
limit = int(os.environ["SLURM_BASELINE_IMAGE_CAP"])
if count != limit or limit != 100:
    raise SystemExit(f"Expected exactly 100 evaluation images, found {count}")

print(f"Bounded evaluation images: {count} / {limit}")
PY

nvidia-smi -L
"$venv_dir/bin/python" - <<'PY'
import torch
import ultralytics

if ultralytics.__version__ != "8.4.220":
    raise SystemExit(f"Expected Ultralytics 8.4.220, found {ultralytics.__version__}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit("A CUDA device is not available inside this allocation")

torch.cuda.init()
print(f"Python CUDA runtime: {torch.version.cuda}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print(f"CUDA device memory bytes: {torch.cuda.get_device_properties(0).total_memory}")
PY

# Measure the evaluation command end to end and verify its saved artifacts.
evaluation_start_ns=$(date +%s%N)
srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    "$venv_dir/bin/python" -m experiments.cli run \
    --config "$config" --output "$run_dir" --device cuda:0
evaluation_end_ns=$(date +%s%N)
"$venv_dir/bin/python" -m experiments.cli verify --run "$run_dir"
