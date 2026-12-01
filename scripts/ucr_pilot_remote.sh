#!/usr/bin/env bash
set -euo pipefail

# Remote controller: prepare, submit/query Slurm, and verify/redact output before transfer.
action=${1:-}
first_arg=${2:-}
second_arg=${3:-}
third_arg=${4:-}
base="$HOME/work/baseline-pilot"
upload="$base/upload"
venv="$base/envs/latam-py311"
partition=gpu-mig
qos=curso-gpu-long
cpus=2
memory=8G
time_limit=00:15:00
gpu_gres=gpu:a100_1g.10gb:1

valid_release() { [[ "$1" =~ ^[a-f0-9]{16}$ ]]; }
valid_job() { [[ "$1" =~ ^[0-9]+$ ]]; }
valid_run() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; }
redact_stream() {
    if [[ -z "${USER:-}" ]]; then
        cat
    else
        python3 -c 'import sys; u=sys.argv[1].encode(); b=sys.stdin.buffer.read(); sys.stdout.buffer.write(b.replace(u, b"[REDACTED_USER]"))' "$USER"
    fi
}
# Filter diagnostics on the cluster before SSH can send them to the local terminal.
exec 2> >(redact_stream >&2)

set_release_paths() {
    release="$base/releases/$release_id"
    repo="$release/repo"
    config="$release/measurement-100/configuration.json"
}

require_release() {
    [[ -f "$release/RELEASE_ID" && "$(cat "$release/RELEASE_ID")" == "$release_id" \
        && -f "$config" && -x "$venv/bin/python" ]] || {
        echo "Release or prepared Python environment is missing; run ucr_pilot.sh prepare first" >&2
        exit 2
    }
}

prepare_release() {
    valid_release "$release_id" || { echo "Invalid release ID" >&2; exit 2; }
    set_release_paths
    (cd "$upload" && sha256sum -c SHA256SUMS)
    expected=$(cd "$upload" && sha256sum latam-traffic-preprocessing.tar.gz measurement-100.tar.gz weights/yolov8s.pt | sha256sum | cut -c1-16)
    [[ "$release_id" == "$expected" ]] || { echo "Package hash does not match release ID" >&2; exit 1; }

    if [[ -f "$release/RELEASE_ID" && "$(cat "$release/RELEASE_ID")" == "$release_id" ]]; then
        echo "Release already prepared: $release_id"
        rm -rf "$upload"
        return
    fi

    checkpoint_hash=$(sha256sum "$upload/weights/yolov8s.pt" | cut -d ' ' -f 1)
    mkdir -p "$base/checkpoints"
    checkpoint="$base/checkpoints/$checkpoint_hash.pt"
    if [[ ! -f "$checkpoint" ]]; then
        temporary="$checkpoint.tmp.$$"
        cp "$upload/weights/yolov8s.pt" "$temporary"
        [[ "$(sha256sum "$temporary" | cut -d ' ' -f 1)" == "$checkpoint_hash" ]] || {
            rm -f "$temporary"
            echo "Checkpoint copy hash mismatch" >&2
            exit 1
        }
        mv "$temporary" "$checkpoint"
    fi
    [[ "$(sha256sum "$checkpoint" | cut -d ' ' -f 1)" == "$checkpoint_hash" ]] || {
        echo "Checkpoint hash mismatch" >&2
        exit 1
    }

    chmod a-w "$checkpoint"
    rm -rf "$release"
    mkdir -p "$release/repo"
    tar -xzf "$upload/latam-traffic-preprocessing.tar.gz" -C "$release/repo"
    tar -xzf "$upload/measurement-100.tar.gz" -C "$release"
    mkdir -p "$release/weights"
    ln -s "$checkpoint" "$release/weights/yolov8s.pt"
    printf '%s\n' "$release_id" > "$release/RELEASE_ID"
    chmod -R a-w "$release"
    rm -rf "$upload"
    echo "Prepared release $release_id"
}

validate_inputs() {
    require_release
    cd "$repo"
    "$venv/bin/python" - <<'PY'
import sys
import torch
import torchvision
import ultralytics
import yaml
import PIL
import cv2
import numpy

if sys.version_info < (3, 11):
    raise SystemExit(f"Python 3.11 or newer is required, found {sys.version}")
if ultralytics.__version__ != "8.4.220":
    raise SystemExit(f"Expected Ultralytics 8.4.220, found {ultralytics.__version__}")
print(f"Python {sys.version.split()[0]}")
print(f"PyTorch {torch.__version__} / CUDA build {torch.version.cuda}")
print(f"Torchvision {torchvision.__version__}")
print(f"Ultralytics {ultralytics.__version__}")
PY
    "$venv/bin/python" -m experiments.cli validate --config "$config"
}

case "$action" in
    prepare)
        release_id=$first_arg
        prepare_release
        ;;
    submit)
        release_id=$first_arg
        run_id=$second_arg
        valid_release "$release_id" && valid_run "$run_id" || { echo "Invalid release or run ID" >&2; exit 2; }
        set_release_paths
        validate_inputs
        mkdir -p "$base/runs" "$base/logs"
        response=$(sbatch --parsable \
            --job-name="$run_id" --partition="$partition" --qos="$qos" \
            --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$memory" \
            --time="$time_limit" --gres="$gpu_gres" --output="$base/logs/slurm-%j.out" \
            "$repo/scripts/run_baseline_ucr.sh" "$config" "$base/runs/$run_id" "$venv")
        job_id=${response%%;*}
        valid_job "$job_id" || { echo "Unexpected sbatch response: $response" >&2; exit 1; }
        printf 'SUBMITTED|%s|%s|%s\n' "$job_id" "$run_id" "$release_id"
        ;;
    status)
        job_id=$first_arg
        run_id=$second_arg
        valid_job "$job_id" && valid_run "$run_id" || { echo "Invalid job or run ID" >&2; exit 2; }
        queue_output=$(squeue -j "$job_id" 2>&1) || queue_output+=$'\nWarning: squeue could not query this job'
        accounting_status=0
        accounting_output=$(sacct -j "$job_id" --format=JobID,JobName,Partition,State,ExitCode,Elapsed,Start,End,NodeList,WorkDir 2>&1) || {
            accounting_status=$?
            accounting_output+=$'\nWarning: sacct failed; showing available log and telemetry'
        }
        log="$base/logs/slurm-$job_id.out"
        log_output=
        [[ ! -f "$log" ]] || log_output=$(tail -n 80 "$log" 2>&1)
        telemetry="$base/runs/$run_id/execution.json"
        [[ -f "$telemetry" ]] || telemetry="$base/runs/$run_id.execution.json"
        telemetry_output=
        [[ ! -f "$telemetry" ]] || telemetry_output=$(cat "$telemetry" 2>&1)
        printf '%s\n%s\n%s\n%s\n' "$queue_output" "$accounting_output" "$log_output" "$telemetry_output" | redact_stream
        exit "$accounting_status"
        ;;
    collect)
        release_id=$first_arg
        run_id=$second_arg
        job_id=$third_arg
        valid_release "$release_id" && valid_run "$run_id" || { echo "Invalid release or run ID" >&2; exit 2; }
        valid_job "$job_id" || { echo "Invalid job ID" >&2; exit 2; }
        set_release_paths
        require_release
        run_dir="$base/runs/$run_id"
        log="$base/logs/slurm-$job_id.out"
        cd "$repo"
        verify_output=$("$venv/bin/python" -m experiments.cli verify --run "$run_dir" 2>&1) || {
            printf '%s\n' "$verify_output" | redact_stream >&2
            exit 1
        }
        printf '%s\n' "$verify_output" | redact_stream
        validation_output=$("$venv/bin/python" - "$run_dir" "$run_id" "$job_id" 2>&1 <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

run_dir, run_id, job_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
read = lambda name: json.loads((run_dir / name).read_text(encoding="utf-8"))
execution, complete = read("execution.json"), read("complete.json")
verification, provenance = read("verification.json"), read("provenance.json")
complete_hash = hashlib.sha256((run_dir / "complete.json").read_bytes()).hexdigest()
verification_hash = hashlib.sha256((run_dir / "verification.json").read_bytes()).hexdigest()

if execution.get("status") != "completed" or execution.get("exit_status") != 0:
    raise SystemExit("Execution telemetry does not report success")
if execution.get("benchmark_purpose") != "throughput_only":
    raise SystemExit("Execution telemetry has the wrong measurement purpose")
if execution.get("throughput_basis") != "end_to_end_evaluation_images_per_second":
    raise SystemExit("Execution telemetry has the wrong throughput basis")
if execution.get("slurm", {}).get("job_id") != job_id:
    raise SystemExit("Execution telemetry job ID disagrees with submission")
if execution.get("evaluation_image_count") != 100 or execution.get("evaluation_image_cap") != 100:
    raise SystemExit("Execution telemetry does not confirm the exact 100-image cap")
elapsed, throughput = execution.get("evaluation_elapsed_seconds"), execution.get("throughput_images_per_second")
if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
    raise SystemExit("Execution telemetry has invalid evaluation duration")
if not isinstance(throughput, (int, float)) or not math.isclose(throughput, 100 / elapsed, rel_tol=1e-9):
    raise SystemExit("Execution throughput disagrees with count and duration")
if execution.get("end_to_end_evaluation_images_per_second") != throughput:
    raise SystemExit("Named end-to-end throughput disagrees with telemetry")
if execution.get("run_complete_sha256") != complete_hash:
    raise SystemExit("Execution telemetry completion hash disagrees")
if complete.get("run_id") != run_id or complete.get("status") != "completed":
    raise SystemExit("Completion marker disagrees with requested run")
if complete.get("verification_sha256") != verification_hash:
    raise SystemExit("Completion marker verification hash disagrees")
if provenance.get("run_id") != run_id or provenance.get("status") != "completed":
    raise SystemExit("Run provenance disagrees with requested run")
if verification.get("verified") is not True:
    raise SystemExit("Verification artifact does not confirm a verified run")
print(json.dumps({"run_id": run_id, "job_id": job_id, "status": "completed", "verified": True}))
PY
        ) || {
            printf '%s\n' "$validation_output" | redact_stream >&2
            exit 1
        }
        printf '%s\n' "$validation_output" | redact_stream

        if [[ -z "${USER:-}" ]]; then
            echo "Cannot sanitize output: cluster username is unavailable" >&2
            exit 1
        fi
        [[ -f "$log" ]] || { echo "Slurm log is missing; refusing to collect an incomplete output" >&2; exit 1; }
        transfer_root="$base/transfers"
        staging="$transfer_root/$run_id.collecting"
        mkdir -p "$transfer_root"
        rm -rf "$staging"
        mkdir -p "$staging"
        cp -a "$run_dir/." "$staging/"
        cp "$log" "$staging/"
        sanitize_summary=$("$venv/bin/python" - "$staging" "$USER" "slurm-$job_id.out" 2>&1 <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
username = sys.argv[2]
token = "[REDACTED_USER]"
token_bytes = username.encode("utf-8")
token_text = token_bytes.decode("utf-8")
log_name = sys.argv[3]
if not token_bytes or token_text == token:
    raise SystemExit("Invalid cluster username for redaction")

def read_json(name):
    return json.loads((root / name).read_text(encoding="utf-8"))

def write_json(name, value):
    (root / name).write_text(json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

verification_path = root / "verification.json"
complete_path = root / "complete.json"
source_verification_sha256 = sha256(verification_path)
source_complete_sha256 = sha256(complete_path)
redactions = 0

# Redact any username in copied file or directory names, deepest paths first.
for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
    if path.is_symlink():
        raise SystemExit(f"Unexpected symbolic link in run output: {path.name}")
    if token_text in path.name:
        redactions += path.name.count(token_text)
        path.rename(path.with_name(path.name.replace(token_text, token)))

# Redact bytes in every copied output, including JSON, logs, and any binary file.
for path in root.rglob("*"):
    if not path.is_file():
        continue
    contents = path.read_bytes()
    count = contents.count(token_bytes)
    if count:
        path.write_bytes(contents.replace(token_bytes, token.encode("utf-8")))
        redactions += count

verification = read_json("verification.json")
artifact_hashes = {}
for name in verification.get("artifacts", {}):
    clean_name = name.replace(token_text, token)
    artifact = root / clean_name
    if not artifact.is_file():
        raise SystemExit(f"Verified artifact is missing after redaction: {clean_name}")
    artifact_hashes[clean_name] = sha256(artifact)
verification["artifacts"] = artifact_hashes
sanitization = {
    "applied_on_cluster_before_transfer": True,
    "redacted_occurrences": redactions,
    "replacement": token,
    "source_run_verified_before_redaction": True,
    "verification_scope": "original remote artifacts before redaction",
    "source_verification_sha256": source_verification_sha256,
    "source_complete_sha256": source_complete_sha256,
}
verification["transfer_sanitization"] = sanitization
write_json("verification.json", verification)

complete = read_json("complete.json")
complete["verification_sha256"] = sha256(verification_path)
complete["transfer_sanitization"] = sanitization
write_json("complete.json", complete)

execution = read_json("execution.json")
execution["run_complete_sha256"] = sha256(complete_path)
output_bytes = sum(
    path.stat().st_size for path in root.rglob("*")
    if path.is_file() and path.name not in ("execution.json", log_name)
)
execution["run_output_bytes_before_execution_record"] = output_bytes
while True:
    serialized = json.dumps(execution, allow_nan=False, indent=2, sort_keys=True) + "\n"
    total = output_bytes + len(serialized.encode("utf-8"))
    if execution.get("run_output_bytes_including_execution_record") == total:
        break
    execution["run_output_bytes_including_execution_record"] = total
write_json("execution.json", execution)

# Confirm no username remains, then write hashes for the sanitized files.
files = {}
for path in root.rglob("*"):
    if token_text in path.name:
        raise SystemExit("A username remains in an output file name")
    if path.is_file():
        contents = path.read_bytes()
        if token_bytes in contents:
            raise SystemExit(f"A username remains in output file: {path.name}")
        files[path.relative_to(root).as_posix()] = hashlib.sha256(contents).hexdigest()

manifest = {
    "schema_version": 1,
    "status": "sanitized",
    "note": "Verification applies to the source run before redaction; file hashes here cover this redacted copy.",
    **sanitization,
    "files": files,
}
write_json("SANITIZATION.json", manifest)
if token_bytes in (root / "SANITIZATION.json").read_bytes():
    raise SystemExit("Cluster username remains in the sanitization manifest")
print(json.dumps({"status": "sanitized", "redacted_occurrences": redactions}))
PY
        ) || {
            printf '%s\n' "$sanitize_summary" | redact_stream >&2
            exit 1
        }
        printf '%s\n' "$sanitize_summary" | redact_stream
        destination="$transfer_root/$run_id"
        rm -rf "$destination"
        mv "$staging" "$destination"
        echo "Sanitized run $run_id is ready for transfer"
        ;;
    *)
        echo "Usage: ucr_pilot_remote.sh {prepare RELEASE|submit RELEASE RUN_ID|status JOB_ID RUN_ID|collect RELEASE RUN_ID JOB_ID}" >&2
        exit 2
        ;;
esac
