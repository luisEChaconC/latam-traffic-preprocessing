#!/usr/bin/env bash
set -euo pipefail

# Local controller: run one action at a time; submit prepares the package automatically.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
transfer="$root/artifacts/ucr-transfer-2026-11-30"
upload="$root/artifacts/ucr-pilot-upload"
results="$root/artifacts/ucr-results"
state="$results/last-submission.txt"
remote_base='~/work/baseline-pilot'
action=${1:-}

write_state() {
    local path=$1 value=$2 temporary
    temporary=$(mktemp "$path.tmp.XXXXXX")
    printf '%s\n' "$value" > "$temporary"
    mv "$temporary" "$path"
}

remote_call() {
    local command argument quoted
    printf -v command 'bash "$HOME/work/baseline-pilot/tools/ucr_pilot_remote.sh"'
    for argument in "$@"; do
        printf -v quoted ' %q' "$argument"
        command+="$quoted"
    done
    ssh ucr.cluster "$command"
}

prepare_package() {
    (cd "$transfer" && sha256sum -c SHA256SUMS)
    release_id=$(cd "$transfer" && sha256sum latam-traffic-preprocessing.tar.gz measurement-100.tar.gz weights/yolov8s.pt | sha256sum | cut -c1-16)

    rm -rf "$upload"
    mkdir -p "$upload/weights"
    cp "$transfer/latam-traffic-preprocessing.tar.gz" "$transfer/measurement-100.tar.gz" "$upload/"
    cp "$transfer/weights/yolov8s.pt" "$upload/weights/"
    cp "$transfer/SHA256SUMS" "$upload/"

    ssh ucr.cluster 'mkdir -p ~/work/baseline-pilot/upload ~/work/baseline-pilot/tools ~/work/baseline-pilot/releases ~/work/baseline-pilot/checkpoints ~/work/baseline-pilot/runs ~/work/baseline-pilot/logs'
    rsync -avP --checksum --delete "$upload/" "ucr.cluster:$remote_base/upload/"
    rsync -avP "$root/scripts/ucr_pilot_remote.sh" "ucr.cluster:$remote_base/tools/"
    remote_call prepare "$release_id"

    mkdir -p "$results"
}

case "$action" in
    prepare)
        prepare_package
        ;;
    submit)
        prepare_package
        run_id="ucr-benchmark-100-$(date +%Y%m%d-%H%M%S-%N)"
        echo "Submitting run $run_id"
        response=$(remote_call submit "$release_id" "$run_id") || {
            echo "Slurm rejected the submission or the connection was interrupted. Check job name $run_id before retrying." >&2
            exit 1
        }
        printf '%s\n' "$response"
        submission=$(printf '%s\n' "$response" | awk -F'|' '/^SUBMITTED\|/ {print $2 " " $3 " " $4}' | tail -n 1)
        read -r job_id submitted_run submitted_release <<< "$submission"
        [[ "$job_id" =~ ^[0-9]+$ && "$submitted_run" == "$run_id" && "$submitted_release" == "$release_id" ]] || {
            echo "Slurm response did not match run $run_id" >&2
            exit 1
        }
        write_state "$state" "$job_id $run_id $release_id"
        ;;
    status|collect)
        [[ -f "$state" ]] || { echo "No saved job. Run submit first or check Slurm by job name." >&2; exit 2; }
        read -r job_id run_id release_id < "$state"
        [[ "$job_id" =~ ^[0-9]+$ && "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && "$release_id" =~ ^[a-f0-9]{16}$ ]] || {
            echo "Saved job record is invalid" >&2
            exit 2
        }
        rsync -avP "$root/scripts/ucr_pilot_remote.sh" "ucr.cluster:$remote_base/tools/"

        if [[ "$action" == status ]]; then
            remote_call status "$job_id" "$run_id"
        else
            remote_call collect "$release_id" "$run_id" "$job_id"
            staging="$results/$run_id.collecting"
            rm -rf "$staging"
            mkdir -p "$staging"
            rsync -avP "ucr.cluster:$remote_base/transfers/$run_id/" "$staging/"
            destination="$results/$run_id"
            rm -rf "$destination"
            mv "$staging" "$destination"
        fi
        ;;
    *)
        echo "Usage: $0 {prepare|submit|status|collect} (run one action at a time)" >&2
        exit 2
        ;;
esac
