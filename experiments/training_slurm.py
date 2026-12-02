import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath

from preprocessing.slurm import prepare_slurm_job, request_from_dict


def _remote_path(value, name):
    if not isinstance(value, str) or not value or any(char in value for char in "\x00\r\n"):
        raise ValueError(f"{name} must be an absolute cluster path")

    path = PurePosixPath(value)
    if value.startswith("//") or not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError(f"{name} must be an absolute cluster path without parent traversal")

    return value


def prepare_training_slurm_job(request_path, package_dir):
    request_bytes = Path(request_path).read_bytes()
    request = json.loads(request_bytes)
    if not isinstance(request, dict) or set(request) != {"training", "job"}:
        raise ValueError("Training package request must contain training and job objects")

    training = request["training"]
    fields = {"config", "release", "release_sha256", "fold_index", "device"}
    if not isinstance(training, dict) or set(training) != fields:
        raise ValueError("Training request has missing or unexpected fields")

    config = _remote_path(training["config"], "training.config")
    release = _remote_path(training["release"], "training.release")
    release_sha256 = training["release_sha256"]
    if not isinstance(release_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", release_sha256):
        raise ValueError("training.release_sha256 must be a lowercase SHA-256 digest")
    fold_index = training["fold_index"]
    if type(fold_index) is not int or fold_index < 0:
        raise ValueError("training.fold_index must be a nonnegative integer")
    device = training["device"]
    if not isinstance(device, str) or not device.strip():
        raise ValueError("training.device must be a nonempty string")
    if device != "cpu" and not (
        re.fullmatch(r"cuda(?::[0-9]+)?", device)
        or re.fullmatch(r"[0-9]+(?:,[0-9]+)*", device)
    ):
        raise ValueError("training.device must be cpu or an explicit CUDA device")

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
        raise ValueError("Training Slurm request is missing required job fields")
    working_directory = _remote_path(job["working_directory"], "job.working_directory")
    remote_package = _remote_path(job["remote_package"], "job.remote_package")
    if PurePosixPath(remote_package).is_relative_to(PurePosixPath(working_directory)):
        raise ValueError("job.remote_package must be outside the code working directory")
    if PurePosixPath(remote_package).is_relative_to(PurePosixPath(release).parent):
        raise ValueError("job.remote_package must be outside the pinned release directory")

    environment = job["python_environment"]
    environment_fields = {
        "venv",
        "wheelhouse",
        "pip_zipapp",
        "base_requirements",
        "requirements",
    }
    if (
        not isinstance(environment, dict)
        or set(environment) != environment_fields
        or any(not isinstance(value, str) or not value for value in environment.values())
    ):
        raise ValueError("Training jobs require the shared CUDA Python environment")
    artifact_root = PurePosixPath(environment.get("base_requirements", "")).parent
    if (
        PurePosixPath(environment.get("wheelhouse", "")) != artifact_root / "wheelhouse"
        or PurePosixPath(environment.get("pip_zipapp", "")) != artifact_root / "pip.pyz"
        or PurePosixPath(environment.get("base_requirements", "")).name != "cuda-base.txt"
    ):
        raise ValueError(
            "Training environment paths must match bootstrap_cluster's CUDA profile layout"
        )
    if not isinstance(job["resources"], dict):
        raise ValueError("job.resources must be an object")

    device_uses_gpu = device != "cpu"
    resources = job["resources"]
    gpu_count = resources.get("gpu_count")
    gpu_type = resources.get("gpu_type")
    if device_uses_gpu and (type(gpu_count) is not int or gpu_count < 1 or not gpu_type):
        raise ValueError("CUDA training requires an explicit typed Slurm GPU allocation")
    if not device_uses_gpu and gpu_count is not None:
        raise ValueError("CPU training must not request a Slurm GPU")
    if device_uses_gpu:
        selected = []
        if device.startswith("cuda:"):
            selected = [int(device.partition(":")[2])]
        elif re.fullmatch(r"[0-9]+(?:,[0-9]+)*", device):
            selected = [int(index) for index in device.split(",")]
        if selected and max(selected) >= gpu_count:
            raise ValueError("training.device selects more CUDA devices than Slurm allocates")

    python = str(PurePosixPath(environment["venv"]) / "bin" / "python")
    argv = [
        python,
        "-m",
        "experiments.training_slurm",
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
    generic_bootstrap = (
        "For this project's cluster\n"
        "jobs, run the manual bootstrap (python -m preprocessing.bootstrap_cluster) first\n"
        "to verify that the base profile supplies CUDA-enabled PyTorch."
    )
    package_readme = package.readme.read_text(encoding="utf-8")
    if package_readme.count(generic_bootstrap) != 1:
        raise RuntimeError("The shared Slurm README bootstrap instruction has changed")
    package_readme = package_readme.replace(
        generic_bootstrap,
        "For this package, use the request-specific bootstrap command in the "
        "Scientific fold training section; it supplies the required --python value "
        "and the configured shared and artifact roots.",
        1,
    )
    package.readme.write_text(package_readme, encoding="utf-8")
    request_copy = package.directory / "training-request.json"
    request_copy.write_bytes(request_bytes)
    request_sha256 = hashlib.sha256(request_bytes).hexdigest()
    bootstrap_command = shlex.join(
        [
            job["remote_python"],
            "-m",
            "preprocessing.bootstrap_cluster",
            "--python",
            job["remote_python"],
            "--shared-root",
            str(PurePosixPath(environment["venv"]).parent),
            "--artifact-root",
            str(artifact_root),
        ]
    )

    with package.readme.open("a", encoding="utf-8") as stream:
        stream.write(
            "\n## Scientific fold training\n\n"
            f"- Package request: `{request_copy.name}` (SHA-256 `{request_sha256}`)\n"
            f"- Training configuration: `{config}`\n"
            f"- Pinned scientific release: `{release}` (SHA-256 `{release_sha256}`)\n"
            f"- Development fold index: `{fold_index}`\n"
            f"- Device: `{device}`\n"
            "- Training reads only the selected fold's training rows and monitors its "
            "validation rows. The locked regional test sets are not passed to the trainer.\n"
            "- The fresh run directory is the helper's `LATAM_JOB_OUTPUT`, keyed by the "
            "Slurm job ID. `complete.json` records checkpoint, effective-argument, and "
            "epoch-log digests; `provenance.json` records release, fold, initial checkpoint, "
            "configuration, runtime, and code revision.\n"
            "- The offline Python profile paths are recorded in `training-request.json`. "
            "Its hashed requirement files, pip zipapp, and wheelhouse must already be staged "
            "at those cluster paths; the workload profile must pin Ultralytics 8.4.220. "
            "`job.sh prepare` initializes the shared `.venv` from them.\n"
            "- From the code checkout on the cluster, verify the configured CUDA base before "
            f"submission with `{bootstrap_command}`. This uses the same `.venv`, "
            "`cuda-base.txt`, wheelhouse, and pip zipapp paths as the request.\n"
            "- Binary checkpoints remain on cluster storage. The generic collector supports "
            "text artifacts only; declare only supported text outputs for download.\n"
            "- A package always starts a fresh training run. For a recoverable interrupted "
            "run, use the local `latam-experiment train-fold --resume` workflow after "
            "verifying the original run state.\n"
        )

    return package


def _run_training(args):
    output = os.environ.get("LATAM_JOB_OUTPUT")
    if not output:
        raise ValueError("LATAM_JOB_OUTPUT is required for a Slurm training attempt")
    if not Path(output).is_absolute():
        raise ValueError("LATAM_JOB_OUTPUT must be an absolute path")
    if args.fold_index < 0:
        raise ValueError("fold index must be nonnegative")
    if not re.fullmatch(r"[0-9a-f]{64}", args.release_sha256):
        raise ValueError("release SHA-256 must be a lowercase digest")
    if not args.device or (
        args.device != "cpu"
        and not (
            re.fullmatch(r"cuda(?::[0-9]+)?", args.device)
            or re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.device)
        )
    ):
        raise ValueError("device must be cpu or an explicit CUDA device")

    from .cli import main as experiment_main

    experiment_main(
        [
            "train-fold",
            "--config",
            args.config,
            "--release",
            args.release,
            "--release-sha256",
            args.release_sha256,
            "--fold-index",
            str(args.fold_index),
            "--output",
            output,
            "--device",
            args.device,
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="latam-training-slurm")
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package", help="Prepare a Slurm package for fold training")
    package.add_argument("--request", required=True, type=Path)
    package.add_argument("--output", required=True, type=Path)

    run = commands.add_parser("run", help="Run train-fold in the Slurm job output directory")
    run.add_argument("--config", required=True)
    run.add_argument("--release", required=True)
    run.add_argument("--release-sha256", required=True)
    run.add_argument("--fold-index", required=True, type=int)
    run.add_argument("--device", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "package":
            result = prepare_training_slurm_job(args.request, args.output)
            print(
                json.dumps(
                    {
                        "directory": str(result.directory),
                        "batch_script": str(result.batch_script),
                        "helper_script": str(result.helper_script),
                        "readme": str(result.readme),
                    },
                    indent=2,
                )
            )
        else:
            _run_training(args)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"{args.command.capitalize()} failed: {exc}\n")


if __name__ == "__main__":
    main()
