import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from pathlib import PurePosixPath

from .prelabel import PrelabelInferenceSettings
from .slurm import (
    SlurmJobRequest,
    SlurmPythonEnvironment,
    SlurmResources,
    SlurmUpload,
    prepare_slurm_job,
)


_INPUT_NAMES = (
    "sources",
    "taxonomy",
    "mapping_rules",
    "model_mapping",
    "checkpoint",
)
_REQUIREMENT = re.compile(
    r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+"
    r"(?:\s+--hash=sha256:[0-9a-f]{64})+$"
)


def _absolute_path(value, name):
    if type(value) is not str or not value.startswith("/"):
        raise ValueError(f"{name} must be an absolute path")
    if any(char in value for char in "\x00\r\n"):
        raise ValueError(f"{name} must not contain NUL or line breaks")
    return value


def _verify_profile(path, name):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    requirements = [line for line in lines if line and not line.startswith("#")]
    if not requirements or any(_REQUIREMENT.fullmatch(line) is None for line in requirements):
        raise ValueError(
            f"{name} must contain only exact version pins with SHA-256 hashes"
        )
    parsed = [
        (
            re.sub(
                r"[-_.]+",
                "-",
                re.match(r"^([A-Za-z0-9_.-]+)==", line).group(1).lower(),
            ),
            line,
            set(re.findall(r"--hash=sha256:([0-9a-f]{64})", line)),
        )
        for line in requirements
    ]
    if len({name for name, _, _ in parsed}) != len(parsed):
        raise ValueError(f"{name} must not repeat distributions")
    return parsed


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_wheelhouse(path, profile_requirements):
    wheels = sorted(path.glob("*.whl"))
    wheel_hashes = {_file_hash(wheel) for wheel in wheels}
    if any(not hashes.intersection(wheel_hashes) for _, _, hashes in profile_requirements):
        raise ValueError("wheelhouse is missing a wheel matching a profile hash")


def prepare_prelabel_slurm_job(request, package_dir: Path):
    if type(request) is not dict or set(request) != {
        "job", "python", "runtime_files", "root", "root_upload", "inputs", "options"
    }:
        raise ValueError(
            "Prelabel Slurm request must define job, python, runtime_files, root, "
            "root_upload, inputs and options"
        )

    job = request["job"]
    python = request["python"]
    runtime_files = request["runtime_files"]
    inputs = request["inputs"]
    options = request["options"]
    if any(type(value) is not dict for value in (job, python, runtime_files, inputs, options)):
        raise ValueError("Prelabel Slurm request sections must be JSON objects")
    if set(job) != {
        "working_directory", "remote_package", "log_directory", "job_name", "resources"
    }:
        raise ValueError("job must define paths, job_name and resources explicitly")
    if set(python) != {
        "remote_python", "venv", "base_wheelhouse", "wheelhouse", "pip_zipapp",
        "base_requirements", "requirements",
    }:
        raise ValueError("python must define the shared environment paths explicitly")
    if type(job.get("resources")) is not dict:
        raise ValueError("job.resources must be an object")
    if set(inputs) != set(_INPUT_NAMES):
        raise ValueError(f"inputs must contain exactly: {', '.join(_INPUT_NAMES)}")
    if set(runtime_files) != {
        "base_wheelhouse", "prelabel_wheelhouse", "pip_zipapp", "base_requirements",
        "requirements",
    }:
        raise ValueError(
            "runtime_files must define the initialized base assets and prelabel profile files"
        )

    remote_root = _absolute_path(request["root"], "root")
    package = _absolute_path(job["remote_package"], "job.remote_package")
    remote_inputs = {}
    input_hashes = []
    uploads = []

    for name in _INPUT_NAMES:
        pair = inputs[name]
        if type(pair) is not dict or set(pair) != {"local_path", "cluster_path"}:
            raise ValueError(f"inputs.{name} must define local_path and cluster_path")
        if type(pair["local_path"]) is not str:
            raise ValueError(f"inputs.{name}.local_path must be a path")
        local = Path(pair["local_path"]).expanduser().resolve(strict=True)
        remote = _absolute_path(pair["cluster_path"], f"inputs.{name}.cluster_path")
        if not local.is_file():
            raise ValueError(f"inputs.{name}.local_path must be an existing file")
        remote_inputs[name] = remote
        input_hashes.append((remote, _file_hash(local)))
        uploads.append(SlurmUpload(local, remote))

    root_upload = request["root_upload"]
    if root_upload is not None:
        if type(root_upload) is not dict or set(root_upload) != {"local_path", "cluster_path"}:
            raise ValueError("root_upload must define local_path and cluster_path")
        if type(root_upload["local_path"]) is not str:
            raise ValueError("root_upload.local_path must be a path")
        local_root = Path(root_upload["local_path"]).expanduser().resolve(strict=True)
        if not local_root.is_dir():
            raise ValueError("root_upload.local_path must be an existing directory")
        if _absolute_path(root_upload["cluster_path"], "root_upload.cluster_path") != remote_root:
            raise ValueError("root_upload.cluster_path must match root")
        uploads.append(SlurmUpload(local_root, remote_root))

    local_runtime = {}
    for name, local_value in runtime_files.items():
        if type(local_value) is not str:
            raise ValueError(f"runtime_files.{name} must be a local path")
        local_runtime[name] = Path(local_value).expanduser().resolve(strict=True)

    base_wheelhouse = local_runtime["base_wheelhouse"]
    prelabel_wheelhouse = local_runtime["prelabel_wheelhouse"]
    if not base_wheelhouse.is_dir() or not prelabel_wheelhouse.is_dir():
        raise ValueError("base_wheelhouse and prelabel_wheelhouse must be directories")
    for name in ("pip_zipapp", "base_requirements", "requirements"):
        if not local_runtime[name].is_file():
            raise ValueError(f"runtime_files.{name} must be an existing file")

    profiles = {
        "base_requirements": _verify_profile(
            local_runtime["base_requirements"], "base_requirements"
        ),
        "requirements": _verify_profile(local_runtime["requirements"], "requirements"),
    }
    _verify_wheelhouse(base_wheelhouse, profiles["base_requirements"])
    _verify_wheelhouse(prelabel_wheelhouse, profiles["requirements"])
    base_profiles = {name: line for name, line, _ in profiles["base_requirements"]}
    prelabel_distributions = {name for name, _, _ in profiles["requirements"]}
    prelabel_profiles = {name: line for name, line, _ in profiles["requirements"]}
    base_distributions = set(base_profiles)
    if "torch" not in base_distributions:
        raise ValueError("base_requirements must include the shared CUDA PyTorch distribution")
    if "ultralytics" not in prelabel_distributions:
        raise ValueError("requirements must include the pinned Ultralytics prelabel runtime")
    if any(
        base_profiles[name] != prelabel_profiles[name]
        for name in base_distributions & prelabel_distributions
    ):
        raise ValueError(
            "a distribution repeated across profiles must use the same exact pin and hashes"
        )
    required_runtime = {
        "imagehash", "jsonschema", "pillow", "pyarrow", "pyyaml", "torch", "ultralytics"
    }
    missing_runtime = required_runtime - (base_distributions | prelabel_distributions)
    if missing_runtime:
        raise ValueError(
            f"the combined base and prelabel profiles are missing: {sorted(missing_runtime)}"
        )

    remote_paths = {
        name: _absolute_path(python[name], f"python.{name}")
        for name in (
            "base_wheelhouse", "wheelhouse", "pip_zipapp", "base_requirements", "requirements"
        )
    }
    environment_root = PurePosixPath(_absolute_path(python["venv"], "python.venv")).parent
    asset_root = environment_root / ".cluster-bootstrap" / "assets"
    base_profile_root = PurePosixPath(remote_paths["base_requirements"]).parent
    if (
        not base_profile_root.is_relative_to(asset_root)
        or PurePosixPath(remote_paths["base_wheelhouse"]) != base_profile_root / "wheelhouse"
        or PurePosixPath(remote_paths["pip_zipapp"]) != base_profile_root / "pip.pyz"
        or PurePosixPath(remote_paths["base_requirements"]).name != "cuda-base.txt"
    ):
        raise ValueError(
            "base runtime paths must reference one initialized .cluster-bootstrap/assets profile"
        )
    workload_root = environment_root / ".cluster-bootstrap" / "workloads"
    if (
        PurePosixPath(remote_paths["wheelhouse"]).parent != workload_root / job["job_name"]
        or PurePosixPath(remote_paths["requirements"])
        != workload_root / job["job_name"] / "prelabel-requirements.txt"
    ):
        raise ValueError(
            "prelabel runtime paths must use the job-specific "
            ".cluster-bootstrap/workloads directory"
        )

    prelabel_wheels_stage = f"{package}/runtime/prelabel-wheelhouse"
    prelabel_requirements_stage = f"{package}/runtime/prelabel-requirements.txt"
    uploads.extend((
        SlurmUpload(prelabel_wheelhouse, prelabel_wheels_stage),
        SlurmUpload(local_runtime["requirements"], prelabel_requirements_stage),
    ))
    runtime_hashes = [
        (remote_paths["pip_zipapp"], _file_hash(local_runtime["pip_zipapp"])),
        (remote_paths["base_requirements"], _file_hash(local_runtime["base_requirements"])),
        (remote_paths["requirements"], _file_hash(local_runtime["requirements"])),
    ]
    runtime_hashes.extend(
        (f"{remote_paths['base_wheelhouse']}/{wheel.name}", _file_hash(wheel))
        for wheel in sorted(base_wheelhouse.glob("*.whl"))
    )
    runtime_hashes.extend(
        (f"{remote_paths['wheelhouse']}/{wheel.name}", _file_hash(wheel))
        for wheel in sorted(prelabel_wheelhouse.glob("*.whl"))
    )

    if set(options) - {
        "imgsz", "confidence", "nms_iou", "batch_size", "limit_per_dataset"
    }:
        raise ValueError("options may contain only prelabel inference settings")
    PrelabelInferenceSettings(
        imgsz=options.get("imgsz", 1280),
        confidence=options.get("confidence", 0.50),
        nms_iou=options.get("nms_iou", 0.50),
        batch_size=options.get("batch_size", 16),
    )
    limit = options.get("limit_per_dataset", 1000)
    if type(limit) is not int or limit < 1:
        raise ValueError("options.limit_per_dataset must be a positive integer")

    work = _absolute_path(job["working_directory"], "job.working_directory")
    output = f"{package}/runs/$SLURM_JOB_ID/prelabel"
    argv = [
        str(Path(_absolute_path(python["venv"], "python.venv")) / "bin/python"),
        "-m",
        "preprocessing.cli",
        "prelabel-slurm",
        "--root",
        remote_root,
        "--sources",
        remote_inputs["sources"],
        "--taxonomy",
        remote_inputs["taxonomy"],
        "--mapping-rules",
        remote_inputs["mapping_rules"],
        "--model-mapping",
        remote_inputs["model_mapping"],
        "--checkpoint",
        remote_inputs["checkpoint"],
        "--device",
        "cuda",
    ]
    for name, flag in (
        ("imgsz", "--imgsz"),
        ("confidence", "--confidence"),
        ("nms_iou", "--nms-iou"),
        ("batch_size", "--batch-size"),
        ("limit_per_dataset", "--limit-per-dataset"),
    ):
        if name in options:
            argv.extend((flag, str(options[name])))

    resources = SlurmResources(**job["resources"])
    if resources.gpu_type is None or resources.gpu_count is None:
        raise ValueError("Prelabel requires an explicit Slurm GPU allocation")

    stage_code = "\n".join(
        (
            "import hashlib, json, os, pathlib, shutil, stat, sys, tempfile",
            "settings = json.loads(sys.argv[1])",
            "def checked_path(path, missing=False):",
            "    for current in (*reversed(path.parents), path):",
            "        try:",
            "            mode = current.lstat().st_mode",
            "        except FileNotFoundError:",
            "            if missing:",
            "                return None",
            "            raise",
            "        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):",
            "            raise SystemExit(f'symlink or special file at {current}')",
            "        if current != path and not stat.S_ISDIR(mode):",
            "            raise SystemExit(f'expected directory at {current}')",
            "    return mode",
            "def mkdir(path):",
            "    checked_path(path, missing=True)",
            "    path.mkdir(parents=True, exist_ok=True)",
            "def require_file(path):",
            "    if not stat.S_ISREG(checked_path(path)):",
            "        raise SystemExit(f'expected regular file at {path}')",
            "def require_directory(path):",
            "    if not stat.S_ISDIR(checked_path(path)):",
            "        raise SystemExit(f'expected directory at {path}')",
            "def digest(path):",
            "    require_file(path)",
            "    with path.open('rb') as stream:",
            "        return hashlib.file_digest(stream, 'sha256').hexdigest()",
            "def atomic_copy(source, destination, expected):",
            "    fd, temporary = tempfile.mkstemp(",
            "        prefix='.' + destination.name + '.', dir=destination.parent)",
            "    os.close(fd)",
            "    temporary = pathlib.Path(temporary)",
            "    try:",
            "        shutil.copy2(source, temporary)",
            "        if digest(temporary) != expected:",
            "            raise SystemExit(f'copy checksum mismatch: {destination.name}')",
            "        os.replace(temporary, destination)",
            "    finally:",
            "        temporary.unlink(missing_ok=True)",
            "base = pathlib.Path(settings['base_wheelhouse'])",
            "workload = pathlib.Path(settings['workload_wheelhouse'])",
            "overlay = pathlib.Path(settings['overlay_wheelhouse'])",
            "require_directory(base)",
            "require_directory(workload)",
            "mkdir(overlay)",
            "for source in sorted(base.glob('*.whl')) + sorted(workload.glob('*.whl')):",
            "    require_file(source)",
            "    destination = overlay / source.name",
            "    existing = checked_path(destination, missing=True)",
            "    source_digest = digest(source)",
            "    if existing is not None:",
            "        current_digest = digest(destination)",
            "        if current_digest != source_digest:",
            "            raise SystemExit(f'wheelhouse collision: {destination.name}')",
            "    else:",
            "        atomic_copy(source, destination, source_digest)",
            "profile_source = pathlib.Path(settings['workload_requirements_source'])",
            "profile_target = pathlib.Path(settings['workload_requirements_target'])",
            "mkdir(profile_target.parent)",
            "require_file(profile_source)",
            "existing_profile = checked_path(profile_target, missing=True)",
            "profile_digest = digest(profile_source)",
            "if existing_profile is not None:",
            "    current_digest = digest(profile_target)",
            "    if current_digest != profile_digest:",
            "        raise SystemExit('prelabel requirements profile changed for this job name')",
            "else:",
            "    atomic_copy(profile_source, profile_target, profile_digest)",
            "for path, expected in json.loads(sys.argv[2]):",
            "    target = pathlib.Path(path)",
            "    if digest(target) != expected:",
            "        raise SystemExit(f'prelabel/runtime checksum mismatch: {path}')",
        )
    )
    stage_settings = {
        "base_wheelhouse": remote_paths["base_wheelhouse"],
        "workload_wheelhouse": prelabel_wheels_stage,
        "overlay_wheelhouse": remote_paths["wheelhouse"],
        "workload_requirements_source": prelabel_requirements_stage,
        "workload_requirements_target": remote_paths["requirements"],
    }
    stage_argv = (
        _absolute_path(python["remote_python"], "python.remote_python"),
        "-c",
        stage_code,
        json.dumps(stage_settings),
        json.dumps(input_hashes + runtime_hashes),
    )

    request_for_slurm = SlurmJobRequest(
        argv=tuple(argv),
        working_directory=work,
        remote_package=package,
        log_directory=_absolute_path(job["log_directory"], "job.log_directory"),
        job_name=job["job_name"],
        resources=resources,
        uploads=tuple(uploads),
        stage_argv=stage_argv,
        remote_python=_absolute_path(python["remote_python"], "python.remote_python"),
        python_environment=SlurmPythonEnvironment(
            venv=_absolute_path(python["venv"], "python.venv"),
            wheelhouse=remote_paths["wheelhouse"],
            pip_zipapp=remote_paths["pip_zipapp"],
            base_requirements=remote_paths["base_requirements"],
            requirements=remote_paths["requirements"],
        ),
    )

    package = prepare_slurm_job(request_for_slurm, package_dir)
    hashes_by_path = dict(input_hashes)
    input_table = "\n".join(
        f"| `{name}` | `{remote_inputs[name]}` | `{hashes_by_path[remote_inputs[name]]}` |"
        for name in _INPUT_NAMES
    )
    checkpoint_digest = hashes_by_path[remote_inputs["checkpoint"]]
    root_description = (
        "staged from the declared local root directory"
        if root_upload is not None
        else "an explicit existing cluster path"
    )
    with package.readme.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            f"""

## Prelabel workload

This job runs the installed `preprocessing.cli prelabel-slurm` command with a CUDA
device and the declared GPU allocation. It writes the run under the current
Slurm job output directory at `{output.replace('$SLURM_JOB_ID', 'JOB_ID')}` on
cluster storage. The generated run record stores SHA-256 digests for every
input, including the checkpoint, and the completion marker is
`{output.replace('$SLURM_JOB_ID', 'JOB_ID')}/artifacts/complete.json`. The shared collector
downloads logs only;
prelabel Parquet outputs remain on cluster storage for review and downstream
use.

This is an independent first-stage run over the declared raw image directories.
It scans and checks the images itself; no inventory image table, annotation
table, or earlier preprocessing run is required. Its output stays in this
separate run directory and can be supplied to later project processing.

The prepare stage verifies the initialized base profile, pip zipapp and base
wheels against the local references. It then builds a job-specific wheelhouse
overlay under `.cluster-bootstrap/workloads` from base wheels and the uploaded
prelabel wheels. The overlay and workload profile are hash-checked before the
shared environment is extended. The run record repeats workload input hashes
as provenance. In particular, checkpoint SHA-256 is `{checkpoint_digest}`.

| Input | Cluster path | SHA-256 |
| --- | --- | --- |
{input_table}

The input directory `{remote_root}` is {root_description}. The packager does not
inspect remote storage.

Initialize the approved CUDA base with `preprocessing.init_cluster` using the
verified lock. It stages artifacts through the SSH alias `cluster` under
`.cluster-bootstrap/assets` and invokes `preprocessing.bootstrap_cluster`.
Set the request's base paths to that initialized artifact profile and its
workload paths to the job-specific `.cluster-bootstrap/workloads` locations.
The local packager verifies exact pins, SHA-256 syntax, and wheel hashes but
cannot verify cluster path access, allocation eligibility, or GPU visibility.
The shared helper also connects through `cluster`. Check the completion marker
and recorded input hashes after the job.
"""
        )
    return package


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare a CUDA prelabel job package for the shared Slurm runtime"
    )
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        package = prepare_prelabel_slurm_job(request, args.output)
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"Prelabel Slurm package failed: {exc}\n")

    print(
        json.dumps(
            {
                "directory": str(package.directory),
                "batch_script": str(package.batch_script),
                "helper_script": str(package.helper_script),
                "readme": str(package.readme),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
