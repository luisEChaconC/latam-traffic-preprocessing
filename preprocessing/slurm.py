import re
import secrets
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class SlurmResources:
    partition: str
    cpus_per_task: int
    memory: str
    time_limit: str
    gpu_type: str | None = None
    gpu_count: int | None = None
    account: str | None = None


@dataclass(frozen=True)
class SlurmUpload:
    local_path: Path
    cluster_path: str


@dataclass(frozen=True)
class SlurmDownload:
    local_path: Path
    cluster_path: str
    requires_embedded_checksums: bool = False


@dataclass(frozen=True)
class SlurmPythonEnvironment:
    venv: str
    wheelhouse: str
    pip_zipapp: str
    base_requirements: str
    requirements: str


@dataclass(frozen=True)
class SlurmJobRequest:
    argv: tuple[str, ...]
    working_directory: str
    remote_package: str
    log_directory: str
    job_name: str
    resources: SlurmResources
    upload_paths: tuple[Path, ...] = ()
    uploads: tuple[SlurmUpload, ...] = ()
    downloads: tuple[SlurmDownload, ...] = ()
    stage_argv: tuple[str, ...] = ()
    collect_argv: tuple[str, ...] = ()
    remote_python: str | None = None
    python_environment: SlurmPythonEnvironment | None = None


@dataclass(frozen=True)
class SlurmJobPackage:
    directory: Path
    batch_script: Path
    helper_script: Path
    readme: Path


def _json_list(value, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def _local_path(value, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not value or "\x00" in str(value):
        raise ValueError(f"{name} must be a nonempty path without NUL")
    return Path(value)


def request_from_dict(value: dict) -> SlurmJobRequest:
    if not isinstance(value, dict):
        raise ValueError("Slurm request must be a JSON object")

    options = dict(value)
    try:
        resources = SlurmResources(**options.pop("resources"))
        for name in ("argv", "stage_argv", "collect_argv"):
            if name in options:
                options[name] = tuple(_json_list(options[name], name))

        upload_paths = tuple(
            _local_path(path, "upload path")
            for path in _json_list(options.pop("upload_paths", []), "upload_paths")
        )
        uploads = tuple(
            SlurmUpload(**pair) for pair in _json_list(options.pop("uploads", []), "uploads")
        )
        downloads = tuple(
            SlurmDownload(**pair) for pair in _json_list(options.pop("downloads", []), "downloads")
        )
        environment = options.pop("python_environment", None)
        if environment is not None:
            environment = SlurmPythonEnvironment(**environment)

        return SlurmJobRequest(
            python_environment=environment,
            **options, resources=resources, upload_paths=upload_paths,
            uploads=uploads, downloads=downloads,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid Slurm request: {exc}") from exc


def _path(value: str, name: str, *, absolute: bool, allow_root: bool = False) -> PurePosixPath:
    if (
        not isinstance(value, str)
        or any(c in value for c in "\x00\r\n")
        or value.startswith("//")
    ):
        raise ValueError(f"{name} must be a literal path without NUL or line breaks")

    path = PurePosixPath(value)
    if path.is_absolute() != absolute or ".." in path.parts or (not path.name and not allow_root):
        kind = "absolute" if absolute else "relative"
        raise ValueError(f"{name} must be a {kind} path without parent traversal")

    return path


def _argv(argv: tuple[str, ...], name: str, *, optional: bool = False) -> None:
    if (
        not isinstance(argv, (tuple, list))
        or (not argv and not optional)
        or any(not isinstance(arg, str) or "\x00" in arg for arg in argv)
        or (argv and not argv[0])
    ):
        raise ValueError(f"{name} must be an argument vector with a valid executable")


def _match(value: str, pattern: str, name: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(pattern, value, re.ASCII):
        raise ValueError(f"invalid {name}")


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_resources(request: SlurmJobRequest) -> None:
    resources = request.resources
    _match(request.job_name, r"[A-Za-z0-9_.-]{1,80}", "job_name")
    _match(resources.partition, r"[A-Za-z0-9_.-]+", "partition")
    _positive(resources.cpus_per_task, "cpus_per_task")
    _match(resources.memory, r"[1-9][0-9]*[KMGTPkmgtp]?", "memory")
    _match(resources.time_limit, r"(?:[0-9]+-)?[0-9]{2}:[0-5][0-9]:[0-5][0-9]", "time_limit")

    days, _, clock = resources.time_limit.rpartition("-")
    hours, minutes, seconds = map(int, clock.split(":"))
    if (days and hours > 23) or not (int(days or 0) or hours or minutes or seconds):
        raise ValueError("invalid time_limit")

    if (resources.gpu_type is None) != (resources.gpu_count is None):
        raise ValueError("gpu_type and gpu_count must be supplied together")
    if resources.gpu_type is not None:
        _match(resources.gpu_type, r"[A-Za-z0-9_.-]+", "gpu_type")
        _positive(resources.gpu_count, "gpu_count")
    if resources.account is not None:
        _match(resources.account, r"[A-Za-z0-9_.-]+", "account")


def _overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _configuration(request: SlurmJobRequest, directory: Path) -> dict:
    _argv(request.argv, "argv")
    _argv(request.stage_argv, "stage_argv", optional=True)
    _argv(request.collect_argv, "collect_argv", optional=True)
    _validate_resources(request)
    work = _path(request.working_directory, "working_directory", absolute=True, allow_root=True)
    package = _path(request.remote_package, "remote_package", absolute=True)
    logs = _path(request.log_directory, "log_directory", absolute=True, allow_root=True)
    reserved = [package / name for name in (".latam", "job.sbatch", "runs")]

    # Keep the quoted Slurm pattern free of backslash escapes so that %j expands.
    if '"' in str(logs) or "\\" in str(logs):
        raise ValueError("log_directory cannot contain a double quote or backslash")
    if any(logs.is_relative_to(path) for path in reserved):
        raise ValueError("log_directory overlaps a reserved package path")

    uploads = list(request.uploads)
    for source in request.upload_paths:
        local = _local_path(source, "upload path")
        uploads.append(SlurmUpload(local, str(package / local.name)))

    upload_pairs = []
    targets = []
    for pair in uploads:
        source = _local_path(pair.local_path, "upload local_path").expanduser().absolute()
        target = _path(pair.cluster_path, "upload cluster_path", absolute=True)
        if _overlap(target, logs):
            raise ValueError("upload cluster_path overlaps log_directory")
        if any(_overlap(target, path) for path in (*reserved, *targets)):
            raise ValueError("upload destinations overlap another destination or a reserved path")
        if _overlap(source.resolve(), directory):
            raise ValueError("an upload source overlaps the generated package")
        upload_pairs.append((str(source), str(target)))
        targets.append(target)

    download_pairs = []
    for pair in request.downloads:
        local = _local_path(pair.local_path, "download local_path")
        if not isinstance(pair.requires_embedded_checksums, bool):
            raise ValueError("requires_embedded_checksums must be a boolean")
        remote = _path(pair.cluster_path, "download cluster_path", absolute=False)
        local = _path(str(local), "download local_path", absolute=False)
        if local.parts[0] in {"logs", "sha256.json"}:
            raise ValueError("download local_path uses a reserved collection path")
        download_pairs.append((str(remote), str(local), pair.requires_embedded_checksums))

    remote_python = (
        "python3" if request.remote_python is None
        else str(_path(request.remote_python, "remote_python", absolute=True))
    )

    environment = None
    if request.python_environment is not None:
        if request.remote_python is None:
            raise ValueError("python_environment requires an explicit remote_python")
        environment = {
            name: str(_path(value, f"python_environment.{name}", absolute=True))
            for name, value in vars(request.python_environment).items()
        }
        venv = PurePosixPath(environment["venv"])
        if venv.name != ".venv" or request.argv[0] != str(venv / "bin/python"):
            raise ValueError("argv must start with the absolute shared .venv/bin/python")
        protected = [
            venv, venv.parent / ".venv.lock", venv.parent / ".venv-generations",
            venv.parent / ".cluster-bootstrap",
            *(PurePosixPath(environment[name])
              for name in ("wheelhouse", "pip_zipapp", "base_requirements")),
        ]
        for path in (package, logs, *targets):
            if (
                any(_overlap(path, asset) for asset in protected)
                or (
                    path.is_relative_to(venv.parent)
                    and path.relative_to(venv.parent).parts[0].startswith(".venv-")
                )
            ):
                raise ValueError("job staging overlaps shared Python environment files")

    return {
        "python_environment": environment,
        "remote_python": remote_python,
        "identity": secrets.token_hex(16),
        "package": str(package),
        "logs": str(logs),
        "work": str(work),
        "job_name": request.job_name,
        "uploads": upload_pairs,
        "downloads": download_pairs,
        "stage_argv": request.stage_argv,
        "collect_argv": request.collect_argv,
    }


def _log_directive(directory: str, suffix: str) -> str:
    pattern = directory.rstrip("/").replace("%", "%%") + f"/slurm-%j.{suffix}"
    return f'"{pattern}"'


def _batch(request: SlurmJobRequest, config: dict) -> str:
    resources = request.resources
    # Slurm rejects CRLF anywhere in a batch script, including quoted arguments.
    carriage_return = r"$'\r'"
    arguments = " ".join(
        carriage_return.join(shlex.quote(part) for part in arg.split("\r"))
        for arg in request.argv
    )
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={request.job_name}",
        f"#SBATCH --partition={resources.partition}",
        "#SBATCH --qos=curso-gpu-long",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --no-requeue",
        f"#SBATCH --cpus-per-task={resources.cpus_per_task}",
        f"#SBATCH --mem={resources.memory}",
        f"#SBATCH --time={resources.time_limit}",
        f"#SBATCH --output={_log_directive(config['logs'], 'out')}",
        f"#SBATCH --error={_log_directive(config['logs'], 'err')}",
    ]
    if resources.account is not None:
        lines.append(f"#SBATCH --account={resources.account}")
    if resources.gpu_type is not None:
        lines.append(f"#SBATCH --gres=gpu:{resources.gpu_type}:{resources.gpu_count}")

    lines.extend([
        "",
        "set -euo pipefail",
        '[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]]',
        f'export LATAM_JOB_OUTPUT={shlex.quote(config["package"])}/runs/"$SLURM_JOB_ID"',
        'mkdir -- "$LATAM_JOB_OUTPUT"',
        f'cd -- {shlex.quote(config["work"])}',
        'exec srun --exact -n 1 -c "$SLURM_CPUS_PER_TASK" -- ' + arguments,
    ])
    return "\n".join(lines) + "\n"


def _helper(config: dict) -> str:
    template = Path(__file__).with_name("_slurm_helper.py").read_text(encoding="utf-8")
    return (
        '#!/usr/bin/env bash\nexec python3 - "$0" "$@" <<\'LATAM_SLURM_PYTHON\'\n'
        + template
        + f"\nmain({config!r})\nLATAM_SLURM_PYTHON\n"
    )


def _readme(config: dict) -> str:
    environment_note = ""
    if config["python_environment"] is not None:
        environment_note = """
Prepare uses the configured shared .venv, offline wheelhouse and pip zipapp.
The base and workload files must list every distribution they need, including
transitive dependencies, as one exact version with SHA-256 hashes per line.
Existing distributions satisfy requirements by normalized name regardless of
version. Use the same base profile for every consumer. For this project's cluster
jobs, run the manual bootstrap (python -m preprocessing.bootstrap_cluster) first
to verify that the base profile supplies CUDA-enabled PyTorch. Run a workload
smoke test for binary and application compatibility before submission.
Adding dependencies stages a complete copy of the active environment. Old
generations and any interrupted staging directories remain on shared storage.
Allow space for these copies and coordinate cleanup after jobs have stopped.
"""

    return f"""# Manual Slurm job

Run these commands on the local workstation from this generated directory.

```sh
./job.sh prepare
./job.sh submit
./job.sh status JOB_ID
./job.sh collect JOB_ID
```

Wait for each action to return before starting the next for the same package.
Use the numeric ID printed by submit. SSH resolves the login from the
`cluster` alias. The batch uses QoS `curso-gpu-long`.
Status shows the queue and accounting records. Collection requires accounting
to confirm that the matching job is terminal. Failed jobs can supply logs.

The workload runs in `{config["work"]}`. Write application outputs under
`LATAM_JOB_OUTPUT`, set to `{config["package"]}/runs/JOB_ID` by the batch.
Slurm writes `slurm-JOB_ID.out` and `slurm-JOB_ID.err` under
`{config["logs"]}`. Optional staging and collection commands run on the login
node from the working directory. Both receive `LATAM_JOB_PACKAGE`. Collection
also receives `SLURM_JOB_ID` and `LATAM_JOB_OUTPUT`. The run directory and
both scheduler logs must exist before the collection command starts. The
collection command may export workload results and must leave both scheduler
logs untouched.

Upload pairs use exact destinations. For a directory source the destination
receives its contents. Keep upload destinations separate from the scheduler
log directory. Files already staged can be reused. Each generated
package needs a fresh remote staging directory and permits one submission.
The batch requests no automatic requeue to preserve a fresh output directory
for each execution. Generate a new package to rerun a failed or preempted job.
If submission is ambiguous, inspect the queue and accounting for
`{config["job_name"]}` before deciding whether to generate a new package.

Collection includes the scheduler logs and the explicitly declared results.
A result source is relative to `LATAM_JOB_OUTPUT`. Its local path is relative
to the fresh `collected-JOB_ID` directory beside this README. Directory
downloads retain their tree under the given destination. Supported files are
UTF-8 .txt, .log, .out, .err, .md, .json, .csv and .tsv. JSON and delimited
tables must remain structurally valid. Archives, binaries and outputs that
require embedded checksums to remain valid stay on the cluster. A workload
can leave those files there while exporting a supported summary.

The helper replaces the literal remote `USER` value in copied names and
contents on the login node. The scheduler logs and original results remain
intact. The collected `sha256.json` describes the resulting copy. Embedded
digest fields still describe the originals, subject to literal replacement.

The workstation needs Bash, Python 3.10+, OpenSSH and rsync with protected
arguments. The cluster needs Python 3.10+, rsync and Slurm. If its default
python3 is older, set remote_python in the request to the absolute path
of a compatible interpreter available on the login node. The helper invokes
that interpreter directly over SSH. A failed upload can leave staged files.
Retry `prepare` after it has stopped and before submitting. Preserve the
remote package and its submission record.
{environment_note}"""


def prepare_slurm_job(request: SlurmJobRequest, package_dir: Path) -> SlurmJobPackage:
    directory = Path(package_dir).expanduser().resolve()
    config = _configuration(request, directory)
    contents = (_batch(request, config), _helper(config), _readme(config))
    directory.mkdir(parents=True, exist_ok=True)

    if any(directory.iterdir()):
        raise FileExistsError("package directory must be empty")

    result = SlurmJobPackage(
        directory, directory / "job.sbatch", directory / "job.sh", directory / "README.md"
    )
    written = []
    try:
        for path, content in zip(
            (result.batch_script, result.helper_script, result.readme), contents, strict=True
        ):
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                written.append(path)
                stream.write(content)
        result.helper_script.chmod(0o755)
    except BaseException:
        for path in written:
            path.unlink()
        raise

    return result
