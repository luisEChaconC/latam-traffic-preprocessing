import argparse
import csv
import json
import os
import pwd
import sys
from pathlib import Path

from ._slurm_helper import (
    JobError,
    RemoteJob,
    checked_path,
    mkdir,
    prepare_environment,
    redact,
    require_kind,
)

SCRATCH = Path("/scratch/global")

CUDA_CHECK = """
import sys
import torch

cuda = torch.version.cuda
if not cuda:
    sys.exit("The base profile must supply CUDA-enabled PyTorch.")
print(f"Imported PyTorch {torch.__version__} (built for CUDA {cuda}).")
"""


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare the shared cluster Python environment from a staged CUDA wheelhouse.",
        epilog=(
            "The command creates the project directory if needed. "
            "Stage cuda-base.txt, wheelhouse/ and pip.pyz there before installing. "
            "List the CUDA base and all its transitive distributions as pinned requirements "
            "with SHA-256 hashes. Run from the project checkout with the selected interpreter."
        ),
    )
    parser.add_argument(
        "--python", required=True, type=Path, help="Absolute path to cluster Python 3.11 or newer",
    )
    parser.add_argument(
        "--shared-root", type=Path,
        help="Absolute shared storage path (default: /scratch/global/$USER/latam-traffic)",
    )
    parser.add_argument(
        "--artifact-root", type=Path, help="Absolute directory containing the offline artifacts",
    )
    parser.add_argument(
        "--min-free-gib", type=int, default=10,
        help="Minimum available GiB before preparation (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    root = args.shared_root
    if root is None:
        username = pwd.getpwuid(os.getuid()).pw_name
        root = SCRATCH / username / "latam-traffic"

    artifacts = args.artifact_root or root
    for option, path in (
        ("--python", args.python), ("--shared-root", root), ("--artifact-root", artifacts),
    ):
        if not path.is_absolute() or ".." in path.parts:
            parser.error(f"{option} must be an absolute path without parent traversal")
    if root == Path("/"):
        parser.error("--shared-root must name a dedicated project directory")
    if args.min_free_gib < 1:
        parser.error("--min-free-gib must be positive")

    base = str(artifacts / "cuda-base.txt")
    environment = {
        "venv": str(root / ".venv"),
        "wheelhouse": str(artifacts / "wheelhouse"),
        "pip_zipapp": str(artifacts / "pip.pyz"),
        "base_requirements": base,
        "requirements": base,
    }
    job_options = {"remote_python": str(args.python), "python_environment": environment}
    job = RemoteJob(job_options | {
        "package": str(root / ".cluster-bootstrap"),
        "logs": str(root / ".cluster-bootstrap/logs"),
    })
    username = os.environb.get(b"USER")
    if not username or username in b"[REDACTED_USER]":
        print("cluster bootstrap: remote USER could not be verified", file=sys.stderr)
        return 1

    try:
        if args.shared_root is None:
            require_kind(SCRATCH, directory=True)
            checked_path(root, missing=True)
            root.parent.mkdir(mode=0o700, exist_ok=True)
            root.mkdir(mode=0o700, exist_ok=True)
        else:
            mkdir(root)

        missing = [
            name for name in ("cuda-base.txt", "wheelhouse", "pip.pyz")
            if checked_path(artifacts / name, missing=True) is None
        ]
        if missing:
            raise JobError(f"place {', '.join(missing)} in {artifacts} and run again")

        mkdir(job.control)
        prepare_environment(
            job, minimum_free_bytes=args.min_free_gib * 2**30,
            minimum_python=(3, 11), python_check=CUDA_CHECK,
        )
    except (JobError, OSError, ValueError, csv.Error) as error:
        diagnostics = redact(job.stdout + job.stderr, username)
        sys.stderr.write(diagnostics.decode("utf-8", errors="replace"))
        message = redact(os.fsencode(str(error)), username).decode("utf-8", errors="replace")
        print(f"cluster bootstrap: {message}", file=sys.stderr)
        return 1

    diagnostics = redact(job.stderr + job.stdout, username)
    sys.stderr.write(diagnostics.decode("utf-8", errors="replace"))
    print("Verify access to the GPU inside a Slurm allocation.", file=sys.stderr)
    print("Set the job's requirements path and append its Python arguments to argv.",
          file=sys.stderr)
    print(json.dumps(job_options | {"argv": [str(root / ".venv/bin/python")]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
