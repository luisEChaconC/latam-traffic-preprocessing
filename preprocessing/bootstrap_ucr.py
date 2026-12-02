import argparse
import csv
import json
import sys
from pathlib import Path

from ._slurm_helper import JobError, RemoteJob, mkdir, prepare_environment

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
        description="Prepare the shared UCR Python environment from a staged CUDA wheelhouse.",
        epilog=(
            "Stage cuda-base.txt, wheelhouse/ and pip.pyz in SHARED_ROOT before running. "
            "List the CUDA base and all its transitive distributions as pinned requirements "
            "with SHA-256 hashes. Run from the project checkout with the selected interpreter."
        ),
    )
    parser.add_argument(
        "--python", required=True, type=Path, help="Absolute path to UCR Python 3.11 or newer",
    )
    parser.add_argument(
        "--shared-root", required=True, type=Path, help="Absolute shared storage path",
    )
    parser.add_argument(
        "--min-free-gib", type=int, default=10,
        help="Minimum available GiB before preparation (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    for option, path in (("--python", args.python), ("--shared-root", args.shared_root)):
        if not path.is_absolute() or ".." in path.parts:
            parser.error(f"{option} must be an absolute path without parent traversal")
    if args.shared_root == Path("/"):
        parser.error("--shared-root must name a dedicated project directory")
    if args.min_free_gib < 1:
        parser.error("--min-free-gib must be positive")

    root = args.shared_root
    base = str(root / "cuda-base.txt")
    environment = {
        "venv": str(root / ".venv"),
        "wheelhouse": str(root / "wheelhouse"),
        "pip_zipapp": str(root / "pip.pyz"),
        "base_requirements": base,
        "requirements": base,
    }
    job_options = {"remote_python": str(args.python), "python_environment": environment}
    job = RemoteJob(job_options | {
        "package": str(root / ".ucr-bootstrap"),
        "logs": str(root / ".ucr-bootstrap/logs"),
    })
    try:
        mkdir(job.control)
        prepare_environment(
            job, minimum_free_bytes=args.min_free_gib * 2**30,
            minimum_python=(3, 11), python_check=CUDA_CHECK,
        )
    except (JobError, OSError, ValueError, csv.Error) as error:
        sys.stderr.buffer.write(job.stdout + job.stderr)
        print(f"UCR bootstrap: {error}", file=sys.stderr)
        return 1

    sys.stderr.buffer.write(job.stderr + job.stdout)
    print("Verify access to the GPU inside a Slurm allocation.", file=sys.stderr)
    print("Set the job's requirements path and append its Python arguments to argv.",
          file=sys.stderr)
    print(json.dumps(job_options | {"argv": [str(root / ".venv/bin/python")]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
