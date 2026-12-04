import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from .inference import prepare_evaluation_slurm_job


def _run_evaluation(args):
    output = os.environ.get("LATAM_JOB_OUTPUT")
    if not output:
        raise ValueError("LATAM_JOB_OUTPUT is required for a Slurm inference attempt")
    if not Path(output).is_absolute():
        raise ValueError("LATAM_JOB_OUTPUT must be an absolute path")
    if args.fold_index < 0:
        raise ValueError("fold index must be nonnegative")
    if not re.fullmatch(r"[0-9a-f]{64}", args.release_sha256):
        raise ValueError("release SHA-256 must be a lowercase digest")
    if not args.device or (
        args.device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device)
    ):
        raise ValueError("device must be cpu or an explicit CUDA device")

    from .cli import main as experiment_main

    experiment_main(
        [
            "evaluate-fold",
            "--config",
            args.config,
            "--release",
            args.release,
            "--release-sha256",
            args.release_sha256,
            "--fold-index",
            str(args.fold_index),
            "--output",
            str(Path(output) / "evaluation"),
            "--device",
            args.device,
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="latam-fold-slurm")
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package", help="Prepare a Slurm package for fold evaluation")
    package.add_argument("--request", required=True, type=Path)
    package.add_argument("--output", required=True, type=Path)

    run = commands.add_parser("run", help="Run evaluate-fold in the Slurm job output directory")
    run.add_argument("--config", required=True)
    run.add_argument("--release", required=True)
    run.add_argument("--release-sha256", required=True)
    run.add_argument("--fold-index", required=True, type=int)
    run.add_argument("--device", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "package":
            result = prepare_evaluation_slurm_job(args.request, args.output)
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
            _run_evaluation(args)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"{args.command.capitalize()} failed: {error}\n")


if __name__ == "__main__":
    main()
