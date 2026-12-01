import argparse
import json
import os
import traceback
from subprocess import CalledProcessError

from .evaluation import run_baseline, verify_run
from .inference import capture_predictions
from .inputs import load_config, validate_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(prog="latam-experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate explicit baseline inputs")
    validate.add_argument("--config", required=True)

    for name in ("infer", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--device", required=True)
        if name == "infer":
            command.add_argument("--split", choices=("val", "test"), required=True)

        else:
            command.add_argument("--code-ref", help="Source revision for an installed build")

    verify = commands.add_parser("verify", help="Recompute and verify a completed run")
    verify.add_argument("--run", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "verify":
            print(json.dumps(verify_run(args.run), sort_keys=True))
        else:
            config = load_config(args.config)

            if args.command == "validate":
                export = validate_inputs(config)
                print(
                    json.dumps(
                        {
                            "export_sha256": export.export_sha256,
                            "image_count": len(export.images),
                            "provisional": True,
                        }
                    )
                )
            elif args.command == "infer":
                capture_predictions(config, args.split, args.output, device=args.device)
            else:
                print(run_baseline(config, args.output, device=args.device, code_ref=args.code_ref))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, CalledProcessError) as error:
        if os.environ.get("LATAM_EXPERIMENT_TRACEBACK") == "1":
            traceback.print_exc()
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
