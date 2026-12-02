import argparse
import json
from subprocess import CalledProcessError

from .dataset_partitions import create_dataset_partitions
from .evaluation import run_baseline, verify_run
from .explainability import explain_cases
from .inference import capture_predictions
from .inputs import digest, load_config, read_json, validate_inputs
from .regional import run_regional_stage
from .scientific_evaluation import run_scientific_evaluation
from .training import run_scientific_training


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
    explain = commands.add_parser("explain", help="Explain explicitly selected validation cases")
    explain.add_argument("--run", required=True)
    explain.add_argument("--method", choices=("gradcam", "lime"), default="gradcam")
    explain.add_argument("--kind", choices=("tp", "fp", "fn"))
    explain.add_argument("--limit", type=int)
    explain.add_argument("--case-id", action="append", default=[])
    explain.add_argument("--seed", type=int, default=0)
    explain.add_argument("--lime-samples", type=int, default=200)
    explain.add_argument("--lime-grid-size", type=int, default=8)
    explain.add_argument("--lime-kernel-width", type=float, default=0.25)
    explain.add_argument("--lime-ridge-alpha", type=float, default=1.0)
    explain.add_argument("--lime-top-features", type=int, default=8)
    explain.add_argument("--lime-association-iou", type=float, default=0.5)
    partition_datasets = commands.add_parser(
        "partition-datasets",
        help="Assign whole datasets to provisional scientific partitions",
    )
    partition_datasets.add_argument("--root", required=True)
    partition_datasets.add_argument("--manifest", required=True)
    partition_datasets.add_argument("--assignments", required=True)
    partition_datasets.add_argument("--output", required=True)
    evaluate_fold = commands.add_parser(
        "evaluate-fold",
        help="Evaluate the pretrained reference on a Development validation fold",
    )
    evaluate_fold.add_argument("--config", required=True)
    evaluate_fold.add_argument("--release", required=True)
    evaluate_fold.add_argument("--release-sha256", required=True)
    evaluate_fold.add_argument("--fold-index", type=int, required=True)
    evaluate_fold.add_argument("--output", required=True)
    evaluate_fold.add_argument("--device", required=True)
    evaluate_fold.add_argument("--code-ref", help="Source revision for an installed build")
    train_fold = commands.add_parser(
        "train-fold",
        help="Train a model on a Development fold and monitor its validation set",
    )
    train_fold.add_argument("--config", required=True)
    train_fold.add_argument("--release", required=True)
    train_fold.add_argument("--release-sha256", required=True)
    train_fold.add_argument("--fold-index", type=int, required=True)
    train_fold.add_argument("--output", required=True)
    train_fold.add_argument("--device", required=True)
    train_fold.add_argument("--resume", action="store_true")
    regional = commands.add_parser(
        "regional-experiment",
        help="Run one stage of the provisional regional experiment",
    )
    regional.add_argument("stage", choices=("development", "train", "regional"))
    for name in ("config", "partition", "output", "device"):
        regional.add_argument(f"--{name}", required=True)
    regional.add_argument("--epochs", type=int)
    regional.add_argument("--validation")
    args = parser.parse_args(argv)

    try:
        if args.command == "regional-experiment":
            print(
                run_regional_stage(
                    load_config(args.config),
                    args.partition,
                    args.output,
                    args.stage,
                    device=args.device,
                    epochs=args.epochs,
                    validation=args.validation,
                )
            )
        elif args.command == "partition-datasets":
            print(
                json.dumps(
                    create_dataset_partitions(
                        args.root, args.manifest, args.assignments, args.output
                    ),
                    sort_keys=True,
                )
            )
        elif args.command == "verify":
            print(json.dumps(verify_run(args.run), sort_keys=True))
        elif args.command == "explain":
            parameters = None

            if args.method == "lime":
                parameters = {
                    "num_samples": args.lime_samples,
                    "grid_size": args.lime_grid_size,
                    "kernel_width": args.lime_kernel_width,
                    "ridge_alpha": args.lime_ridge_alpha,
                    "top_features": args.lime_top_features,
                    "association_iou": args.lime_association_iou,
                }

            print(
                explain_cases(
                    args.run,
                    kind=args.kind,
                    limit=args.limit,
                    case_ids=args.case_id,
                    method=args.method,
                    seed=args.seed,
                    parameters=parameters,
                )
            )
        elif args.command == "evaluate-fold":
            config = load_config(args.config)
            print(
                run_scientific_evaluation(
                    config,
                    args.output,
                    release_path=args.release,
                    expected_release_sha256=args.release_sha256,
                    fold_index=args.fold_index,
                    configuration_path=args.config,
                    configuration_sha256=digest(args.config),
                    device=args.device,
                    code_ref=args.code_ref,
                )
            )
        elif args.command == "train-fold":
            print(
                run_scientific_training(
                    read_json(args.config),
                    args.output,
                    release_path=args.release,
                    release_sha256=args.release_sha256,
                    fold_index=args.fold_index,
                    configuration_path=args.config,
                    configuration_sha256=digest(args.config),
                    device=args.device,
                    resume=args.resume,
                )
            )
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
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        CalledProcessError,
    ) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
