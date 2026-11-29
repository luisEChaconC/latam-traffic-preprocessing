import argparse
import json
import logging
from pathlib import Path

from .cvat_exchange import export_edit_request, import_edited_annotations
from .runner import run_inventory, run_provisional_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only inventory with whole-stage checkpoints",
        epilog=(
            "Resume requires one process and unchanged sources/config, taxonomy/rules, "
            "options/code/dependencies. "
            "These conditions are not checked automatically; changes require a new run directory."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser(
        "inventory", help="Inspect configured sources without modification", epilog=parser.epilog
    )
    inventory.add_argument("--root", required=True, type=Path)
    inventory.add_argument("--config", required=True, type=Path)
    inventory.add_argument("--output", required=True, type=Path)
    inventory.add_argument("--resume", action="store_true")
    inventory.add_argument("--taxonomy", type=Path)
    inventory.add_argument("--mapping-rules", type=Path)
    inventory.add_argument(
        "--limit", type=int, help="Pilot limit per dataset, stratified by original split"
    )
    inventory.add_argument("--phash-distance", type=int, default=None)
    inventory.add_argument("--max-candidates", type=int, default=2_000_000)
    provisional = commands.add_parser(
        "provisional", help="Select, assign saved random splits and export a provisional dataset"
    )
    provisional.add_argument("--root", required=True, type=Path)
    provisional.add_argument("--input-artifacts", required=True, type=Path)
    provisional.add_argument("--mapped-annotations", required=True, type=Path)
    provisional.add_argument("--taxonomy", required=True, type=Path)
    provisional.add_argument("--output", required=True, type=Path)
    provisional.add_argument("--seed", required=True, type=int)
    provisional.add_argument("--train-fraction", required=True, type=float)
    provisional.add_argument("--val-fraction", required=True, type=float)
    provisional.add_argument("--test-fraction", required=True, type=float)
    provisional.add_argument("--duplicate-application", type=Path)
    provisional.add_argument("--copy-images", action="store_true")
    cvat_export = commands.add_parser("cvat-export", help="Package explicit correction edit cases")
    cvat_export.add_argument("--request", required=True, type=Path)
    cvat_export.add_argument("--output", required=True, type=Path)
    cvat_import = commands.add_parser(
        "cvat-import", help="Validate returned edits without applying them"
    )
    cvat_import.add_argument("--return-zip", required=True, type=Path)
    cvat_import.add_argument("--exchange", required=True, type=Path)
    cvat_import.add_argument(
        "--current-base",
        required=True,
        type=Path,
        help="JSON reference with absolute path and sha256",
    )
    cvat_import.add_argument("--output", required=True, type=Path)
    cvat_import.add_argument("--import-revision", type=int, default=1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        if args.command == "inventory":
            result = run_inventory(
                args.root,
                args.config,
                args.output,
                resume=args.resume,
                taxonomy=args.taxonomy,
                mapping_rules=args.mapping_rules,
                limit=args.limit,
                max_phash_distance=args.phash_distance,
                max_candidates=args.max_candidates,
            )
        elif args.command == "provisional":
            result = run_provisional_pipeline(
                args.root,
                json.loads(args.input_artifacts.read_text(encoding="utf-8")),
                args.mapped_annotations,
                args.taxonomy,
                args.output,
                seed=args.seed,
                train_fraction=args.train_fraction,
                val_fraction=args.val_fraction,
                test_fraction=args.test_fraction,
                duplicate_application=args.duplicate_application,
                copy_images=args.copy_images,
            )
        elif args.command == "cvat-export":
            result = {"exchange_manifest": str(export_edit_request(args.request, args.output))}
        else:
            result = {
                "validated_edit": str(
                    import_edited_annotations(
                        args.return_zip,
                        args.exchange,
                        json.loads(args.current_base.read_text(encoding="utf-8")),
                        args.output,
                        import_revision=args.import_revision,
                    )
                )
            }
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"{args.command.capitalize()} failed: {exc}\n")

    if args.command == "inventory":
        result = {key: result[key] for key in ("state", "images", "annotations", "issues", "scope")}

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
