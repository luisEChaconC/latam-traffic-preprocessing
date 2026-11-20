import argparse
import json
import logging
from pathlib import Path

from .runner import run_inventory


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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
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
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Inventory failed: {exc}\n")

    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "state",
                    "images",
                    "annotations",
                    "issues",
                    "scope",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
