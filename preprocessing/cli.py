import argparse
import json
import logging
from pathlib import Path

from .runner import run_inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only, resumable road-user source inventory")
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser(
        "inventory", help="Inspect configured sources without modification"
    )
    inventory.add_argument("--root", required=True, type=Path)
    inventory.add_argument("--config", required=True, type=Path)
    inventory.add_argument("--output", required=True, type=Path)
    inventory.add_argument("--resume", action="store_true")
    inventory.add_argument(
        "--limit", type=int, help="Pilot limit per dataset, stratified by original split"
    )
    inventory.add_argument("--phash-distance", type=int, default=None)
    inventory.add_argument("--chunk-size", type=int, default=256)
    inventory.add_argument("--max-candidates", type=int, default=2_000_000)
    inventory.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        result = run_inventory(
            args.root,
            args.config,
            args.output,
            resume=args.resume,
            limit=args.limit,
            max_phash_distance=args.phash_distance,
            chunk_size=args.chunk_size,
            max_candidates=args.max_candidates,
            progress=not args.no_progress,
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
                    "source_bytes_preserved",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
