import argparse
import json
import logging
import os
import webbrowser
from pathlib import Path

from .correction_run import (
    apply_correction_cvat_return_review,
    apply_correction_run,
    export_correction_archive_run,
    export_correction_cvat_request,
    export_correction_cvat_return_review,
    export_correction_run,
    invalidate_correction_downstream,
    restore_correction_application,
)
from .cvat_exchange import export_edit_request, import_edited_annotations
from .duplicate_preferences import apply_exact_duplicate_selections
from .duplicate_review import export_duplicate_review
from .runner import run_inventory, run_prelabel, run_provisional_pipeline
from .scene_review_application import apply_scene_review
from .scene_slurm import prepare_scene_slurm_job
from .scenes import extract_scene_features, run_scene_grouping
from .slurm import prepare_slurm_job, request_from_dict
from .viewers.scene_review_viewer.scene_review_viewer import export_scene_review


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
    inventory.add_argument(
        "--config",
        type=Path,
        help="Central sources YAML (default: discover child sources.yaml files)",
    )
    inventory.add_argument("--output", required=True, type=Path)
    inventory.add_argument("--resume", action="store_true")
    inventory.add_argument("--taxonomy", type=Path)
    inventory.add_argument("--mapping-rules", type=Path)
    inventory.add_argument(
        "--limit", type=int, help="Pilot limit per dataset, stratified by original split"
    )
    inventory.add_argument("--phash-distance", type=int, default=None)
    inventory.add_argument("--max-candidates", type=int, default=2_000_000)
    prelabel = commands.add_parser(
        "prelabel", help="Generate prelabels for configured datasets"
    )
    prelabel_slurm = commands.add_parser(
        "prelabel-slurm",
        help="Generate prelabels under the current shared Slurm job output directory",
    )
    prelabel_fields = (
        "root",
        "sources",
        "images",
        "annotations",
        "taxonomy",
        "mapping-rules",
        "model-mapping",
        "checkpoint",
    )
    for command in (prelabel, prelabel_slurm):
        for name in prelabel_fields:
            command.add_argument(f"--{name}", required=True, type=Path)
        command.add_argument("--device", default="cpu" if command is prelabel else "cuda")
        command.add_argument("--imgsz", type=int, default=1280)
        command.add_argument("--confidence", type=float, default=0.50)
        command.add_argument("--nms-iou", type=float, default=0.50)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--limit-per-dataset", type=int, default=1000)
    prelabel.add_argument("--output", required=True, type=Path)
    prelabel.add_argument("--resume", action="store_true")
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
    provisional.add_argument(
        "--correction-application",
        type=Path,
        help="Completed, fully reviewed correction application directory",
    )
    provisional.add_argument(
        "--prelabel-run",
        type=Path,
        help="Completed prelabel run directory containing artifacts/",
    )
    provisional.add_argument("--copy-images", action="store_true")
    correction_export = commands.add_parser(
        "correction-review-export",
        help="Generate correction proposals and export the local review viewer",
    )
    for name in ("root", "images", "annotations", "policy", "output"):
        correction_export.add_argument(f"--{name}", required=True, type=Path)
    correction_export.add_argument("--base-annotations-ref", required=True)
    correction_export.add_argument(
        "--title",
        default="Revisión de correcciones",
    )
    correction_archive_export = commands.add_parser(
        "correction-archive-review-export",
        help="Generate correction proposals directly from configured YOLO ZIP archives",
    )
    for name in ("root", "sources", "mapping-rules", "taxonomy", "policy", "output"):
        correction_archive_export.add_argument(f"--{name}", required=True, type=Path)
    correction_archive_export.add_argument(
        "--title",
        default="Revisión de correcciones",
    )
    correction_archive_export.add_argument(
        "--pilot-control-decisions",
        type=Path,
        help="Include read-only image controls from the pilot decisions CSV",
    )
    correction_apply = commands.add_parser(
        "correction-review-apply",
        help="Apply reviewed decisions and publish a correction revision",
    )
    correction_cvat_request = commands.add_parser(
        "correction-cvat-request",
        help="Create a CVAT edit request from explicit edit decisions",
    )
    correction_cvat_return_review = commands.add_parser(
        "correction-cvat-return-review",
        help="Create a local review viewer for a validated CVAT return",
    )
    for name in ("run", "validated-edit", "output"):
        correction_cvat_return_review.add_argument(
            f"--{name}", required=True, type=Path
        )
    correction_cvat_return_apply = commands.add_parser(
        "correction-cvat-return-apply",
        help="Apply explicitly accepted CVAT return reviews",
    )
    for name in ("review", "decisions", "output"):
        correction_cvat_return_apply.add_argument(
            f"--{name}", required=True, type=Path
        )
    correction_restore = commands.add_parser(
        "correction-restore",
        help="Restore the base annotations of an applied correction",
    )
    for name in ("application", "output"):
        correction_restore.add_argument(f"--{name}", required=True, type=Path)
    correction_restore.add_argument("--actor", required=True)
    correction_restore.add_argument("--reason", required=True)
    correction_invalidate = commands.add_parser(
        "correction-invalidate-downstream",
        help="Mark explicitly named downstream artifacts stale after a correction revision",
    )
    correction_invalidate.add_argument("--revision", required=True, type=Path)
    correction_invalidate.add_argument(
        "--downstream",
        required=True,
        action="append",
        type=Path,
        help=(
            "Downstream output directory or run.json, selection.json, "
            "or export.json; repeat as needed"
        ),
    )
    for name in ("run", "decisions", "mapping", "output"):
        correction_cvat_request.add_argument(f"--{name}", required=True, type=Path)
    for name in ("run", "decisions", "output"):
        correction_apply.add_argument(f"--{name}", required=True, type=Path)
    duplicate_export = commands.add_parser(
        "duplicate-review-export",
        help="Export an exact-duplicate label review viewer from a completed inventory run",
    )
    duplicate_export.add_argument("--root", required=True, type=Path)
    duplicate_export.add_argument("--run", required=True, type=Path)
    duplicate_export.add_argument("--output", required=True, type=Path)
    duplicate_export.add_argument("--preferences", type=Path)
    duplicate_export.add_argument(
        "--open", action="store_true", help="Open the exported local viewer in a browser"
    )
    duplicate_apply = commands.add_parser(
        "duplicate-review-apply",
        help="Apply downloaded exact-duplicate label preferences to a derived revision",
    )
    duplicate_apply.add_argument("--root", required=True, type=Path)
    duplicate_apply.add_argument("--bundle", required=True, type=Path)
    duplicate_apply.add_argument("--preferences", required=True, type=Path)
    duplicate_apply.add_argument("--output", required=True, type=Path)
    extract = commands.add_parser("scene-extract", help="Extract reusable scene embeddings")
    group = commands.add_parser("scene-group", help="Group retained images using saved embeddings")
    review = commands.add_parser(
        "scene-review-export", help="Export a local scene review viewer and decision bundle"
    )

    apply = commands.add_parser("scene-review-apply", help="Apply scene review decisions")
    for name in ("base", "bundle", "decisions", "output"):
        apply.add_argument(f"--{name}", required=True, type=Path)

    for command in (extract, group):
        for name in ("manifest", "selection", "output"):
            command.add_argument(f"--{name}", required=True, type=Path)

    for name in ("root", "weights"):
        extract.add_argument(f"--{name}", required=True, type=Path)

    for name in ("model", "weights-sha256", "model-revision"):
        extract.add_argument(f"--{name}", required=True)

    extract.add_argument("--model-source", type=Path)
    extract.add_argument("--device", default="cpu")
    extract.add_argument("--batch-size", type=int, default=16)
    group.add_argument("--features", required=True, type=Path)
    for name in ("root", "manifest", "selection", "grouping", "output"):
        review.add_argument(f"--{name}", required=True, type=Path)
    review.add_argument("--title", default="Revisión de escenas")

    for name in ("min-cluster-size", "min-samples", "control-count"):
        group.add_argument(f"--{name}", required=True, type=int)

    for name in ("weak-membership", "max-group-radius", "neighbor-distance"):
        group.add_argument(f"--{name}", required=True, type=float)

    group.add_argument("--cache", type=Path)
    group.add_argument("--duplicates", type=Path)
    group.add_argument("--jobs", type=int, default=1)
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
    slurm_package = commands.add_parser(
        "slurm-package", help="Generate a portable manual Slurm job package"
    )
    slurm_package.add_argument("--request", required=True, type=Path)
    slurm_package.add_argument("--output", required=True, type=Path)
    scene_slurm_package = commands.add_parser(
        "scene-slurm-package",
        help="Generate a scene job package using the shared Python environment",
    )
    scene_slurm_package.add_argument("--request", required=True, type=Path)
    scene_slurm_package.add_argument("--output", required=True, type=Path)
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
        elif args.command in {"prelabel", "prelabel-slurm"}:
            if args.command == "prelabel":
                output = args.output
                resume = args.resume
            else:
                job_output = os.environ.get("LATAM_JOB_OUTPUT")
                if not job_output:
                    parser.error("prelabel-slurm requires LATAM_JOB_OUTPUT")
                output = Path(job_output) / "prelabel"
                resume = False

            result = run_prelabel(
                args.root,
                args.sources,
                args.images,
                args.annotations,
                args.taxonomy,
                args.mapping_rules,
                args.model_mapping,
                args.checkpoint,
                output,
                resume=resume,
                device=args.device,
                imgsz=args.imgsz,
                confidence=args.confidence,
                nms_iou=args.nms_iou,
                batch_size=args.batch_size,
                limit_per_dataset=args.limit_per_dataset,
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
                prelabel_run=args.prelabel_run,
                correction_application=args.correction_application,
            )
        elif args.command == "correction-review-export":
            result = export_correction_run(
                args.root,
                args.images,
                args.annotations,
                args.policy,
                args.output,
                base_annotations_ref=args.base_annotations_ref,
                title=args.title,
            )
        elif args.command == "correction-archive-review-export":
            result = export_correction_archive_run(
                args.root,
                args.sources,
                args.mapping_rules,
                args.taxonomy,
                args.policy,
                args.output,
                title=args.title,
                pilot_control_decisions_path=args.pilot_control_decisions,
            )
        elif args.command == "correction-review-apply":
            result = apply_correction_run(
                args.run,
                args.decisions,
                args.output,
            )
        elif args.command == "duplicate-review-export":
            default_preferences = args.output.parent / f"{args.output.name}-preferences.csv"
            preferences = args.preferences or default_preferences
            result = export_duplicate_review(
                args.root,
                args.run,
                args.output,
                preferences,
            )
            if args.open:
                try:
                    result["browser_opened"] = webbrowser.open(
                        Path(result["index"]).resolve().as_uri()
                    )
                except webbrowser.Error:
                    result["browser_opened"] = False
        elif args.command == "duplicate-review-apply":
            result = {
                "application": str(
                    apply_exact_duplicate_selections(
                        args.root,
                        args.bundle,
                        args.preferences,
                        args.output,
                    )
                )
            }
        elif args.command == "scene-extract":
            extract_scene_features(
                args.root,
                args.manifest,
                args.selection,
                args.output,
                model=args.model,
                weights=args.weights,
                weights_sha256=args.weights_sha256,
                model_revision=args.model_revision,
                model_source=args.model_source,
                device=args.device,
                batch_size=args.batch_size,
            )
            result = {"features": str(args.output / "features.json")}
        elif args.command == "scene-group":
            revision = run_scene_grouping(
                args.manifest,
                args.selection,
                args.features,
                args.output,
                min_cluster_size=args.min_cluster_size,
                min_samples=args.min_samples,
                weak_membership=args.weak_membership,
                max_group_radius=args.max_group_radius,
                neighbor_distance=args.neighbor_distance,
                control_count=args.control_count,
                jobs=args.jobs,
                cache=args.cache,
                duplicates=args.duplicates,
            )
            result = {"revision": revision}
        elif args.command == "scene-review-apply":
            result = apply_scene_review(args.base, args.bundle, args.decisions, args.output)
        elif args.command == "scene-review-export":
            result = export_scene_review(
                args.root,
                args.manifest,
                args.selection,
                args.grouping,
                args.output,
                title=args.title,
            )
        
        elif args.command == "correction-cvat-request":
            request_path = export_correction_cvat_request(
                args.run,
                args.decisions,
                args.mapping,
                args.output,
            )
            result = {"request": str(request_path)}
        elif args.command == "correction-cvat-return-review":
            result = export_correction_cvat_return_review(
                args.run,
                args.validated_edit,
                args.output,
            )
        elif args.command == "correction-cvat-return-apply":
            result = apply_correction_cvat_return_review(
                args.review,
                args.decisions,
                args.output,
            )
        elif args.command == "correction-restore":
            result = restore_correction_application(
                args.application,
                args.output,
                actor=args.actor,
                reason=args.reason,
            )
        elif args.command == "correction-invalidate-downstream":
            result = invalidate_correction_downstream(
                args.revision,
                args.downstream,
            )
        elif args.command == "cvat-export":
            result = {"exchange_manifest": str(export_edit_request(args.request, args.output))}
        elif args.command == "cvat-import":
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
        elif args.command == "slurm-package":
            request = request_from_dict(json.loads(args.request.read_text(encoding="utf-8")))
            package = prepare_slurm_job(request, args.output)
            result = {
                "directory": str(package.directory),
                "batch_script": str(package.batch_script),
                "helper_script": str(package.helper_script),
                "readme": str(package.readme),
            }
        elif args.command == "scene-slurm-package":
            request = request_from_dict(json.loads(args.request.read_text(encoding="utf-8")))
            package = prepare_scene_slurm_job(request, args.output)
            result = {
                "directory": str(package.directory),
                "batch_script": str(package.batch_script),
                "helper_script": str(package.helper_script),
                "readme": str(package.readme),
            }
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"{args.command.capitalize()} failed: {exc}\n")

    if args.command == "inventory":
        result = {key: result[key] for key in ("state", "images", "annotations", "issues", "scope")}

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
