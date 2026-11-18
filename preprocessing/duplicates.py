import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .contracts import (
    Annotation,
    DuplicateCandidate,
    DuplicateDecision,
    ImageDecision,
    ImageRecord,
    Issue,
    ReviewDecision,
    ReviewItem,
    issue,
)
from .utils import relative_path, stable_id

_IMPLEMENTATION = "exact-duplicates-v1"


def find_candidates(
    root: Path, images: list[ImageRecord], max_phash_distance: int
) -> tuple[list[DuplicateCandidate], list[Issue]]:
    # Find exact pairs from recorded hashes; pHash is deferred.
    seen: set[str] = set()

    for image in images:
        if not isinstance(image.image_id, str) or not image.image_id.strip():
            raise ValueError("Image IDs must be nonempty strings")

        if image.image_id in seen:
            raise ValueError(f"Duplicate image ID: {image.image_id!r}")

        seen.add(image.image_id)

        if not isinstance(image.dataset_id, str) or not image.dataset_id.strip():
            raise ValueError(f"Missing dataset ID for {image.image_id!r}")

        relative_path(image.image_path)

    ordered = sorted(images, key=lambda image: image.image_id)
    groups: dict[str, list[str]] = defaultdict(list)
    issues: list[Issue] = []

    for image in ordered:
        digest = image.image_hash

        if digest is None:
            code = "missing_image_hash"
        elif not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            code = "invalid_image_hash"
        else:
            groups[digest.lower()].append(image.image_id)
            continue

        issues.append(
            issue(
                "exact_duplicates",
                code,
                image.image_path,
                "No usable recorded SHA-256; image skipped from exact comparison.",
                image_id=image.image_id,
            )
        )

    # Invalid nontext hashes have no usable digest; record their type in JSON.
    snapshot = []

    for image in ordered:
        row = asdict(image)

        if image.image_hash is not None and not isinstance(image.image_hash, str):
            kind = type(image.image_hash)
            row["image_hash"] = {"invalid_type": f"{kind.__module__}.{kind.__qualname__}"}

        snapshot.append(row)

    # Bind selection, original evidence, skipped coverage and code to each run.
    metadata = {
        "implementation": _IMPLEMENTATION,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "algorithm": "sha256",
        "pair_policy": "smallest_id_star",
        "images": snapshot,
        "selected_count": len(ordered),
        "skipped_count": len(issues),
    }
    run_id = stable_id(json.dumps(metadata, sort_keys=True, separators=(",", ":")))

    candidates = [
        DuplicateCandidate(members[0], member, "sha256", None, run_id)
        for members in groups.values()
        for member in members[1:]
    ]
    candidates.sort(key=lambda candidate: (candidate.left_image_id, candidate.right_image_id))

    return candidates, issues


def resolve_candidates(
    candidates: list[DuplicateCandidate],
    annotations: list[Annotation],
    decisions: list[ReviewDecision],
) -> tuple[list[DuplicateDecision], list[ImageDecision], list[ReviewItem]]:
    # Review implementation follows in a separate coherent patch.
    raise NotImplementedError
