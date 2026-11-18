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

        if relative_path(image.image_path) == ".":
            raise ValueError(f"Invalid image file reference: {image.image_path!r}")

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
    # Hold exact groups for label review without approving exclusions.
    if decisions:
        raise ValueError("Applying review decisions requires revision and review context")

    adjacency: dict[str, set[str]] = defaultdict(set)
    edges: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    run_ids: set[str] = set()

    for candidate in candidates:
        if candidate.method != "sha256":
            raise ValueError("Only SHA-256 candidates are supported")

        left, right = candidate.left_image_id, candidate.right_image_id

        if any(not isinstance(value, str) or not value.strip() for value in (left, right)):
            raise ValueError("Candidate image IDs must be nonempty strings")

        if left == right or candidate.distance is not None:
            raise ValueError("Exact candidates require distinct images and no distance")

        if not isinstance(candidate.run_id, str) or not candidate.run_id.strip():
            raise ValueError("Candidates require a run ID")

        run_ids.add(candidate.run_id)

        if len(run_ids) > 1:
            raise ValueError("Exact components require candidates from a single snapshot run")

        adjacency[left].add(right)
        adjacency[right].add(left)
        edge = (*sorted((left, right)), candidate.run_id)
        edges[edge[0]].add(edge)

    by_image: dict[str, list[Annotation]] = defaultdict(list)
    annotation_ids: set[str] = set()

    for annotation in annotations:
        if annotation.annotation_id in annotation_ids:
            raise ValueError(f"Duplicate annotation ID: {annotation.annotation_id!r}")

        annotation_ids.add(annotation.annotation_id)
        by_image[annotation.image_id].append(annotation)

    revision = stable_id(
        "duplicate-annotation-revision-v1",
        json.dumps(
            [asdict(row) for row in sorted(annotations, key=lambda row: row.annotation_id)],
            sort_keys=True,
            separators=(",", ":"),
        ),
    )

    results: list[DuplicateDecision] = []
    actions: list[ImageDecision] = []
    reviews: list[ReviewItem] = []
    visited: set[str] = set()

    for start in sorted(adjacency):
        if start in visited:
            continue

        pending = [start]
        members: set[str] = set()

        while pending:
            current = pending.pop()

            if current in members:
                continue

            members.add(current)
            visited.add(current)
            pending.extend(adjacency[current] - members)

        image_ids = tuple(sorted(members))
        evidence = stable_id(
            _IMPLEMENTATION,
            "candidate-component",
            json.dumps(sorted(edge for member in members for edge in edges[member])),
            revision,
        )

        labels = [by_image[image_id] for image_id in image_ids]
        # Missing labels cannot establish either agreement or a conflict.
        present = [rows for rows in labels if rows]
        geometry = [sorted(row.bbox_xyxy for row in rows) for rows in present]
        conflict = bool(geometry) and any(boxes != geometry[0] for boxes in geometry[1:])
        mapped = [
            sorted((row.target_class, row.bbox_xyxy) for row in rows)
            for rows in present
            if all(row.target_class is not None for row in rows)
        ]
        conflict = conflict or (bool(mapped) and any(rows != mapped[0] for rows in mapped[1:]))

        reason = (
            "Label geometry, object counts or mapped classes differ; review required. "
            if conflict
            else "Label agreement and completeness are unverified; review required. "
        ) + "No representative or exclusion is approved."

        review_id = stable_id("duplicate-review", evidence)
        decision_id = stable_id("duplicate-hold", evidence)

        reviews.append(
            ReviewItem(
                review_id,
                "exact_duplicates",
                image_ids,
                tuple(sorted(row.annotation_id for rows in labels for row in rows)),
                evidence,
                revision,
                reason,
            )
        )
        results.append(
            DuplicateDecision(
                decision_id, image_ids, "unresolved", None, conflict, reason, evidence
            )
        )
        actions.extend(
            ImageDecision(image_id, "hold", reason, decision_id) for image_id in image_ids
        )

    return results, actions, reviews
