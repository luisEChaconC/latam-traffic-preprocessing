import hashlib
import json
from collections import Counter, defaultdict
from importlib.metadata import version

from .contracts import (
    DuplicateDecision,
    ImageDecision,
    ImageRecord,
    Issue,
    ReviewItem,
    SceneAssignment,
    SceneEmbeddingRow,
    issue,
)
from .scene_features import DIMENSIONS, MEAN, STD, extract, load_encoder
from .storage import read_records, write_json, write_records
from .utils import stable_id


def scene_id_for(image_ids):
    members = sorted(image_ids)

    if not members or len(set(members)) != len(members) or any(not member for member in members):
        raise ValueError("Scene membership requires unique, nonempty image IDs")

    return "scene-v1-" + stable_id("scene-v1", *members)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retained_images(manifest, selection):
    images = {}

    for row in read_records(manifest, ImageRecord):
        if not row.image_id.strip() or row.image_id in images:
            raise ValueError("Manifest image IDs must be nonempty and unique")
        images[row.image_id] = row

    decisions = {}

    for row in read_records(selection, ImageDecision):
        if row.image_id in decisions or row.action not in ("retain", "exclude", "hold"):
            raise ValueError("Selection must contain unique IDs and valid actions")
        if not row.decision_ref.strip():
            raise ValueError("Selection decisions must have evidence references")
        decisions[row.image_id] = row.action

    if images.keys() != decisions.keys():
        raise ValueError("Selection must cover exactly the supplied manifest")

    return [images[key] for key in sorted(images) if decisions[key] == "retain"]


def extract_scene_features(
    root,
    manifest,
    selection,
    output,
    *,
    model,
    weights,
    weights_sha256,
    model_revision,
    model_source=None,
    device="cpu",
    batch_size=16,
):
    import numpy as np

    if model not in DIMENSIONS or not model_revision.strip() or batch_size < 1:
        raise ValueError("Expected a supported model, model revision and positive batch size")

    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Feature output must be outside the source root")

    images = retained_images(manifest, selection)
    inputs = {"manifest": file_digest(manifest), "selection": file_digest(selection)}
    encoder = load_encoder(model, weights, weights_sha256, model_source, model_revision, device)
    output.mkdir()
    ids, vectors, failures, hashes = extract(
        root,
        images,
        encoder,
        DIMENSIONS[model],
        batch_size,
        device,
    )

    np.save(output / "embeddings.npy", vectors, allow_pickle=False)
    index = output / "embedding_index.parquet"
    write_records(
        index,
        (SceneEmbeddingRow(key, pos, hashes[key]) for pos, key in enumerate(ids)),
        SceneEmbeddingRow,
    )
    write_json(
        output / "features.json",
        {
            "schema_version": 1,
            "inputs": inputs,
            "model": model,
            "model_revision": model_revision,
            "weights_sha256": weights_sha256,
            "device": device,
            "batch_size": batch_size,
            "preprocessing": {
                "profile": "exif-rgb-letterbox-bilinear-v1",
                "size": 224,
                "mean": list(MEAN),
                "std": list(STD),
                "padding": "zero-after-normalization",
            },
            "versions": {p: version(p) for p in ("numpy", "torch", "torchvision", "Pillow")},
            "dtype": "float32",
            "dimension": DIMENSIONS[model],
            "embeddings_sha256": file_digest(output / "embeddings.npy"),
            "index_sha256": file_digest(index),
            "failures": failures,
        },
    )


def _cluster(vectors, min_cluster_size, min_samples, jobs, cache):
    import numpy as np
    from hdbscan import HDBSCAN
    from joblib import Memory

    if len(vectors) < min_cluster_size or len(vectors) <= min_samples:
        return np.full(len(vectors), -1), np.zeros(len(vectors))

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        algorithm="boruvka_kdtree",
        cluster_selection_method="eom",
        cluster_selection_epsilon=0.0,
        allow_single_cluster=False,
        approx_min_span_tree=True,
        core_dist_n_jobs=jobs,
        memory=Memory(str(cache) if cache else None, verbose=0),
    )
    labels = clusterer.fit_predict(vectors.astype(np.float64))
    return labels, clusterer.probabilities_


def run_scene_grouping(
    manifest,
    selection,
    features,
    output,
    *,
    min_cluster_size,
    min_samples,
    weak_membership,
    max_group_radius,
    neighbor_distance,
    control_count,
    jobs=1,
    cache=None,
    duplicates=None,
):
    import numpy as np
    from scipy.spatial import cKDTree

    if cache is not None and any(
        cache.resolve().is_relative_to(path.resolve()) for path in (features, output)
    ):
        raise ValueError("Grouping cache must be outside the feature and output directories")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Destination already exists: {output}")

    if min_cluster_size < 2 or min_samples < 1 or jobs < 1 or control_count < 0:
        raise ValueError("Invalid grouping counts")
    if not 0 <= weak_membership <= 1 or not all(
        0 <= value <= 2 for value in (max_group_radius, neighbor_distance)
    ):
        raise ValueError("Invalid review thresholds")

    images = retained_images(manifest, selection)
    metadata_path = features / "features.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    path = features / "embeddings.npy"
    index = features / "embedding_index.parquet"
    expected = {"manifest": file_digest(manifest), "selection": file_digest(selection)}

    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_version") != 1
        or metadata.get("inputs") != expected
        or metadata.get("embeddings_sha256") != file_digest(path)
        or metadata.get("index_sha256") != file_digest(index)
        or not isinstance(metadata.get("failures"), dict)
    ):
        raise ValueError("Embeddings do not match the pinned inputs")

    rows = list(read_records(index, SceneEmbeddingRow))
    if any(row.row_index != pos for pos, row in enumerate(rows)):
        raise ValueError("Embedding index must match matrix row order")

    ids = [row.image_id for row in rows]
    failures = metadata["failures"]
    hashes = {row.image_id: row.image_sha256 for row in rows}
    if (
        ids != sorted(set(ids))
        or set(ids) != hashes.keys()
        or set(ids) & failures.keys()
        or set(ids) | failures.keys() != {row.image_id for row in images}
        or any(code not in ("unreadable", "changed_content") for code in failures.values())
        or any(
            row.image_id in hashes and row.image_hash not in (None, hashes[row.image_id])
            for row in images
        )
    ):
        raise ValueError("Embeddings must account for every retained image exactly once")

    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    dimension = DIMENSIONS.get(str(metadata.get("model")))
    if (
        dimension is None
        or dimension != metadata.get("dimension")
        or vectors.shape != (len(ids), dimension)
        or vectors.dtype != np.float32
    ):
        raise ValueError("Invalid embedding dimensions or dtype")

    for start in range(0, len(vectors), 1024):
        norms = np.linalg.norm(vectors[start : start + 1024], axis=1)
        if not np.allclose(norms, 1, atol=1e-5, rtol=0):
            raise ValueError("Expected finite L2 normalized embeddings")

    labels, strengths = _cluster(vectors, min_cluster_size, min_samples, jobs, cache)
    groups = defaultdict(list)
    evidence = {key: {"reason": val} for key, val in failures.items()}

    for index, (key, label, strength) in enumerate(zip(ids, labels, strengths, strict=True)):
        evidence[key] = {"membership_strength": float(strength)}
        if label < 0:
            evidence[key]["reason"] = "noise"
        else:
            groups[int(label)].append(index)

    memberships, centers, flags, neighbors, by_image = {}, [], defaultdict(set), {}, {}

    for indexes in groups.values():
        members = [ids[i] for i in indexes]
        group = scene_id_for(members)
        memberships[group] = members
        points = vectors[indexes]
        center = points.mean(axis=0)
        centers.append(center)
        by_image.update(dict.fromkeys(members, group))

        if len(members) > 1 and np.linalg.norm(points - center, axis=1).max() > max_group_radius:
            flags[group].add("heterogeneity")
        if any(strengths[i] < weak_membership for i in indexes):
            flags[group].add("ambiguity")

    group_ids = list(memberships)
    if centers:
        tree = cKDTree(centers)
        distances, nearest = tree.query(centers, k=2)

        for i, group in enumerate(group_ids):
            candidates = [
                (int(j), d)
                for j, d in zip(nearest[i], distances[i], strict=True)
                if j != i and j < len(centers)
            ]
            if candidates and candidates[0][1] <= neighbor_distance:
                j = candidates[0][0]
                flags[group].add("possible_fragmentation")
                neighbors[group] = [group_ids[j]]

        for i, key in enumerate(ids):
            if labels[i] >= 0 and strengths[i] >= weak_membership:
                continue
            distances, nearest = tree.query(vectors[i], k=3)
            candidates = [
                {"scene_id": group_ids[j], "distance": float(distance)}
                for j, distance in zip(nearest, distances, strict=True)
                if j < len(group_ids)
                and distance <= neighbor_distance
                and group_ids[j] != by_image.get(key)
            ]
            if candidates:
                evidence[key]["alternative_groups"] = candidates

    by_hash = defaultdict(list)
    for key, digest in hashes.items():
        by_hash[digest].append(key)
    for members in by_hash.values():
        if len({by_image.get(key) for key in members}) > 1:
            for key in members:
                evidence[key]["contradiction"] = {
                    "reason": "exact_content_disagrees",
                    "content_sha256": hashes[key],
                }
                if key in by_image:
                    flags[by_image[key]].add("contradiction")

    duplicate_sha256 = None
    if duplicates is not None:
        duplicate_sha256 = file_digest(duplicates)
        for decision in read_records(duplicates, DuplicateDecision):
            members = sorted(set(decision.image_ids).intersection(evidence))
            if len({by_image.get(key) for key in members}) <= 1:
                continue
            for key in members:
                evidence[key].setdefault("duplicate_evidence", []).append(
                    {
                        "decision_id": decision.decision_id,
                        "reference": decision.evidence_ref,
                        "relationship": decision.relationship,
                    }
                )
                if key in by_image and decision.relationship == "exact_duplicate":
                    flags[by_image[key]].add("contradiction")

    controls = sorted(
        (group for group in memberships if not flags[group]),
        key=lambda group: stable_id("scene-control-v1", group),
    )[:control_count]
    for group in controls:
        flags[group].add("control_sample")

    method = f"hdbscan:{metadata['model']}"
    config = {
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "jobs": jobs,
        "metric": "euclidean",
        "algorithm": "boruvka_kdtree",
        "selection_method": "eom",
        "epsilon": 0.0,
        "allow_single_cluster": False,
        "approx_min_span_tree": True,
        "weak_membership": weak_membership,
        "max_group_radius": max_group_radius,
        "neighbor_distance": neighbor_distance,
        "control_count": control_count,
    }
    versions = {p: version(p) for p in ("hdbscan", "numpy", "scipy", "scikit-learn")}
    payload = {"images": evidence, "groups": memberships, "candidate_neighbors": neighbors}
    revision = stable_id(
        "scene-assignment-v1",
        file_digest(metadata_path),
        json.dumps(
            [config, versions, duplicate_sha256, payload, {k: sorted(v) for k, v in flags.items()}],
            sort_keys=True,
        ),
    )
    assignments, reviews, issues = [], [], []

    for row in images:
        key = row.image_id
        group = by_image.get(key)
        assignments.append(
            SceneAssignment(
                key,
                group,
                method,
                f"scene_evidence.json#images/{key}",
                "proposed" if group else "unresolved",
            )
        )
        if group is None:
            reason = evidence[key]["reason"]
            issues.append(issue("scenes", reason, row.image_path, reason, image_id=key))
            if reason == "noise":
                reviews.append(
                    ReviewItem(
                        stable_id(revision, key),
                        "scene",
                        (key,),
                        (),
                        key,
                        revision,
                        reason,
                    )
                )

    for group, reasons in sorted(flags.items()):
        if not reasons:
            continue
        for reason in sorted(reasons):
            reviews.append(
                ReviewItem(
                    stable_id(revision, group, reason),
                    "scene",
                    tuple(memberships[group]),
                    (),
                    group,
                    revision,
                    reason,
                )
            )

    output.mkdir()
    write_records(output / "scene_assignments.parquet", assignments, SceneAssignment)
    write_records(output / "scene_review_items.parquet", reviews, ReviewItem)
    write_records(output / "scene_issues.parquet", issues, Issue)
    write_json(output / "scene_evidence.json", payload)
    write_json(
        output / "scene_run.json",
        {
            "schema_version": 1,
            "state": "complete",
            "revision": revision,
            "input_sha256": {**expected, "duplicates": duplicate_sha256},
            "features_sha256": file_digest(metadata_path),
            "settings": config,
            "method": method,
            "versions": versions,
            "artifact_sha256": {p.name: file_digest(p) for p in sorted(output.iterdir())},
            "automatic_acceptance": "disabled_pending_audit",
            "counts": dict(Counter(row.review_state for row in assignments)),
        },
    )
    return revision
