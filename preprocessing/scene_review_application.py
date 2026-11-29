import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .contracts import Issue, ReviewItem, SceneAssignment
from .scenes import file_digest, scene_id_for
from .storage import read_records, write_json, write_records
from .utils import stable_id
from .viewers.scene_review_viewer.scene_review_viewer import (
    _ARTIFACTS,
    _ASSETS,
    _json_bytes,
    scene_review_flags,
)

_HISTORY = "scene_application.json"


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return result


def _load(data):
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=invalid_constant
    )


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _replay(document, groups, flags, readable_unassigned, readable_images):
    touched, accepted = set(), set()
    operation_ids = set()
    for number, op in enumerate(document["operations"], 1):
        action, inputs = op["action"], op["input_scene_ids"]
        error = f"Invalid scene review operation {number}: {action}"
        _check(op["sequence"] == number and op["operation_id"] not in operation_ids, error)
        operation_ids.add(op["operation_id"])
        _check(all(key in groups for key in inputs), error)
        prior = [groups[key] for key in inputs]
        images = set(op["input_image_ids"])
        results = op["resulting_groups"]
        parts = [set(group["image_ids"]) for group in results]
        ids = [group["scene_id"] for group in results]
        _check(all(scene_id_for(part) == key for part, key in zip(parts, ids, strict=True)), error)
        _check(
            bool(images)
            and set(op["affected_image_ids"]) == images
            and set().union(*parts) == images
            and sum(map(len, parts)) == len(images)
            and all(key not in groups or key in inputs for key in ids)
            and op["reason"].strip(),
            error,
        )
        if action == "create_group":
            _check(not inputs and len(parts) == 1 and images <= readable_unassigned, error)
        else:
            _check(set().union(*prior) == images, error)
        if action == "accept":
            _check(len(inputs) == 1 and ids == inputs and parts == prior, error)
        elif action == "merge":
            _check(len(inputs) >= 2 and len(parts) == 1, error)
        elif action == "split":
            _check(len(inputs) == 1 and len(parts) == 2, error)
        elif action == "reassign":
            _check(
                len(inputs) == 2
                and len(parts) in (1, 2)
                and prior[1] < parts[0]
                and parts[0] <= images
                and (len(parts) == 1 or parts[1] <= prior[0]),
                error,
            )

        reasons = set().union(*(flags.get(key, set()) for key in inputs))
        lineage = [
            {
                "from_scene_id": key,
                "to_scene_ids": [out for out, part in zip(ids, parts, strict=True) if old & part],
            }
            for key, old in zip(inputs, prior, strict=True)
        ]
        coverage = op["review_coverage"]
        displayed = set(coverage["displayed_image_ids"])
        scope = "exhaustive" if displayed == images else "sampled"
        is_accept = action == "accept"
        _check(
            op["scene_lineage"] == lineage
            and set(op["grouping_reasons"]) == reasons
            and displayed <= images & readable_images
            and coverage["scope"] == scope
            and set(op["consumed_scene_ids"]) == (set() if is_accept else set(inputs))
            and op["accepted_scene_ids"] == (ids if is_accept else [])
            and op["acceptance"] == ({"basis": scope, "scene_id": ids[0]} if is_accept else None)
            and (displayed if is_accept else op["evidence_handling"].strip()),
            error,
        )
        touched.update(images)
        if is_accept:
            accepted.add(ids[0])
            continue

        for key in inputs:
            del groups[key]
            flags.pop(key, None)
            accepted.discard(key)
        for key, part in zip(ids, parts, strict=True):
            groups[key] = part
            flags[key] = reasons
        readable_unassigned.difference_update(images)

    return touched, accepted


def _check_exact_equivalence(evidence, viewer_rows, memberships, accepted, touched):
    equivalent = defaultdict(set)
    for image_id, item in evidence.items():
        content = item.get("contradiction", {}).get("content_sha256")
        preview = viewer_rows[image_id]
        content = content or preview.get("image_sha256")
        if not content and not preview.get("preview_error"):
            content = preview.get("current_image_sha256")
        if content:
            equivalent["content", content].add(image_id)
        for duplicate in item.get("duplicate_evidence", []):
            if duplicate["relationship"] == "exact_duplicate":
                equivalent["decision", duplicate["decision_id"]].add(image_id)

    for images in equivalent.values():
        scenes = {memberships.get(image_id) for image_id in images}
        if len(scenes) > 1 and scenes & accepted and images & touched:
            raise ValueError("Cannot accept a scene that separates exact-equivalent images")


def apply_scene_review(base: Path, bundle: Path, decisions: Path, output: Path) -> dict:
    from jsonschema import Draft202012Validator

    base, bundle, decisions, output = map(Path, (base, bundle, decisions, output))
    raw = decisions.read_bytes()
    document = _load(raw)
    schema = _load((_ASSETS / "scene_review_decisions.schema.json").read_bytes())
    error = next(Draft202012Validator(schema).iter_errors(document), None)
    if error:
        raise ValueError(f"Invalid scene review JSON at {error.json_path}: {error.message}")

    run_bytes = (base / "scene_run.json").read_bytes()
    run = _load(run_bytes)
    _check(
        isinstance(run, dict)
        and run.get("schema_version") == 1
        and run.get("state") == "complete"
        and run.get("automatic_acceptance") == "disabled_pending_audit"
        and isinstance(run.get("revision"), str)
        and isinstance(run.get("artifact_sha256"), dict),
        "Invalid base scene run",
    )
    hashes = run["artifact_sha256"]
    for name in (*_ARTIFACTS, *([_HISTORY] if _HISTORY in hashes else [])):
        _check(
            file_digest(base / name) == hashes.get(name),
            f"Base artifact digest mismatch: {name}",
        )

    history = _load((base / _HISTORY).read_bytes()) if _HISTORY in hashes else []
    _check(
        isinstance(history, list)
        and all(isinstance(item, dict) for item in history)
        and (not history or history[-1].get("revision") == run["revision"]),
        "Invalid application history",
    )
    export_digest = _digest(raw)
    if any(item.get("decisions_sha256") == export_digest for item in history):
        return {"state": "already_applied", "revision": run["revision"]}

    snapshot = _load(bundle.read_bytes())
    _check(isinstance(snapshot, dict), "Invalid viewer snapshot")
    payload = {
        key: value
        for key, value in snapshot.items()
        if key not in ("schema", "schema_version", "identity_rule", "snapshot_id")
    }
    _check(
        snapshot.get("schema") == "scene-review-viewer"
        and snapshot.get("schema_version") == 1
        and snapshot.get("identity_rule") == document["identity_rule"]
        and snapshot.get("snapshot_id")
        == document["viewer_snapshot_id"]
        == _digest(_json_bytes(payload))
        and snapshot.get("base_revision") == document["base_revision"] == run["revision"]
        and snapshot.get("scene_run_sha256") == _digest(run_bytes)
        and snapshot.get("input_sha256") == run.get("input_sha256")
        and snapshot.get("artifact_sha256") == {name: hashes[name] for name in _ARTIFACTS},
        "Decisions and viewer snapshot must match the supplied base revision",
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Destination already exists: {output}")
    _check(
        not any(output.resolve().is_relative_to(path.resolve()) for path in (base, bundle.parent)),
        "Output must be outside the input artifacts",
    )

    evidence = _load((base / _ARTIFACTS[3]).read_bytes())
    rows = list(read_records(base / _ARTIFACTS[0], SceneAssignment))
    reviews = list(read_records(base / _ARTIFACTS[1], ReviewItem))
    issues = list(read_records(base / _ARTIFACTS[2], Issue))
    groups = {key: set(value) for key, value in evidence["groups"].items()}
    member_scene = {image: key for key, members in groups.items() for image in members}
    image_ids = {row.image_id for row in rows}
    _check(
        snapshot["groups"] == evidence["groups"]
        and len(image_ids) == len(rows)
        and evidence["images"].keys() == image_ids
        and member_scene.keys() <= image_ids
        and len(member_scene) == sum(map(len, groups.values()))
        and all(scene_id_for(members) == key for key, members in groups.items())
        and all(row.scene_id == member_scene.get(row.image_id) for row in rows),
        "Invalid base scene membership",
    )
    snapshot_images = snapshot.get("images")
    _check(
        isinstance(snapshot_images, list)
        and len(snapshot_images) == len(rows)
        and all(isinstance(image, dict) for image in snapshot_images),
        "Invalid viewer image index",
    )
    viewer_rows = {image["image_id"]: image for image in snapshot_images}
    _check(
        viewer_rows.keys() == image_ids
        and all(
            viewer_rows[row.image_id].get("scene_id") == row.scene_id
            and viewer_rows[row.image_id].get("review_state") == row.review_state
            for row in rows
        ),
        "Viewer images do not match base assignments",
    )
    readable_images = {
        key
        for key, image in viewer_rows.items()
        if image.get("preview") and image.get("preview_sha256") and not image.get("preview_error")
    }
    readable = set(snapshot["readable_unassigned_ids"])
    _check(readable == readable_images - member_scene.keys(), "Invalid readable unassigned images")
    expected_flags = scene_review_flags(groups, reviews, evidence)
    _check(snapshot["scene_flags"] == expected_flags, "Viewer flags do not match base review items")
    flags = {key: {item["reason"] for item in items} for key, items in expected_flags.items()}
    if not document["operations"]:
        return {"state": "no_decisions", "revision": run["revision"]}

    touched, accepted = _replay(document, groups, flags, readable, readable_images)
    revision = stable_id(run["revision"], export_digest)
    new_memberships = {image: key for key, members in groups.items() for image in members}
    assignments = [
        replace(
            row,
            scene_id=new_memberships[row.image_id],
            review_state="reviewed" if new_memberships[row.image_id] in accepted else "proposed",
        )
        if row.image_id in touched
        else row
        for row in rows
    ]
    reviewed = {row.scene_id for row in assignments if row.review_state == "reviewed"}
    _check_exact_equivalence(evidence["images"], viewer_rows, new_memberships, reviewed, touched)
    pending = [
        replace(item, base_artifact_ref=revision)
        for item in reviews
        if touched.isdisjoint(item.image_ids)
    ]
    for key, members in sorted(groups.items()):
        if members & touched and key not in accepted:
            for reason in sorted(flags.get(key, set()) | {"manual_review_pending"}):
                pending.append(
                    ReviewItem(
                        stable_id(revision, key, reason),
                        "scene",
                        tuple(sorted(members)),
                        (),
                        key,
                        revision,
                        reason,
                    )
                )

    evidence["groups"] = {key: sorted(members) for key, members in sorted(groups.items())}
    evidence["review_reasons"] = {key: sorted(reasons) for key, reasons in flags.items() if reasons}
    edited_groups = {new_memberships[image] for image in touched}
    evidence["candidate_neighbors"] = {
        key: [
            neighbor
            for neighbor in neighbors
            if neighbor not in edited_groups and neighbor in groups
        ]
        for key, neighbors in evidence["candidate_neighbors"].items()
        if key in groups and key not in edited_groups
    }
    for image_id, item in evidence["images"].items():
        if "alternative_groups" in item:
            item["alternative_groups"] = [
                candidate
                for candidate in item["alternative_groups"]
                if candidate["scene_id"] in groups
                and candidate["scene_id"] != new_memberships.get(image_id)
            ]

    summary = {
        "operations_applied": len(document["operations"]),
        "images_affected": len(touched),
        "groups_accepted_in_session": len(accepted),
        "pending_review_items": len(pending),
        "unresolved_images": sum(row.scene_id is None for row in assignments),
    }
    history.append(
        {
            "revision": revision,
            "base_revision": run["revision"],
            "base_run_sha256": _digest(run_bytes),
            "decisions_sha256": export_digest,
            "decisions": document,
            "summary": summary,
        }
    )
    output.mkdir()
    write_records(output / _ARTIFACTS[0], assignments, SceneAssignment)
    write_records(output / _ARTIFACTS[1], pending, ReviewItem)
    write_records(output / _ARTIFACTS[2], issues, Issue)
    write_json(output / _ARTIFACTS[3], evidence)
    write_json(output / _HISTORY, history)
    write_json(
        output / "scene_run.json",
        {
            **run,
            "revision": revision,
            "artifact_sha256": {path.name: file_digest(path) for path in output.iterdir()},
            "counts": dict(Counter(row.review_state for row in assignments)),
        },
    )
    return {"state": "applied", "revision": revision, **summary}
