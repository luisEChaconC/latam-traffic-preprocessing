import csv
import hashlib
import io
import json
import os
import re
import stat
import struct
from dataclasses import asdict
from pathlib import Path

from .contracts import Annotation, DuplicateDecision, ImageDecision
from .storage import read_records, write_json, write_records
from .utils import source_path, stable_id
from .viewers.duplicate_label_viewer.duplicate_label_viewer import (
    PREFERENCE_CSV_FIELDS,
    REVIEW_RECORD_TYPES,
    label_version_eligible,
    validate_review_artifacts,
    validate_review_records,
)

_VERSION = "exact-label-application-v1"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")

        result[key] = value

    return result


def _invalid_number(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _read_bundle(path):
    content = path.read_bytes()
    bundle = json.loads(content, object_pairs_hook=_unique_object, parse_constant=_invalid_number)

    if type(bundle) is not dict or type(bundle.get("schema_version")) is not int:
        raise ValueError("Viewer bundle requires an explicit schema version")
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported viewer bundle schema")

    generator = bundle.get("generator", {})
    preference = bundle.get("preference_csv", {})

    if type(generator) is not dict or type(preference) is not dict:
        raise ValueError("Viewer generator and CSV descriptors must be objects")
    if generator.get("version") != "duplicate-label-viewer-v5":
        raise ValueError("Unsupported viewer generator; a version-5 bundle is required")
    if not isinstance(generator.get("source_sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", generator["source_sha256"]
    ):
        raise ValueError("Viewer generator source digest is missing or invalid")
    if (
        type(preference.get("schema_version")) is not int
        or preference["schema_version"] != 2
        or preference.get("fields") != list(PREFERENCE_CSV_FIELDS)
        or preference.get("actions") != ["choose_labels"]
    ):
        raise ValueError("Incompatible viewer preference CSV format")
    if not source_path(path.parent, "index.html").is_file():
        raise ValueError("Incomplete viewer export: index.html is absent")

    assets = generator.get("assets")
    names = {"duplicate_label_viewer.css", "duplicate_label_viewer.js"}

    if type(assets) is not dict or set(assets) != names:
        raise ValueError("Viewer resource bindings are incomplete")

    for name, digest in assets.items():
        if type(digest) is not str or _digest(source_path(path.parent, name)) != digest:
            raise ValueError(f"Changed viewer resource: {name}")

    if type(bundle.get("groups")) is not list:
        raise ValueError("Viewer groups must be a list")

    return bundle, hashlib.sha256(content).hexdigest()


def _read_preferences(path, snapshot):
    content = path.read_bytes()
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)

    if next(reader, None) != list(PREFERENCE_CSV_FIELDS):
        raise ValueError("Preference CSV requires the exact six-field viewer header")

    choices = {}

    for row in reader:
        if len(row) != len(PREFERENCE_CSV_FIELDS) or any(not value.strip() for value in row):
            raise ValueError(f"Invalid preference CSV row ending at line {reader.line_num}")

        item = dict(zip(PREFERENCE_CSV_FIELDS, row, strict=True))
        review_id = item["review_id"]

        if review_id in choices:
            raise ValueError(f"Repeated or contradictory preference for review {review_id!r}")
        if item["view_snapshot_id"] != snapshot or item["action"] != "choose_labels":
            raise ValueError(f"Stale snapshot or unsupported preference action for {review_id!r}")

        choices[review_id] = item

    return choices, hashlib.sha256(content).hexdigest()


def _load_records(artifacts):
    tables = {}

    for role, kind in REVIEW_RECORD_TYPES.items():
        descriptor = artifacts[role]

        if descriptor["schema_version"] != "1":
            raise ValueError(f"{role}: only pinned version-1 Parquet artifacts are supported")

        tables[role] = list(read_records(Path(descriptor["path"]), kind))

    return tables


def _native(record):
    return json.loads(json.dumps(asdict(record)))


def _bind_groups(bundle, selected, labels, observations, findings, images, directory):
    source = {review.review_id: (review, group) for review, group in selected}
    entries = {}

    for entry in bundle["groups"]:
        if type(entry) is not dict or type(entry.get("review")) is not dict:
            raise ValueError("Invalid viewer group record")

        review_id = entry["review"].get("review_id")

        if type(review_id) is not str or review_id in entries or review_id not in source:
            raise ValueError("Unknown or duplicate viewer review identity")

        review, group = source[review_id]

        if entry["review"] != _native(review) or entry.get("group") != _native(group):
            raise ValueError(
                f"Viewer group/review differs from pinned source revision: {review_id}"
            )
        if group.relationship not in ("unresolved", "exact_duplicate") or group.representative_id:
            raise ValueError("The input must be an unapplied exact-duplicate review revision")
        if entry.get("sha256") != [images[key].image_hash for key in sorted(review.image_ids)]:
            raise ValueError("Viewer image hashes differ from the pinned manifest")

        render_source = entry.get("render_source_image_id")

        if render_source is not None and render_source not in review.image_ids:
            raise ValueError("Viewer render source is not a member of the exact group")

        versions = entry.get("versions")

        if type(versions) is not list or any(type(version) is not dict for version in versions):
            raise ValueError("Invalid viewer versions")
        if [version.get("image_id") for version in versions] != sorted(review.image_ids):
            raise ValueError("Viewer version membership/order differs from the exact group")

        for version in versions:
            key = version["image_id"]
            expected = sorted(row.annotation_id for row in labels[key])

            if version.get("annotation_ids") != expected:
                raise ValueError(
                    "Viewer label-version annotation IDs differ from the source revision"
                )
            if version.get("observation_indices") != [index for index, _ in observations[key]]:
                raise ValueError("Viewer observations differ from the pinned source order")
            if version.get("issue_ids") != [row.issue_id for _, row in findings[key]]:
                raise ValueError("Viewer findings differ from the source revision")
            if type(version.get("choose_labels")) is not bool:
                raise ValueError("Viewer eligibility must be an explicit Boolean")
            if type(version.get("supplied_count")) is not int or version["supplied_count"] != len(
                expected
            ):
                raise ValueError("Viewer object count differs from its complete annotation version")

            preview = version.get("preview_path")

            if preview is not None and (
                type(preview) is not str or not source_path(directory, preview).is_file()
            ):
                raise ValueError("Incomplete or unsafe viewer preview reference")

        entries[review_id] = entry

    return entries


def _verify_images(root, members, images):
    from PIL import Image

    hashes = [images[key].image_hash for key in members]

    if not all(type(value) is str and re.fullmatch(r"[0-9a-fA-F]{64}", value) for value in hashes):
        return set(), None, False, "Recorded image hashes are unavailable"
    if len({value.lower() for value in hashes}) != 1:
        return set(), None, False, "Recorded exact-group hashes are inconsistent"

    verified = set()
    dimensions = None
    changed = False

    for key in members:
        image = images[key]

        try:
            path = source_path(root, image.image_path)

            if not stat.S_ISREG(path.stat().st_mode):
                continue

            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != image.image_hash.lower():
                    changed = True
                    continue

                verified.add(key)

                if dimensions is None:
                    stream.seek(0)

                    with Image.open(stream) as pixels:
                        pixels.load()
                        dimensions = pixels.size
        except (OSError, ValueError, SyntaxError, struct.error, Image.DecompressionBombError):
            continue

    reason = "Source image bytes changed" if changed else "No verified decodable visual base"
    return verified, dimensions, changed, "" if dimensions and not changed else reason


def _known_context(image, rows, observations):
    state = image.association_state.strip().casefold()

    if state not in ("associated", "missing", "ambiguous"):
        return False
    if rows or state in ("missing", "ambiguous"):
        return True

    return bool(observations) and all(
        row.parse_state in ("invalid", "unsupported")
        or (row.label_state == "missing" and row.parse_state == "not_parsed")
        or (
            row.parse_state == "parsed"
            and row.label_state == "empty"
            and row.record_count == 0
            and row.source_ref in image.annotation_refs
        )
        for row in observations
    )


def _outcome(root, review, entry, choice, images, labels, observations, findings):
    if entry is None:
        return "pending", None, "Group was not included in the supplied viewer snapshot"

    verified, dimensions, changed, reason = _verify_images(root, sorted(review.image_ids), images)

    if changed and choice:
        raise ValueError(f"Chosen review has changed source image bytes: {review.review_id}")
    if reason:
        return "pending", None, reason
    if entry.get("original_size") != list(dimensions):
        return "pending", None, "The original visual frame cannot be established"

    eligibility = {}

    for version in entry["versions"]:
        key = version["image_id"]
        obs = [row for _, row in observations[key]]
        issues = [row for _, row in findings[key]]

        if not _known_context(images[key], labels[key], obs):
            return "pending", None, "Label eligibility cannot be established from supplied context"

        eligible = label_version_eligible(
            images[key], labels[key], obs, issues, hashes_verified=True, has_visual_base=True
        )

        if eligible != version["choose_labels"]:
            if choice:
                raise ValueError(
                    f"Chosen review eligibility differs from its snapshot: {review.review_id}"
                )

            return (
                "pending",
                None,
                "Eligibility differs from the viewer snapshot; renewed review required",
            )

        eligibility[key] = eligible

    if not any(eligibility.values()):
        return "excluded", None, "Approved policy: no eligible label version; exclude every member"
    if choice is None:
        return "pending", None, "Eligible versions exist but no preference was supplied"

    chosen = choice["selected_label_image_id"]

    if chosen not in verified:
        return "pending", None, "The chosen representative image cannot be verified"

    return (
        "resolved",
        chosen,
        "Use the chosen member as representative with its complete supplied label set",
    )


def apply_exact_duplicate_selections(
    root: Path,
    bundle_path: Path,
    preferences_csv: Path,
    output_dir: Path,
) -> Path:
    # Apply a pinned viewer preference revision without modifying sources or input artifacts.
    root = Path(root).resolve(strict=True)
    bundle_path = Path(bundle_path).resolve(strict=True)
    preferences_csv = Path(preferences_csv).resolve(strict=True)
    output = Path(output_dir).absolute()

    if not root.is_dir():
        raise ValueError("Source root must be an existing directory")
    if os.path.lexists(output):
        raise FileExistsError(f"Destination already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError("Output parent must exist")

    output = output.resolve()
    bundle, snapshot = _read_bundle(bundle_path)
    artifacts = validate_review_artifacts(bundle.get("input_artifacts"))
    protected = [
        root,
        bundle_path.parent,
        *(Path(item["path"]).parent for item in artifacts.values()),
    ]

    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError(
            "Derived output must be outside source, viewer and input-artifact directories"
        )

    tables = _load_records(artifacts)
    tables["review_items"] = [
        row for row in tables["review_items"] if row.kind == "exact_duplicates"
    ]
    images, labels, observations, findings, selected = validate_review_records(**tables)
    entries = _bind_groups(
        bundle, selected, labels, observations, findings, images, bundle_path.parent
    )
    choices, preference_digest = _read_preferences(preferences_csv, snapshot)

    for key, choice in choices.items():
        if key not in entries:
            raise ValueError(f"Preference refers to an unknown/unviewed review: {key!r}")

        entry = entries[key]
        review = entry["review"]

        if (
            choice["subject_ref"] != review["subject_ref"]
            or choice["base_artifact_ref"] != review["base_artifact_ref"]
        ):
            raise ValueError(
                f"Preference refers to a different review evidence or base revision: {key!r}"
            )

        available = {version["image_id"]: version["choose_labels"] for version in entry["versions"]}

        if not available.get(choice["selected_label_image_id"], False):
            raise ValueError(f"Preference names an unknown or ineligible label version: {key!r}")

    group_decisions, image_decisions, selected_annotations, outcomes = [], [], [], []

    for review, group in selected:
        choice = choices.get(review.review_id)
        status, representative, reason = _outcome(
            root,
            review,
            entries.get(review.review_id),
            choice,
            images,
            labels,
            observations,
            findings,
        )
        decision_id = stable_id(
            _VERSION, snapshot, preference_digest, review.review_id, status, representative or ""
        )
        group_decisions.append(
            DuplicateDecision(
                decision_id,
                tuple(sorted(review.image_ids)),
                "unresolved" if status == "pending" else "exact_duplicate",
                representative,
                group.label_conflict,
                reason,
                group.evidence_ref,
            )
        )
        annotation_ids = []

        if representative:
            rows = sorted(labels[representative], key=lambda row: row.annotation_id)
            selected_annotations.extend(rows)
            annotation_ids = [row.annotation_id for row in rows]

        excluded_ids = sorted(
            key for key in review.image_ids if status != "pending" and key != representative
        )

        for key in sorted(review.image_ids):
            action = (
                "hold" if status == "pending" else "retain" if key == representative else "exclude"
            )
            image_decisions.append(ImageDecision(key, action, reason, decision_id))

        outcomes.append(
            {
                "review_id": review.review_id,
                "decision_id": decision_id,
                "status": status,
                "subject_ref": review.subject_ref,
                "base_artifact_ref": review.base_artifact_ref,
                "image_ids": list(sorted(review.image_ids)),
                "representative_id": representative,
                "requested_label_image_id": choice["selected_label_image_id"] if choice else None,
                "selected_label_image_id": representative,
                "selected_annotation_ids": annotation_ids,
                "excluded_image_ids": excluded_ids,
                "excluded_annotation_ids": sorted(
                    row.annotation_id for key in excluded_ids for row in labels[key]
                ),
                "reason": reason,
            }
        )

    if _digest(bundle_path) != snapshot or _digest(preferences_csv) != preference_digest:
        raise ValueError("Viewer bundle or preference CSV changed during application")

    validate_review_artifacts(artifacts)
    output.mkdir()

    try:
        results = {}

        for name, rows, kind in (
            ("duplicate_decisions", group_decisions, DuplicateDecision),
            ("image_decisions", image_decisions, ImageDecision),
            ("selected_annotations", selected_annotations, Annotation),
        ):
            path = output / f"{name}.parquet"
            write_records(path, rows, kind)
            results[name] = {
                "path": path.name,
                "sha256": _digest(path),
                "record_type": kind.__name__,
                "schema_version": "1",
                "record_count": len(rows),
            }

        metadata = {
            "schema_version": 1,
            "provisional": True,
            "producer": _VERSION,
            "producer_sha256": _digest(Path(__file__)),
            "viewer_ref": {"path": str(bundle_path), "sha256": snapshot},
            "preferences_ref": {"path": str(preferences_csv), "sha256": preference_digest},
            "input_artifacts": artifacts,
            "outputs": results,
            "groups": outcomes,
            "scope": "Exact review groups only; intermediate curation, not final image selection",
            "representative_policy": "The chosen label member is the image representative",
            "annotation_policy": "Keep the whole chosen set, unchanged; never merge versions",
            "quality_approval": False,
        }
        write_json(output / "application.json", metadata)
    except Exception as exc:
        raise RuntimeError(f"Incomplete exact-label application at {output}: {exc}") from exc

    return output / "application.json"
