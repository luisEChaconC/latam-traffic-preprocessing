import hashlib
import io
import json
import math
import re
import shutil
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from .contracts import (
    Annotation,
    AnnotationChange,
    ImageRecord,
    MappingAction,
    ReviewDecision,
    ReviewItem,
)
from .storage import read_records, write_json
from .utils import open_source_file, source_path, source_sha256, stable_id

_VERSION = 1
_MAX_XML_BYTES = 64 * 1024 * 1024
_TOLERANCE = 0.0050001
_PROFILE = {
    "application": "CVAT 2.74.2",
    "format": "CVAT for images 1.1",
    "coordinate_tolerance_pixels": _TOLERANCE,
}


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path):
    def unique(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")

            result[key] = value

        return result

    def invalid(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid
    )


def _reference(reference):
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("References require exactly path and sha256")

    if not isinstance(reference["path"], str) or not Path(reference["path"]).is_absolute():
        raise ValueError("Artifact references require absolute paths")

    path = Path(reference["path"]).resolve(strict=True)

    if _digest(path) != reference["sha256"]:
        raise ValueError(f"Artifact digest mismatch: {path}")

    return {"path": str(path), "sha256": reference["sha256"]}


def _outside_inputs(output, protected):
    output = Path(output).resolve()

    if "raw" in output.parts:
        raise ValueError("Exchange outputs cannot be inside raw/")
    if any(output == path or output.is_relative_to(path) for path in protected):
        raise ValueError("Output must be outside source and input artifact directories")

    return output


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError(f"{name} contains unsupported characters")

    return value


def _box(annotation, image, mapping):
    if annotation.image_id != image.image_id:
        raise ValueError("Box belongs to a different image")
    if annotation.mapping_action != MappingAction.MAP or annotation.target_class not in mapping:
        raise ValueError("All editable and proposed boxes need an explicit supported mapping")

    coords = annotation.bbox_xyxy

    if len(coords) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in coords):
        raise ValueError("Box coordinates must be four finite numbers")

    x1, y1, x2, y2 = coords

    if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
        raise ValueError("Invalid or out-of-bounds box")

    return {
        "annotation_id": _text(annotation.annotation_id, "annotation_id"),
        "target_class": annotation.target_class,
        "bbox_xyxy": list(coords),
    }


def _unique(records, field):
    result = {}

    for record in records:
        key = _text(getattr(record, field), field)

        if key in result:
            raise ValueError(f"Duplicate {field}: {key}")

        result[key] = record

    return result


def _check_files(directory, marker):
    if (
        not isinstance(marker, dict)
        or type(marker.get("version")) is not int
        or marker["version"] != _VERSION
        or not isinstance(marker.get("files"), dict)
    ):
        raise ValueError("Invalid exchange completion marker")

    for name, digest in marker["files"].items():
        path = source_path(directory, name)

        if _digest(path) != digest:
            raise ValueError(f"Changed exchange artifact: {name}")


def _finish(directory, files, **metadata):
    hashes = {name: _digest(directory / name) for name in sorted(files)}
    marker = {"version": _VERSION, "files": hashes, **metadata}
    _check_files(directory, marker)
    write_json(directory / "complete.json", marker)


def export_edit_package(
    source_root,
    image_manifest_ref,
    base_annotations_ref,
    review_cases,
    proposal_evidence,
    mapping_ref,
    output_dir,
    *,
    decisions,
):
    # Review producers pass explicit edit decisions and existing shared contract records.
    source_root = Path(source_root).resolve(strict=True)
    image_ref = _reference(image_manifest_ref)
    base_ref = _reference(base_annotations_ref)
    mapping_ref = _reference(mapping_ref)
    mapping_data = _read_json(mapping_ref["path"])

    if (
        set(mapping_data) != {"version", "revision", "target_to_cvat"}
        or type(mapping_data["version"]) is not int
        or mapping_data["version"] != 1
    ):
        raise ValueError("Mapping requires version 1, revision and target_to_cvat")

    _text(mapping_data["revision"], "mapping revision")
    mapping = mapping_data["target_to_cvat"]

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Class mapping must be nonempty")

    for target, label in mapping.items():
        _text(target, "target class")
        _text(label, "CVAT label")

    if len(set(mapping.values())) != len(mapping):
        raise ValueError("CVAT labels must map unambiguously to target classes")

    images = _unique(read_records(Path(image_ref["path"]), ImageRecord), "image_id")
    annotations = _unique(read_records(Path(base_ref["path"]), Annotation), "annotation_id")
    reviews = _unique(review_cases, "review_id")
    proposals = _unique(proposal_evidence, "change_id")
    choices = _unique(decisions, "review_id")

    if not reviews or set(reviews) != set(choices):
        raise ValueError("Every selected case requires exactly one explicit edit decision")

    by_image = {}

    for annotation in annotations.values():
        by_image.setdefault(annotation.image_id, []).append(annotation)

    cases = []

    for review_id, review in sorted(reviews.items()):
        decision = choices[review_id]
        proposal = proposals.get(review.subject_ref)

        if (
            not isinstance(review, ReviewItem)
            or not isinstance(decision, ReviewDecision)
            or not isinstance(proposal, AnnotationChange)
            or decision.outcome != "edit"
            or review.base_artifact_ref != base_ref["path"]
            or decision.base_artifact_ref != base_ref["path"]
            or proposal.base_annotations_ref != base_ref["path"]
        ):
            raise ValueError("Stale, missing or incompatible review/proposal/edit decision")
        if len(review.image_ids) != 1 or review.image_ids[0] != proposal.image_id:
            raise ValueError("Each selected case must own one matching image")

        image = images.get(proposal.image_id)

        if (
            image is None
            or image.decode_state != "readable"
            or image.association_state != "associated"
            or type(image.width) is not int
            or type(image.height) is not int
            or image.width <= 0
            or image.height <= 0
        ):
            raise ValueError("Case requires a readable image with original dimensions")

        parents = proposal.parent_annotation_ids

        if (
            not parents
            or len(set(parents)) != len(parents)
            or set(review.annotation_ids) != set(parents)
            or len(review.annotation_ids) != len(parents)
            or any(
                key not in annotations or annotations[key].image_id != image.image_id
                for key in parents
            )
            or not proposal.replacement_annotations
        ):
            raise ValueError("Proposal parent annotations do not match the pinned review")

        with open_source_file(source_root, image.image_path) as stream:
            data = stream.read()

        if not image.image_hash or hashlib.sha256(data).hexdigest() != image.image_hash:
            raise ValueError("Changed or unpinned source image")

        with Image.open(io.BytesIO(data)) as decoded:
            decoded.load()

            if decoded.size != (image.width, image.height) or decoded.format not in {"JPEG", "PNG"}:
                raise ValueError("Image dimensions or supported JPEG/PNG format mismatch")

            suffix = ".jpg" if decoded.format == "JPEG" else ".png"

        current = [
            _box(box, image, mapping)
            for box in sorted(by_image.get(image.image_id, []), key=lambda box: box.annotation_id)
        ]
        proposed = [_box(box, image, mapping) for box in proposal.replacement_annotations]
        _unique(proposal.replacement_annotations, "annotation_id")
        case_identity = {
            "review": asdict(review),
            "proposal": asdict(proposal),
            "image": asdict(image),
            "image_manifest_ref": image_ref,
            "base_annotations_ref": base_ref,
            "mapping_ref": mapping_ref,
        }
        case_name = "case-" + stable_id(json.dumps(case_identity, sort_keys=True)) + suffix
        cases.append(
            {
                "name": case_name,
                "review_id": review_id,
                "image_id": image.image_id,
                "image_path": image.image_path,
                "image_sha256": image.image_hash,
                "width": image.width,
                "height": image.height,
                "current_boxes": current,
                "proposal_id": proposal.change_id,
                "proposal_boxes": proposed,
                "parent_annotation_ids": list(parents),
                "review": asdict(review),
                "edit_decision": asdict(decision),
                "proposal": asdict(proposal),
            }
        )

    inputs = {
        "version": _VERSION,
        "source_root": str(source_root),
        "image_manifest_ref": image_ref,
        "base_annotations_ref": base_ref,
        "mapping_ref": mapping_ref,
        "mapping": mapping_data,
        "profile": _PROFILE,
        "cases": cases,
    }
    inputs = json.loads(json.dumps(inputs, ensure_ascii=False, allow_nan=False))
    exchange_id = stable_id(json.dumps(inputs, sort_keys=True, ensure_ascii=False))
    protected = [
        source_root,
        *(Path(ref["path"]).parent for ref in (image_ref, base_ref, mapping_ref)),
    ]
    root = _outside_inputs(output_dir, protected)
    directory = _outside_inputs(root / f"exchange-{exchange_id}", protected)

    if directory.exists():
        manifest = _read_json(directory / "exchange.json")
        marker = _read_json(directory / "complete.json")
        _check_files(directory, marker)

        if (
            marker.get("exchange_id") != exchange_id
            or marker["files"].get("exchange.json") != _digest(directory / "exchange.json")
            or manifest.get("exchange_id") != exchange_id
            or any(manifest.get(k) != v for k, v in inputs.items())
        ):
            raise ValueError("Existing exchange conflicts with these inputs")

        return directory / "exchange.json"

    if root.exists():
        selected_names = {case["name"] for case in cases}

        for previous in sorted(root.glob("exchange-*")):
            previous = _outside_inputs(previous, protected)

            if not (previous / "complete.json").is_file():
                continue

            previous_marker = _read_json(previous / "complete.json")
            previous_manifest = _read_json(previous / "exchange.json")

            if previous_marker.get("files", {}).get("exchange.json") != _digest(
                previous / "exchange.json"
            ):
                raise ValueError("Changed manifest in the exchange output store")
            if selected_names.intersection(case["name"] for case in previous_manifest["cases"]):
                raise ValueError(f"Case already exported; reopen {previous / 'exchange.json'}")

    directory.mkdir(parents=True, mode=0o700)
    (directory / "references").mkdir()
    xml = ET.Element("annotations")
    ET.SubElement(xml, "version").text = "1.1"
    files = ["images.zip", "annotations.xml", "instructions.md", "verification.json"]

    with zipfile.ZipFile(directory / "images.zip", "x", compression=zipfile.ZIP_STORED) as archive:
        for index, case in enumerate(cases):
            with open_source_file(source_root, case["image_path"]) as stream:
                data = stream.read()

            if hashlib.sha256(data).hexdigest() != case["image_sha256"]:
                raise ValueError("Source image changed during export")

            entry = zipfile.ZipInfo(case["name"], date_time=(1980, 1, 1, 0, 0, 0))
            archive.writestr(entry, data)
            element = ET.SubElement(
                xml,
                "image",
                id=str(index),
                name=case["name"],
                width=str(case["width"]),
                height=str(case["height"]),
            )

            for box in case["current_boxes"]:
                coords = dict(
                    zip(
                        ("xtl", "ytl", "xbr", "ybr"),
                        (format(v, ".17g") for v in box["bbox_xyxy"]),
                        strict=True,
                    )
                )
                ET.SubElement(
                    element,
                    "box",
                    label=mapping[box["target_class"]],
                    occluded="0",
                    source="manual",
                    z_order="0",
                    **coords,
                )

            with Image.open(io.BytesIO(data)) as original:
                preview = original.convert("RGB")

            drawing = ImageDraw.Draw(preview)

            for collection, color in (
                (case["current_boxes"], "cyan"),
                (case["proposal_boxes"], "magenta"),
            ):
                for box in collection:
                    drawing.rectangle(box["bbox_xyxy"], outline=color, width=3)
                    drawing.text(tuple(box["bbox_xyxy"][:2]), box["target_class"], fill=color)

            preview_name = f"references/{Path(case['name']).stem}.png"
            preview.save(directory / preview_name)
            files.append(preview_name)

    ET.ElementTree(xml).write(directory / "annotations.xml", encoding="utf-8", xml_declaration=True)
    labels_used = sorted(
        {mapping[box["target_class"]] for case in cases for box in case["current_boxes"]}
    )
    labels = sorted(mapping.values())
    instructions = (
        "# Edit cases in CVAT\n\nCreate a NEW task from images.zip. "
        "Define exactly these rectangle labels: "
        + json.dumps(labels, ensure_ascii=False)
        + ". Upload annotations.xml using CVAT 1.1. Upload replaces task annotations.\n\n"
        "Open references/ alongside CVAT using the matching case name. Cyan shows current boxes; "
        "magenta shows proposed boxes. References are never editable task images.\n\n"
        "Save edits, then export CVAT for images 1.1 with Save images OFF. Import that ZIP "
        "with this exchange.json and the current base reference. Returned diffs remain pending "
        "until the correction reviewer explicitly accepts them. Missing cases remain pending.\n"
    )
    (directory / "instructions.md").write_text(instructions, encoding="utf-8")
    report = {
        "version": _VERSION,
        "images": len(cases),
        "boxes": sum(len(case["current_boxes"]) for case in cases),
        "labels": labels,
        "labels_used": labels_used,
        "skipped_cases": [],
        "profile": _PROFILE,
        "status": "locally_validated",
    }
    write_json(directory / "verification.json", report)
    parsed = _parse_xml((directory / "annotations.xml").read_bytes(), cases, mapping)

    if set(parsed) != {case["name"] for case in cases}:
        raise ValueError("Generated package coverage mismatch")

    with zipfile.ZipFile(directory / "images.zip") as archive:
        if archive.namelist() != [case["name"] for case in cases] or archive.testzip() is not None:
            raise ValueError("Generated image archive mismatch")

    for ref in (image_ref, base_ref, mapping_ref):
        _reference(ref)

    for case in cases:
        if source_sha256(source_root, case["image_path"]) != case["image_sha256"]:
            raise ValueError("Source image changed during export")

    manifest = {
        **inputs,
        "exchange_id": exchange_id,
        "files": {name: _digest(directory / name) for name in files},
    }
    write_json(directory / "exchange.json", manifest)
    _finish(directory, [*files, "exchange.json"], exchange_id=exchange_id)

    return directory / "exchange.json"


def _returned_box(element, case, reverse):
    required = {"label", "xtl", "ytl", "xbr", "ybr"}
    optional = {"source", "occluded", "z_order", "rotation", "group_id"}

    if not required <= element.attrib.keys() or set(element.attrib) - required - optional:
        raise ValueError("Unsupported box fields or missing coordinates")
    if element.get("label") not in reverse:
        raise ValueError("Unapproved returned label")

    try:
        coords = [float(element.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")]
        rotation = float(element.get("rotation", "0"))
        group = int(element.get("group_id", "0"))
        z_order = int(element.get("z_order", "0"))
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid returned numeric box field") from exc

    if (
        any(not math.isfinite(value) for value in coords)
        or rotation != 0
        or group != 0
        or z_order < 0
        or element.get("occluded", "0") not in {"0", "1"}
    ):
        raise ValueError("Nonfinite coordinates or unsupported box semantics")

    x1, y1, x2, y2 = coords

    if not (0 <= x1 < x2 <= case["width"] and 0 <= y1 < y2 <= case["height"]):
        raise ValueError("Invalid returned box geometry")

    attributes = []
    names = set()

    for attribute in element:
        if (
            attribute.tag != "attribute"
            or set(attribute.attrib) != {"name"}
            or len(attribute)
            or attribute.attrib["name"] in names
        ):
            raise ValueError("Unsupported or duplicate returned box attribute")

        names.add(attribute.attrib["name"])
        attributes.append({"name": attribute.attrib["name"], "value": attribute.text or ""})

    return {
        "target_class": reverse[element.attrib["label"]],
        "bbox_xyxy": coords,
        "cvat_attributes": {key: value for key, value in element.attrib.items() if key in optional},
        "attributes": attributes,
    }


def _parse_xml(data, cases, mapping):
    # Bound input before parsing; reject entity declarations in the only supported encoding.
    if len(data) > _MAX_XML_BYTES:
        raise ValueError("CVAT XML exceeds the 64 MiB limit")

    try:
        xml = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Only UTF-8 CVAT XML is supported") from exc

    if re.search(r"<!\s*(DOCTYPE|ENTITY)", xml, re.IGNORECASE) or "\x00" in xml:
        raise ValueError("DTD/entity declarations are unsupported")

    expected = {case["name"]: case for case in cases}
    reverse = {label: target for target, label in mapping.items()}
    result = {}
    stack = []
    versions = []
    image_ids = set()
    nodes = 0

    try:
        for event, element in ET.iterparse(io.StringIO(xml), events=("start", "end")):
            if event == "start":
                stack.append(element.tag)
                nodes += 1

                if len(stack) > 32 or nodes > 1_000_000:
                    raise ValueError("CVAT XML exceeds structural limits")
                if len(stack) == 1 and (element.tag != "annotations" or element.attrib):
                    raise ValueError("Expected annotations root")
                if len(stack) == 2 and element.tag not in {"version", "meta", "image"}:
                    raise ValueError("Unexpected CVAT top-level shape or field")

                continue

            if stack == ["annotations", "version"]:
                if element.attrib or len(element):
                    raise ValueError("Unexpected fields inside CVAT version")

                versions.append(element.text)
            elif len(stack) > 2 and stack[1] == "meta":
                if element.tag == "mode" and element.text != "annotation":
                    raise ValueError("Only annotation-mode CVAT exports are supported")

                element.clear()
            elif stack == ["annotations", "image"]:
                name = element.get("name")

                if name not in expected or name in result:
                    raise ValueError("Unknown or duplicate returned image name")
                if set(element.attrib) != {"id", "name", "width", "height"}:
                    raise ValueError("Unsupported returned image fields")

                case = expected[name]

                if (
                    element.get("width") != str(case["width"])
                    or element.get("height") != str(case["height"])
                    or not element.get("id", "").isdigit()
                    or element.get("id") in image_ids
                ):
                    raise ValueError("Returned image identity/dimensions mismatch")

                image_ids.add(element.get("id"))
                boxes = []

                for child in element:
                    if child.tag != "box":
                        raise ValueError("Only rectangle boxes are supported")

                    boxes.append(_returned_box(child, case, reverse))

                result[name] = boxes
                element.clear()

            stack.pop()
    except ET.ParseError as exc:
        raise ValueError("Malformed CVAT XML") from exc

    if versions != ["1.1"]:
        raise ValueError("Expected exactly one CVAT XML version 1.1")
    if not result:
        raise ValueError("Return must contain at least one explicit image")

    return result


def _diff(case, returned):
    current = case["current_boxes"]
    matched = []
    used = set()
    remaining = []
    ambiguous = False

    for box in current:
        candidates = [
            index
            for index, edited in enumerate(returned)
            if index not in used
            and edited["target_class"] == box["target_class"]
            and all(
                abs(a - b) <= _TOLERANCE
                for a, b in zip(box["bbox_xyxy"], edited["bbox_xyxy"], strict=True)
            )
        ]

        if len(candidates) == 1:
            index = candidates[0]
            competing = sum(
                other["target_class"] == returned[index]["target_class"]
                and all(
                    abs(a - b) <= _TOLERANCE
                    for a, b in zip(other["bbox_xyxy"], returned[index]["bbox_xyxy"], strict=True)
                )
                for other in current
            )

            if competing == 1:
                used.add(index)
                matched.append({"annotation_id": box["annotation_id"], "returned_index": index})
                continue

        ambiguous |= bool(candidates)
        remaining.append(box)

    added = [
        {"returned_index": index, **box} for index, box in enumerate(returned) if index not in used
    ]
    one_change = len(remaining) == len(added) == 1 and not ambiguous
    unchanged = not remaining and not added

    return {
        "name": case["name"],
        "review_id": case["review_id"],
        "image_id": case["image_id"],
        "proposal_id": case["proposal_id"],
        "state": "pending_acceptance",
        "unchanged": unchanged,
        "unchanged_matches": matched,
        "removed_boxes": remaining,
        "added_boxes": added,
        "replacement_candidate": one_change,
        "ambiguous_box_identity": ambiguous or (bool(remaining) and bool(added) and not one_change),
        "returned_boxes": returned,
        "summary": (
            "No box changes within the recorded rounding tolerance."
            if unchanged
            else f"{len(remaining)} prior boxes removed; {len(added)} returned boxes added. "
            + ("One possible geometry/class replacement. " if one_change else "")
            + "Review the complete before/after sets before accepting."
        ),
    }


def import_edited_annotations(
    return_zip, exchange_manifest_path, current_base_ref, output_dir, *, import_revision=1
):
    # This produces pending diffs only; effective annotations are never changed here.
    manifest_path = Path(exchange_manifest_path).resolve(strict=True)
    directory = manifest_path.parent
    manifest = _read_json(manifest_path)
    marker = _read_json(directory / "complete.json")
    _check_files(directory, marker)

    if (
        manifest_path.name != "exchange.json"
        or manifest.get("version") != _VERSION
        or marker.get("exchange_id") != manifest.get("exchange_id")
        or marker["files"].get("exchange.json") != _digest(manifest_path)
    ):
        raise ValueError("Invalid or incomplete exchange manifest")

    identity = {
        key: value for key, value in manifest.items() if key not in {"exchange_id", "files"}
    }

    if (
        stable_id(json.dumps(identity, sort_keys=True, ensure_ascii=False))
        != manifest["exchange_id"]
        or manifest.get("profile") != _PROFILE
        or marker["files"] != {**manifest["files"], "exchange.json": _digest(manifest_path)}
    ):
        raise ValueError("Exchange identity or file roles mismatch")

    base_ref = _reference(current_base_ref)

    if base_ref != manifest["base_annotations_ref"]:
        raise ValueError("Return targets a stale annotation revision")

    for key in ("image_manifest_ref", "base_annotations_ref", "mapping_ref"):
        _reference(manifest[key])

    for case in manifest["cases"]:
        if (
            source_sha256(Path(manifest["source_root"]), case["image_path"])
            != case["image_sha256"]
        ):
            raise ValueError("Source image changed since export")

    if type(import_revision) is not int or import_revision < 1:
        raise ValueError("Import revision must be a positive integer")

    return_zip = Path(return_zip).resolve(strict=True)

    if return_zip.stat().st_size > _MAX_XML_BYTES + 1024 * 1024:
        raise ValueError("CVAT return ZIP exceeds the supported size limit")

    return_digest = _digest(return_zip)

    try:
        with zipfile.ZipFile(return_zip) as archive:
            entries = archive.infolist()

            if len(entries) != 1 or entries[0].filename != "annotations.xml":
                raise ValueError("Return ZIP must contain exactly one root annotations.xml")

            info = entries[0]

            if (
                info.file_size > _MAX_XML_BYTES
                or info.flag_bits & 1
                or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                or (info.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsupported or oversized ZIP member")

            with archive.open(info) as stream:
                data = stream.read(_MAX_XML_BYTES + 1)

            returned = _parse_xml(data, manifest["cases"], manifest["mapping"]["target_to_cvat"])
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Invalid CVAT return ZIP") from exc

    protected = [
        Path(manifest["source_root"]),
        directory,
        return_zip.parent,
        *(
            Path(manifest[key]["path"]).parent
            for key in ("image_manifest_ref", "base_annotations_ref", "mapping_ref")
        ),
    ]
    output_root = _outside_inputs(output_dir, protected)
    root = _outside_inputs(output_root / manifest["exchange_id"], protected)
    prior_revisions = []

    if root.exists():
        for prior in sorted(root.iterdir()):
            if not re.fullmatch(r"import-\d{6}", prior.name) or not prior.is_dir():
                raise ValueError("Unexpected entry in exchange import store")

            prior_marker = _read_json(prior / "complete.json")
            _check_files(prior, prior_marker)
            prior_edit = _read_json(prior / "validated_edit.json")

            if prior_edit["exchange_manifest_sha256"] != _digest(manifest_path):
                raise ValueError("Import store belongs to a different exchange manifest")
            if prior_edit["return_sha256"] == return_digest:
                return prior / "validated_edit.json"

            prior_revisions.append(prior_edit["import_revision"])

    if import_revision != max(prior_revisions, default=0) + 1 or import_revision > 999999:
        raise ValueError("Conflicting return requires the next explicit import_revision")

    target = root / f"import-{import_revision:06d}"
    diffs = [
        _diff(case, returned[case["name"]])
        for case in manifest["cases"]
        if case["name"] in returned
    ]
    pending = [
        {
            "review_id": case["review_id"],
            "image_id": case["image_id"],
            "name": case["name"],
            "state": "pending_return",
        }
        for case in manifest["cases"]
        if case["name"] not in returned
    ]
    edit = {
        "version": _VERSION,
        "exchange_id": manifest["exchange_id"],
        "exchange_manifest_ref": str(manifest_path),
        "exchange_manifest_sha256": _digest(manifest_path),
        "base_annotations_ref": base_ref,
        "return_sha256": return_digest,
        "import_revision": import_revision,
        "profile": manifest["profile"],
        "state": "pending_acceptance",
        "cases": diffs,
        "pending_cases": pending,
    }
    target.mkdir(parents=True, mode=0o700)
    shutil.copyfile(return_zip, target / "return.zip")

    if _digest(target / "return.zip") != return_digest:
        raise ValueError("Return ZIP changed during import")

    write_json(target / "validated_edit.json", edit)
    write_json(
        target / "verification.json",
        {
            "version": _VERSION,
            "returned_cases": len(diffs),
            "pending_cases": len(pending),
            "box_counts": dict(
                Counter(box["target_class"] for boxes in returned.values() for box in boxes)
            ),
            "state": "pending_acceptance",
        },
    )

    for key in ("image_manifest_ref", "base_annotations_ref", "mapping_ref"):
        _reference(manifest[key])

    for case in manifest["cases"]:
        if (
            source_sha256(Path(manifest["source_root"]), case["image_path"])
            != case["image_sha256"]
        ):
            raise ValueError("Source image changed during import")

    _finish(
        target,
        ["return.zip", "validated_edit.json", "verification.json"],
        exchange_id=manifest["exchange_id"],
    )

    return target / "validated_edit.json"


def export_edit_request(request_path, output_dir):
    # File boundary for a future correction viewer; this does not discover/select cases.
    request_path = Path(request_path).resolve(strict=True)
    request = _read_json(request_path)
    expected = {
        "version",
        "source_root",
        "image_manifest_ref",
        "base_annotations_ref",
        "mapping_ref",
        "review_cases",
        "proposal_evidence",
        "decisions",
    }

    if (
        not isinstance(request, dict)
        or set(request) != expected
        or type(request["version"]) is not int
        or request["version"] != 1
    ):
        raise ValueError("Expected a version 1 CVAT edit request with explicit references")

    _outside_inputs(output_dir, [request_path.parent])

    try:
        reviews = [
            ReviewItem(
                **{
                    **entry,
                    "image_ids": tuple(entry["image_ids"]),
                    "annotation_ids": tuple(entry["annotation_ids"]),
                }
            )
            for entry in request["review_cases"]
        ]
        decisions = [ReviewDecision(**entry) for entry in request["decisions"]]
        proposals = []

        for entry in request["proposal_evidence"]:
            replacements = [
                Annotation(
                    **{
                        **box,
                        "bbox_xyxy": tuple(box["bbox_xyxy"]),
                        "mapping_action": MappingAction(box["mapping_action"]),
                    }
                )
                for box in entry["replacement_annotations"]
            ]
            proposals.append(
                AnnotationChange(
                    **{
                        **entry,
                        "parent_annotation_ids": tuple(entry["parent_annotation_ids"]),
                        "replacement_annotations": tuple(replacements),
                    }
                )
            )
    except (TypeError, KeyError) as exc:
        raise ValueError("Malformed correction review/proposal/decision records") from exc

    return export_edit_package(
        request["source_root"],
        request["image_manifest_ref"],
        request["base_annotations_ref"],
        reviews,
        proposals,
        request["mapping_ref"],
        output_dir,
        decisions=decisions,
    )
