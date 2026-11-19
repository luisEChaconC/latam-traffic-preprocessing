import csv
import hashlib
import html
import io
import json
import os
import re
import stat
import struct
import tempfile
import types
from collections import defaultdict
from dataclasses import asdict, fields
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints

from .contracts import (
    Annotation,
    AnnotationObservation,
    DuplicateCandidate,
    DuplicateDecision,
    ImageRecord,
    Issue,
    ReviewItem,
)
from .storage import write_json
from .utils import source_path
from .validation import valid_box, valid_dimensions

_HEADER = (
    "review_id",
    "subject_ref",
    "base_artifact_ref",
    "view_snapshot_id",
    "action",
    "selected_label_image_id",
)
_ROLES = {
    "candidates": DuplicateCandidate,
    "groups": DuplicateDecision,
    "review_items": ReviewItem,
    "images": ImageRecord,
    "annotations": Annotation,
    "observations": AnnotationObservation,
    "issues": Issue,
}
_CSS = (
    "body{font:16px sans-serif;margin:24px;color:#17212b;background:#fafafa}"
    "a{color:#07589c}nav{display:flex;gap:20px;margin:18px 0}h1{font-size:26px}"
    "h2{font-size:20px;margin:0 0 12px}.versions{display:flex;gap:24px;"
    "overflow-x:auto;align-items:flex-start;padding-bottom:12px}"
    ".version{flex:0 0 auto}img{display:block;max-width:100%;height:auto}"
    ".preview{display:flex;align-items:flex-start;background:#eee}"
    ".warning{background:#fff0ce;padding:12px;overflow-wrap:anywhere}"
    "button{font:inherit;cursor:pointer;padding:9px 14px;border:1px solid #07589c;"
    "border-radius:4px;background:white;color:#07589c}"
    "button[aria-pressed=true]{background:#07589c;color:white}"
    "button:focus-visible{outline:3px solid #c17400;outline-offset:2px}"
    ".choose{background:#07589c;color:white}.choose[aria-pressed=true]{background:#163d26}"
    "li{margin:12px 0}.toolbar{margin-bottom:22px}"
)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _matches(value, hint):
    origin, args = get_origin(hint), get_args(hint)

    if origin is types.UnionType:
        return any(_matches(value, part) for part in args)
    if origin is Literal:
        return value in args and type(value) is type(args[0])
    if origin is tuple:
        return type(value) is tuple and (
            all(_matches(item, args[0]) for item in value)
            if args[-1] is Ellipsis
            else len(value) == len(args)
            and all(_matches(item, kind) for item, kind in zip(value, args, strict=True))
        )
    if hint is float:
        return type(value) in (int, float)

    return type(value) is hint


def _records(rows, kind, identity=None):
    if type(rows) is not list:
        raise ValueError(f"{kind.__name__}: expected a list")

    hints = get_type_hints(kind)
    indexed = {}

    for row in rows:
        if type(row) is not kind:
            raise ValueError(f"Expected {kind.__name__}, got {type(row)}")

        for field in fields(row):
            if not _matches(getattr(row, field.name), hints[field.name]):
                raise ValueError(f"{kind.__name__}.{field.name}: invalid structural type")

        if identity:
            key = getattr(row, identity)

            if not key.strip() or key in indexed:
                raise ValueError(f"Empty or duplicate {identity}: {key!r}")

            indexed[key] = row

    return indexed


def _provenance(artifacts):
    if type(artifacts) is not dict or not _ROLES.keys() <= artifacts.keys():
        raise ValueError("All seven input artifact roles are required")

    result = {}

    for role, descriptor in sorted(artifacts.items()):
        required = ("path", "sha256", "record_type", "schema_version", "producer_ref")

        if (
            not isinstance(role, str)
            or type(descriptor) is not dict
            or any(
                type(descriptor.get(key)) is not str or not descriptor[key].strip()
                for key in required
            )
        ):
            raise ValueError(f"Invalid artifact descriptor: {role!r}")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", descriptor["sha256"]):
            raise ValueError(f"Invalid artifact digest: {role}")
        if role in _ROLES and descriptor["record_type"] != _ROLES[role].__name__:
            raise ValueError(f"Artifact record type mismatch: {role}")

        path = Path(descriptor["path"]).resolve(strict=True)

        if not path.is_file() or _sha(path) != descriptor["sha256"].lower():
            raise ValueError(f"Artifact digest mismatch: {path}")

        result[role] = {key: descriptor[key] for key in required}
        result[role]["path"] = str(path)
        result[role]["sha256"] = descriptor["sha256"].lower()

    return result


def _source_base(ref, known):
    # Literal known paths win over supported record-location suffixes.
    if ref in known:
        return ref

    match = re.fullmatch(r"(.+)#(?:line|row)=\d+", ref)

    return match[1] if match and match[1] in known else None


def _validate(candidates, groups, review_items, images, annotations, observations, issues):
    image_map = _records(images, ImageRecord, "image_id")
    annotation_map = _records(annotations, Annotation, "annotation_id")
    _records(groups, DuplicateDecision, "decision_id")
    _records(review_items, ReviewItem, "review_id")
    _records(candidates, DuplicateCandidate)
    _records(observations, AnnotationObservation)
    _records(issues, Issue, "issue_id")
    by_image = defaultdict(list)
    known = {ref for image in images for ref in (*image.annotation_refs, image.image_path)}

    for image in images:
        if not image.dataset_id.strip() or not image.image_path.strip():
            raise ValueError("Images require dataset IDs and paths")

    for annotation in annotations:
        if annotation.image_id not in image_map:
            raise ValueError(f"Unresolved annotation image: {annotation.annotation_id}")

        image = image_map[annotation.image_id]

        if _source_base(annotation.source_ref, known) not in image.annotation_refs:
            raise ValueError(f"Annotation source not associated: {annotation.annotation_id}")

        by_image[annotation.image_id].append(annotation)

    evidence = defaultdict(list)
    adjacency = defaultdict(set)
    runs = set()

    for candidate in candidates:
        if candidate.method != "sha256":
            continue

        left, right = candidate.left_image_id, candidate.right_image_id

        if left == right or candidate.distance is not None or not candidate.run_id.strip():
            raise ValueError("Exact candidates require distinct members, no distance and a run")
        if left not in image_map or right not in image_map:
            raise ValueError("Unresolved exact candidate member")

        runs.add(candidate.run_id)
        adjacency[left].add(right)
        adjacency[right].add(left)

    if len(runs) > 1:
        raise ValueError("Mixed exact candidate runs")

    components = {}

    for start in adjacency:
        if start in components:
            continue

        members, pending = set(), [start]

        while pending:
            member = pending.pop()

            if member not in members:
                members.add(member)
                pending.extend(adjacency[member] - members)

        for member in members:
            components[member] = members

    for group in groups:
        if len(group.image_ids) < 2 or len(set(group.image_ids)) != len(group.image_ids):
            raise ValueError("Invalid group membership")

        evidence[(group.evidence_ref, tuple(sorted(group.image_ids)))].append(group)

    selected = []
    selected_members = set()

    for review in sorted(review_items, key=lambda row: row.review_id):
        if review.kind != "exact_duplicates" or not all(
            value.strip() for value in (review.subject_ref, review.base_artifact_ref)
        ):
            raise ValueError("Exact review evidence and base revision are required")

        members = set(review.image_ids)
        matches = evidence[(review.subject_ref, tuple(sorted(review.image_ids)))]

        if len(members) != len(review.image_ids) or len(matches) != 1:
            raise ValueError("Review must match exactly one supplied group")
        if not members or any(components.get(member) != members for member in members):
            raise ValueError("Selected group differs from complete exact component")
        if selected_members & members:
            raise ValueError("Multiple selected reviews for one component")

        expected = {row.annotation_id for member in members for row in by_image[member]}

        if len(set(review.annotation_ids)) != len(review.annotation_ids) or expected != set(
            review.annotation_ids
        ):
            raise ValueError("Review annotation membership mismatch")

        selected_members.update(members)
        selected.append((review, matches[0]))

    # Explicit record ownership takes precedence over file-level association.
    refs_to_images = defaultdict(set)

    for image in images:
        for ref in (*image.annotation_refs, image.image_path):
            refs_to_images[ref].add(image.image_id)

    record_owners = defaultdict(set)

    for annotation in annotations:
        record_owners[annotation.source_ref].add(annotation.image_id)

    observation_map, issue_map = defaultdict(list), defaultdict(list)

    for rows, destination in ((observations, observation_map), (issues, issue_map)):
        for index, row in enumerate(rows):
            annotation_id = getattr(row, "annotation_id", None)

            if row.image_id is not None and row.image_id not in image_map:
                raise ValueError(f"Unresolved evidence image: {row.image_id}")
            if annotation_id in annotation_map:
                owner = annotation_map[annotation_id].image_id

                if row.image_id is not None and row.image_id != owner:
                    raise ValueError("Inconsistent issue image/annotation ownership")

                owners = {owner}
            elif row.image_id is not None:
                owners = {row.image_id}
            elif row.source_ref in known:
                owners = refs_to_images[row.source_ref] if annotation_id is None else set()
            elif row.source_ref in record_owners:
                owners = record_owners[row.source_ref]
            else:
                # Unowned record-level findings must not spread across a shared file.
                owners = set()

            for owner in owners:
                destination[owner].append((index, row))

    return image_map, by_image, observation_map, issue_map, selected


def _publish(path, data):
    # Publish a closed file atomically without replacing another writer's output.
    fd, name = tempfile.mkstemp(prefix=".viewer-", suffix=".tmp", dir=path.parent)

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)

        os.link(name, path)
    finally:
        os.unlink(name)


def _text(value):
    return html.escape(str(value), quote=True)


def _document(title, body):
    return (
        '<!doctype html><html lang="es"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_text(title)}</title><style>{_CSS}</style><body>"
        f'<h1 id="page-title">{_text(title)}</h1>{body}</body></html>'
    ).encode()


def _csv_row(values):
    stream = io.StringIO(newline="")
    csv.writer(stream).writerow(values)
    return stream.getvalue()


def _class_key(image, annotation):
    return (image.dataset_id, annotation.raw_class_id, annotation.raw_class_name)


def _caption(key):
    _, raw_id, name = key
    return name or raw_id or "Clase desconocida"


def _version_name(index):
    letters = ""

    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters

    return "Versión " + letters


def _version_problems(
    image, rows, observations, findings, ambiguous, frame_ok, undrawn, access_failed, has_base
):
    problems = []
    codes = {finding.code.casefold() for _, finding in findings}
    parsed_empty = any(
        row.parse_state == "parsed"
        and row.label_state == "empty"
        and row.record_count == 0
        and row.source_ref in image.annotation_refs
        for _, row in observations
    )
    partial = bool(rows) and (
        any(row.parse_state != "parsed" for _, row in observations)
        or bool(
            codes
            & {
                "invalid_yolo_record",
                "invalid_line",
                "missing_dimensions",
                "unreadable_annotation",
                "missing_annotation",
                "unsupported_format",
            }
        )
    )

    if access_failed and has_base:
        problems.append("Imagen no disponible; se muestra otra copia del grupo.")
    if ambiguous:
        if image.association_state.strip().casefold() == "ambiguous" or any(
            "ambiguous" in code for code in codes
        ):
            problems.append("Asociación de etiquetas ambigua. No se puede elegir esta versión.")
        elif rows or parsed_empty:
            problems.append(
                "No se pudo confirmar a qué imagen pertenecen las etiquetas. "
                "No se puede elegir esta versión."
            )
    if partial:
        problems.append("Etiquetas parcialmente convertidas; pueden faltar objetos en la vista.")
    if undrawn:
        message = (
            "1 caja no puede dibujarse" if undrawn == 1 else f"{undrawn} cajas no pueden dibujarse"
        )
        problems.append(message + "; la vista no muestra todos los objetos.")
        if has_base and not frame_ok:
            problems.append("Las dimensiones no coinciden o faltan; no se pueden ubicar las cajas.")
    if not rows:
        if not parsed_empty:
            if any(row.parse_state == "unsupported" for _, row in observations):
                problems.append(
                    "No se pueden leer estas etiquetas. No se puede elegir esta versión."
                )
            else:
                problems.append(
                    "Etiquetas no disponibles o no leídas. No se puede elegir esta versión."
                )
    if "invalid_geometry" in codes and not undrawn:
        problems.append("Hay cajas con geometría dudosa; comprueba su posición antes de elegir.")

    handled = {
        "invalid_geometry",
        "invalid_yolo_record",
        "invalid_line",
        "missing_dimensions",
        "missing_annotation",
        "unreadable_annotation",
        "unsupported_format",
        "ambiguous_association",
        "missing_image_hash",
        "invalid_image_hash",
    }

    if any(
        finding.severity in ("error", "warning") and finding.code.casefold() not in handled
        for _, finding in findings
    ):
        problems.append(
            "Se detectaron problemas adicionales en esta versión; "
            "la comparación puede estar incompleta."
        )

    return problems


def _prepare_group(
    root, output, number, review, group, image_map, labels, obs, issues, palette, maximum
):
    from PIL import Image, ImageDraw

    members = [image_map[key] for key in sorted(review.image_ids)]
    hashes = [image.image_hash for image in members]
    good_hashes = all(
        isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value) for value in hashes
    )
    hash_ok = good_hashes and len({value.lower() for value in hashes}) == 1
    warnings = (
        [] if hash_ok else ["Missing, invalid or inconsistent group SHA-256; selection blocked."]
    )
    access = {}
    failed_images = set()
    changed_images = set()
    base, render_source, original_size = None, None, None

    try:
        for image in members:
            try:
                path = source_path(root, image.image_path)

                if not stat.S_ISREG(path.stat().st_mode):
                    raise OSError("Not a regular image file")
                if not isinstance(image.image_hash, str) or not re.fullmatch(
                    r"[a-fA-F0-9]{64}", image.image_hash
                ):
                    raise ValueError("No valid recorded SHA-256")

                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()

                    if digest != image.image_hash.lower():
                        hash_ok = False
                        changed_images.add(image.image_id)
                        raise ValueError("Changed image bytes: SHA-256 mismatch; selection blocked")

                    if base is None:
                        stream.seek(0)

                        with Image.open(stream) as pixels:
                            pixels.load()
                            original_size = pixels.size
                            base = pixels.convert("RGB")
                            base.thumbnail(maximum, Image.Resampling.LANCZOS)

                        render_source = image.image_id

                access[image.image_id] = "SHA-256 verified"
            except (
                OSError,
                ValueError,
                SyntaxError,
                struct.error,
                Image.DecompressionBombError,
            ) as exc:
                access[image.image_id] = str(exc)
                failed_images.add(image.image_id)
                warnings.append(f"{image.image_id}: {exc}")

        if base is None:
            warnings.append("No verified decodable visual base; selection blocked.")

        versions = []
        group_path = "index.html"
        preview_dir = output / f"previews/g{number:06d}"
        preview_dir.mkdir(parents=True)

        for index, image in enumerate(members, 1):
            rows = sorted(labels[image.image_id], key=lambda row: row.annotation_id)
            observations = obs[image.image_id]
            findings = issues[image.image_id]
            ambiguous = image.association_state.strip().casefold() != "associated" or any(
                "ambiguous" in finding.code.casefold() for _, finding in findings
            )
            observed_empty = any(
                row.parse_state == "parsed"
                and row.label_state == "empty"
                and row.record_count == 0
                and row.source_ref in image.annotation_refs
                for _, row in observations
            )
            states = [f"{row.parse_state}/{row.label_state}" for _, row in observations]
            state = "Observed empty" if observed_empty and not rows else ", ".join(states)
            state = state or (
                "Missing" if image.association_state == "missing" else "Unknown context"
            )

            if ambiguous:
                state += "; unresolved ownership/association"

            frame_ok = (
                base is not None
                and valid_dimensions(image.width, image.height)
                and (image.width, image.height) == original_size
            )
            failures = []

            for row in rows:
                if not frame_ok:
                    failures.append("Overlay unavailable: original frame unknown or inconsistent")
                elif not valid_box(row.bbox_xyxy, image.width, image.height):
                    failures.append("Invalid geometry: nonfinite, extent or original bounds")
                else:
                    failures.append("")

            preview = None

            if base is not None:
                preview = f"previews/g{number:06d}/v{index:04d}.png"

                with base.copy() as canvas:
                    draw = ImageDraw.Draw(canvas)

                    for row, failure in zip(rows, failures, strict=True):
                        if failure:
                            continue

                        sx, sy = canvas.width / image.width, canvas.height / image.height
                        x1, y1, x2, y2 = row.bbox_xyxy
                        box = (
                            min(canvas.width - 1, round(x1 * sx)),
                            min(canvas.height - 1, round(y1 * sy)),
                            min(canvas.width - 1, round(x2 * sx)),
                            min(canvas.height - 1, round(y2 * sy)),
                        )
                        color = palette[_class_key(image, row)]
                        draw.rectangle(box, outline=color, width=2)
                        # Full Unicode captions are in HTML; raster captions use Pillow's font.
                        caption = _caption(_class_key(image, row)).encode(
                            "ascii", "backslashreplace"
                        )
                        draw.text((box[0], max(0, box[1] - 12)), caption.decode(), fill=color)

                    data = io.BytesIO()
                    canvas.save(data, format="PNG")
                    _publish(output / preview, data.getvalue())

            eligible = bool(
                hash_ok and base is not None and not ambiguous and (rows or observed_empty)
            )
            prerequisites = []

            if not hash_ok:
                prerequisites.append("Group hashes are not verified consistent")
            if base is None:
                prerequisites.append("No verified visual base")
            if ambiguous:
                prerequisites.append("Unresolved label ownership")
            if not rows and not observed_empty:
                prerequisites.append("No actual supplied label set or parsed-empty observation")

            versions.append(
                {
                    "image_id": image.image_id,
                    "problems": _version_problems(
                        image,
                        rows,
                        observations,
                        findings,
                        ambiguous,
                        frame_ok,
                        sum(bool(value) for value in failures),
                        image.image_id in failed_images and image.image_id not in changed_images,
                        base is not None,
                    ),
                    "annotation_ids": [row.annotation_id for row in rows],
                    "observation_indices": [i for i, _ in observations],
                    "issue_ids": [row.issue_id for _, row in findings],
                    "preview_path": preview,
                    "preview_failure": None if preview else "No verified decodable base",
                    "access": access[image.image_id],
                    "state": state,
                    "frame_matches": frame_ok,
                    "supplied_count": len(rows),
                    "drawn_count": failures.count(""),
                    "undrawn_count": sum(bool(value) for value in failures),
                    "observation_record_counts": [row.record_count for _, row in observations],
                    "choose_labels": eligible,
                    "missing_prerequisites": prerequisites,
                    "object_failures": {
                        row.annotation_id: failure
                        for row, failure in zip(rows, failures, strict=True)
                        if failure
                    },
                }
            )

        problems = []

        if changed_images:
            problems.append("Los bytes de la imagen cambiaron. No se puede elegir en este grupo.")
        elif not hash_ok:
            problems.append(
                "No se pudo confirmar que las imágenes sean idénticas. "
                "No se puede elegir en este grupo."
            )
        if base is None:
            problems.append("Imagen no disponible. No se puede elegir en este grupo.")

        return {
            "problems": problems,
            "review": {
                **asdict(review),
                "image_ids": list(review.image_ids),
                "annotation_ids": list(review.annotation_ids),
            },
            "group": {**asdict(group), "image_ids": list(group.image_ids)},
            "page_path": group_path,
            "sha256": hashes,
            "render_source_image_id": render_source,
            "original_size": list(original_size) if original_size else None,
            "preview_size": list(base.size) if base else None,
            "scale_xy": [base.width / original_size[0], base.height / original_size[1]]
            if base
            else None,
            "warnings": warnings,
            "versions": versions,
        }
    finally:
        if base is not None:
            base.close()


_SCRIPT = r"""
(() => {
    const data = JSON.parse(document.getElementById("review-data").textContent);
    const selections = new Map();
    const panels = Array.from(document.querySelectorAll(".group"));
    const overview = document.getElementById("overview");
    const downloadButton = document.getElementById("download");

    function show(index) {
        const active = Number.isInteger(index) && index >= 0 && index < panels.length;
        panels.forEach((panel, i) => { panel.hidden = !active || i !== index; });
        overview.hidden = active;
        const title = active ? `Grupo ${index + 1} de ${panels.length}` : "Índice";
        document.getElementById("page-title").textContent = title;
        document.title = title;
        document.querySelectorAll("[data-choose]").forEach(button => {
            const selected = selections.get(Number(button.dataset.group));
            button.setAttribute("aria-pressed", String(selected === Number(button.dataset.choose)));
        });
        downloadButton.textContent = `Descargar selecciones (${selections.size})`;
        window.scrollTo(0, 0);
    }

    function choose(groupIndex, versionIndex) {
        if (!Number.isInteger(groupIndex) || !Number.isInteger(versionIndex)) return;
        const group = data.groups[groupIndex];
        if (!group || !group.versions[versionIndex]) return;
        selections.set(groupIndex, versionIndex);
        show(groupIndex + 1);
    }

    function csvCell(value) {
        return /[",\r\n]/.test(value) ? '"' + value.replace(/"/g, '""') + '"' : value;
    }

    function download() {
        const rows = [data.header];
        data.groups.forEach((group, index) => {
            const member = group.versions[selections.get(index)];
            if (member) rows.push([...group.prefix, "choose_labels", member]);
        });
        const csv = rows.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
        const url = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
        const link = document.createElement("a");
        link.href = url;
        link.download = data.filename;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    document.addEventListener("click", event => {
        const button = event.target.closest("button");
        if (!button) return;
        if (button === downloadButton) download();
        else if (button.hasAttribute("data-open")) show(Number(button.dataset.open));
        else if (button.hasAttribute("data-choose")) {
            choose(Number(button.dataset.group), Number(button.dataset.choose));
        } else if (button.hasAttribute("data-skip")) {
            const index = Number(button.dataset.skip);
            selections.delete(index);
            show(index + 1);
        }
    });
    document.getElementById("viewer").hidden = false;
    show(-1);
})();
"""


def _navigation(index, entries):
    buttons = []

    if index:
        buttons.append(f'<button type="button" data-open="{index - 1}">Anterior</button>')

    buttons.append(f'<button type="button" data-skip="{index}">Siguiente sin elegir</button>')
    buttons.append('<button type="button" data-open="-1">Índice</button>')
    return "<nav>" + "".join(buttons) + "</nav>"


def _group_view(index, entries):
    entry = entries[index]
    nav = _navigation(index, entries)
    body = f'<section class="group" id="group-{index + 1:06d}" hidden>' + nav
    body += "".join(
        '<p class="warning">' + _text(problem) + "</p>" for problem in entry["problems"]
    )

    if not any(version["choose_labels"] for version in entry["versions"]):
        body += (
            "<p>No hay versiones disponibles para elegir. "
            "Puedes continuar sin registrar una decisión.</p>"
        )

    body += '<div class="versions">'
    preview_width, preview_height = entry["preview_size"] or (640, 240)

    for i, version in enumerate(entry["versions"]):
        name = _version_name(i + 1)
        body += f'<section class="version" style="width:{max(320, preview_width)}px">'
        body += f'<h2>{name}</h2><div class="preview" style="height:{preview_height}px">'

        if version["preview_path"]:
            body += f'<img loading="lazy" src="{version["preview_path"]}" alt="{name}">'
        else:
            body += '<p class="warning">Imagen no disponible.</p>'

        body += f"</div><p>{version['supplied_count']} objetos</p>"

        if version["choose_labels"]:
            body += (
                f'<button type="button" class="choose" data-group="{index}" '
                f'data-choose="{i}" aria-pressed="false">Elegir esta versión</button>'
            )

        body += "".join(
            '<p class="warning">' + _text(problem) + "</p>" for problem in version["problems"]
        )
        body += "</section>"

    return body + "</div>" + nav + "</section>"


def _viewer_page(entries, snapshot, filename):
    data = {
        "header": list(_HEADER),
        "filename": filename,
        "groups": [
            {
                "prefix": [
                    entry["review"]["review_id"],
                    entry["review"]["subject_ref"],
                    entry["review"]["base_artifact_ref"],
                    snapshot,
                ],
                "versions": [
                    version["image_id"] if version["choose_labels"] else None
                    for version in entry["versions"]
                ],
            }
            for entry in entries
        ],
    }
    # JSON is data, never executable source; escape the HTML script terminator and separators.
    payload = (
        json.dumps(data, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    body = (
        "<noscript><p>Activa JavaScript para elegir y descargar las selecciones.</p></noscript>"
        '<main id="viewer" hidden><div class="toolbar">'
        '<p class="warning">Las selecciones se conservan durante esta sesión. '
        "Descarga el CSV antes de cerrar o recargar.</p>"
        '<button type="button" id="download">Descargar selecciones</button></div>'
        '<section id="overview"><ul>'
    )
    body += "".join(
        f'<li><button type="button" data-open="{index}">Grupo {index + 1}</button>'
        f" · {len(entry['versions'])} versiones</li>"
        for index, entry in enumerate(entries)
    )
    body += "</ul>"

    if not entries:
        body += "<p>No hay grupos para revisar.</p>"

    body += "</section>" + "".join(_group_view(i, entries) for i in range(len(entries)))
    body += '</main><script type="application/json" id="review-data">' + payload + "</script>"
    body += "<script>" + _SCRIPT + "</script>"
    return _document("Índice", body)


def export_duplicate_label_review(
    root: Path,
    output_dir: Path,
    decisions_csv: Path,
    *,
    candidates: list[DuplicateCandidate],
    groups: list[DuplicateDecision],
    review_items: list[ReviewItem],
    images: list[ImageRecord],
    annotations: list[Annotation],
    observations: list[AnnotationObservation],
    issues: list[Issue],
    input_artifacts: dict[str, dict[str, str]],
    max_preview_size: tuple[int, int] = (960, 720),
) -> Path:
    # Export a pinned revision as local pages and a separate header-only preference CSV.
    root = Path(root).resolve(strict=True)
    output, decisions = Path(output_dir).absolute(), Path(decisions_csv).absolute()

    if not root.is_dir():
        raise ValueError("Source root must be an existing directory")
    if (
        type(max_preview_size) is not tuple
        or len(max_preview_size) != 2
        or any(
            type(value) is not int or value < 1 or value > limit
            for value, limit in zip(max_preview_size, (960, 720), strict=True)
        )
    ):
        raise ValueError("Preview bounds must be positive integers within 960 x 720")
    if os.path.lexists(output) or os.path.lexists(decisions):
        raise FileExistsError("Export and preference CSV destinations must be fresh")
    if not output.parent.is_dir() or not decisions.parent.is_dir():
        raise ValueError("Output and CSV parents must already exist")

    output, decisions = output.resolve(), decisions.resolve()
    artifacts = _provenance(input_artifacts)
    protected = [root, *(Path(item["path"]).parent for item in artifacts.values())]

    if any(
        path.is_relative_to(base) or base.is_relative_to(path)
        for path in (output, decisions)
        for base in protected
    ):
        raise ValueError("Outputs must be outside sources and input artifact directories")
    if decisions.is_relative_to(output) or output.is_relative_to(decisions):
        raise ValueError("Preference CSV must be outside the export bundle")

    image_map, labels, obs, findings, selected = _validate(
        candidates, groups, review_items, images, annotations, observations, issues
    )
    keys = sorted(
        {_class_key(image_map[row.image_id], row) for row in annotations},
        key=lambda key: json.dumps(key, ensure_ascii=True),
    )
    palette = {key: "#" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:6] for key in keys}
    output.mkdir()
    (output / "previews").mkdir()

    try:
        entries = [
            _prepare_group(
                root,
                output,
                number,
                review,
                group,
                image_map,
                labels,
                obs,
                findings,
                palette,
                max_preview_size,
            )
            for number, (review, group) in enumerate(selected, 1)
        ]
        # Recheck evidence after rendering; no filesystem snapshot is promised.
        _provenance(artifacts)
        from PIL import __version__ as pillow_version

        manifest = {
            "schema_version": 1,
            "generator": {
                "version": "duplicate-label-viewer-v3",
                "source_sha256": _sha(Path(__file__)),
            },
            "preference_csv": {
                "schema_version": 2,
                "fields": list(_HEADER),
                "actions": ["choose_labels"],
                "download_filename": decisions.name,
                "storage": "in-memory document session; reload clears selections",
            },
            "input_artifacts": artifacts,
            "settings": {
                "max_preview_size": list(max_preview_size),
                "Pillow": pillow_version,
                "orientation": "first stored frame; no explicit EXIF transpose",
                "rasterization": "round scaled edges; map boundary edges to last raster pixel",
                "font": "Pillow default; ASCII backslash escapes in raster; full Unicode in HTML",
                "font_metrics": "Pillow default; caption offset 12 pixels; outline width 2",
                "palette": [
                    {"dataset_raw_id_name": list(key), "color": palette[key]} for key in keys
                ],
            },
            "groups": entries,
        }
        write_json(output / "bundle.json", manifest)
        snapshot = _sha(output / "bundle.json")

        for entry in entries:
            for version in entry["versions"]:
                if version["preview_path"] and not (output / version["preview_path"]).is_file():
                    raise OSError(f"Missing declared preview: {version['preview_path']}")

        page = _viewer_page(entries, snapshot, decisions.name)
        _publish(decisions, _csv_row(_HEADER).encode("utf-8"))
        _publish(output / "index.html", page)
    except Exception as exc:
        raise RuntimeError(f"Incomplete viewer export at {output}: {exc}") from exc

    return output / "index.html"
