import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image

from .contracts import (
    Annotation,
    AnnotationChange,
    CorrectionEvidence,
    CorrectionProposal,
    ImageRecord,
    MappingAction,
    ReviewDecision,
    ReviewItem,
)
from .utils import source_path, stable_id
from .validation import valid_box, valid_dimensions


def _pair_metrics(person: Annotation, vehicle: Annotation) -> dict[str, float]:
    px1, py1, px2, py2 = person.bbox_xyxy
    vx1, vy1, vx2, vy2 = vehicle.bbox_xyxy

    intersection_width = max(0.0, min(px2, vx2) - max(px1, vx1))
    intersection_height = max(0.0, min(py2, vy2) - max(py1, vy1))
    person_area = (px2 - px1) * (py2 - py1)
    vehicle_width = vx2 - vx1
    vehicle_height = vy2 - vy1
    person_center_x = (px1 + px2) / 2
    person_center_y = (py1 + py2) / 2
    vehicle_center_x = (vx1 + vx2) / 2
    vehicle_center_y = (vy1 + vy2) / 2

    return {
        "intersection_over_person_area": (
            intersection_width * intersection_height / person_area
        ),
        "normalized_center_distance": (
            math.hypot(
                person_center_x - vehicle_center_x,
                person_center_y - vehicle_center_y,
            )
            / math.hypot(vehicle_width, vehicle_height)
        ),
        "person_vehicle_height_ratio": (py2 - py1) / vehicle_height,
        "relative_vertical_position": (
            person_center_y - vehicle_center_y
        ) / vehicle_height,
    }

_ALREADY_COMPLIANT_RULE = "already_compliant_remove_person_v1"


def _box_contains(outer, inner) -> bool:
    ox1, oy1, ox2, oy2 = outer
    ix1, iy1, ix2, iy2 = inner
    return ox1 <= ix1 and oy1 <= iy1 and ix2 <= ox2 and iy2 <= oy2


def _is_disabled_rule(rule: Mapping[str, object]) -> bool:
    return all(value is None for value in rule.values())


def _is_candidate(metrics: dict[str, float], rule: Mapping[str, object]) -> bool:
    overlap = metrics["intersection_over_person_area"]
    close = metrics["normalized_center_distance"] <= float(
        rule["max_normalized_center_distance"]
    )
    plausible_size = (
        float(rule["min_person_vehicle_height_ratio"])
        <= metrics["person_vehicle_height_ratio"]
        <= float(rule["max_person_vehicle_height_ratio"])
    )
    plausible_vertical_position = (
        float(rule["min_relative_vertical_position"])
        <= metrics["relative_vertical_position"]
        <= float(rule["max_relative_vertical_position"])
    )

    return (
        (
            overlap >= float(rule["min_intersection_over_person_area"])
            or close
        )
        and plausible_size
        and plausible_vertical_position
    )


def _make_review_case(
    image: ImageRecord,
    parents: list[Annotation],
    *,
    base_annotations_ref: str,
    policy_ref: str,
    state: Literal["proposed", "unresolved"],
    reason: str,
    target_class: str | None = None,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
    rule_id: str | None = None,
) -> tuple[CorrectionProposal, ReviewItem]:
    parent_ids = tuple(sorted(row.annotation_id for row in parents))
    review_id = stable_id(
        "motorcycle-bicycle-review-v1",
        base_annotations_ref,
        image.image_id,
        *parent_ids,
    )
    proposal_id = stable_id("motorcycle-bicycle-proposal-v1", review_id)
    proposal = CorrectionProposal(
        proposal_id=proposal_id,
        review_id=review_id,
        image_id=image.image_id,
        state=state,
        parent_annotation_ids=parent_ids,
        target_class=target_class,
        bbox_xyxy=bbox_xyxy,
        rule_id=rule_id,
        evidence_ref=f"correction-evidence:{proposal_id}",
        policy_ref=policy_ref,
        reason=reason,
    )
    review = ReviewItem(
        review_id=review_id,
        kind="motorcycle_bicycle_correction",
        image_ids=(image.image_id,),
        annotation_ids=parent_ids,
        subject_ref=proposal_id,
        base_artifact_ref=base_annotations_ref,
        reason=reason,
    )
    return proposal, review


def _make_unresolved_evidence(
    image: ImageRecord,
    proposal: CorrectionProposal,
    parents: list[Annotation],
    classes: Mapping[str, str],
) -> list[CorrectionEvidence]:
    rows = []
    for parent in parents:
        is_vehicle = parent.target_class in (classes["motorcycle"], classes["bicycle"])
        rows.append(
            CorrectionEvidence(
                evidence_id=stable_id(proposal.proposal_id, parent.annotation_id),
                image_id=image.image_id,
                proposal_id=proposal.proposal_id,
                vehicle_annotation_id=parent.annotation_id if is_vehicle else None,
                person_annotation_id=(
                    parent.annotation_id if parent.target_class == classes["person"] else None
                ),
                intersection_over_person_area=None,
                normalized_center_distance=None,
                person_vehicle_height_ratio=None,
                relative_vertical_position=None,
                state="unresolved",
            )
        )
    return rows


def propose_changes(
    root: Path,
    images: list[ImageRecord],
    annotations: list[Annotation],
    policy: Mapping[str, object],
    *,
    base_annotations_ref: str,
) -> tuple[list[CorrectionProposal], list[ReviewItem], list[CorrectionEvidence]]:
    """Generate evidence-backed proposals without changing effective annotations."""
    if type(base_annotations_ref) is not str or not base_annotations_ref.strip():
        raise ValueError("A pinned base annotation reference is required")

    source_ref = policy.get("_source_ref")
    if (
        type(source_ref) is not dict
        or type(source_ref.get("path")) is not str
        or type(source_ref.get("sha256")) is not str
    ):
        raise ValueError("Load the correction policy with load_correction_policy() first")

    policy_path = Path(source_ref["path"]).resolve(strict=True)
    policy_digest = source_ref["sha256"]
    policy_ref = f"{policy_path}#sha256={policy_digest}"
    classes = policy.get("classes")
    rules = policy.get("candidate_rules")
    if (
        type(classes) is not dict
        or set(classes) != {"person", "motorcycle", "bicycle"}
        or type(rules) is not dict
        or set(rules) != {"motorcycle", "bicycle"}
    ):
        raise ValueError("Malformed loaded correction policy")

    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Source root must be a directory")

    image_by_id = {image.image_id: image for image in images}
    if len(image_by_id) != len(images):
        raise ValueError("Image manifest contains duplicate image IDs")

    annotation_by_id: dict[str, Annotation] = {}
    labels_by_image: dict[str, list[Annotation]] = defaultdict(list)
    relevant_classes = set(classes.values())
    for annotation in annotations:
        if annotation.annotation_id in annotation_by_id:
            raise ValueError(f"Duplicate annotation ID: {annotation.annotation_id}")
        if annotation.image_id not in image_by_id:
            raise ValueError(f"Annotation references unknown image: {annotation.annotation_id}")
        annotation_by_id[annotation.annotation_id] = annotation
        if annotation.target_class in relevant_classes:
            labels_by_image[annotation.image_id].append(annotation)

    proposals: list[CorrectionProposal] = []
    review_items: list[ReviewItem] = []
    evidence: list[CorrectionEvidence] = []

    for image_id, image_labels in sorted(labels_by_image.items()):
        image = image_by_id[image_id]
        labels = sorted(image_labels, key=lambda row: row.annotation_id)

        invalid = [
            row.annotation_id
            for row in labels
            if row.mapping_action != MappingAction.MAP
            or not valid_box(row.bbox_xyxy, image.width, image.height)
        ]
        if invalid:
            proposal, review = _make_review_case(
                image,
                labels,
                base_annotations_ref=base_annotations_ref,
                policy_ref=policy_ref,
                state="unresolved",
                reason=f"Invalid mapping or geometry: {', '.join(invalid)}",
            )
            proposals.append(proposal)
            review_items.append(review)
            evidence.extend(_make_unresolved_evidence(image, proposal, labels, classes))
            continue

        if (
            image.decode_state != "readable"
            or image.association_state != "associated"
            or not valid_dimensions(image.width, image.height)
            or not image.image_hash
        ):
            proposal, review = _make_review_case(
                image,
                labels,
                base_annotations_ref=base_annotations_ref,
                policy_ref=policy_ref,
                state="unresolved",
                reason="Image is unreadable or lacks pinned dimensions/hash",
            )
            proposals.append(proposal)
            review_items.append(review)
            evidence.extend(_make_unresolved_evidence(image, proposal, labels, classes))
            continue

        try:
            image_path = source_path(root, image.image_path)
            if not image_path.is_file():
                raise ValueError("Image file is missing")
            with image_path.open("rb") as stream:
                current_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            with Image.open(image_path) as decoded:
                decoded.load()
                dimensions_match = decoded.size == (image.width, image.height)
        except (OSError, ValueError) as exc:
            proposal, review = _make_review_case(
                image,
                labels,
                base_annotations_ref=base_annotations_ref,
                policy_ref=policy_ref,
                state="unresolved",
                reason=f"Image verification failed: {exc}",
            )
            proposals.append(proposal)
            review_items.append(review)
            evidence.extend(_make_unresolved_evidence(image, proposal, labels, classes))
            continue

        if current_hash.lower() != image.image_hash.lower() or not dimensions_match:
            proposal, review = _make_review_case(
                image,
                labels,
                base_annotations_ref=base_annotations_ref,
                policy_ref=policy_ref,
                state="unresolved",
                reason="Image hash or dimensions differ from the manifest",
            )
            proposals.append(proposal)
            review_items.append(review)
            evidence.extend(_make_unresolved_evidence(image, proposal, labels, classes))
            continue

        people = [row for row in labels if row.target_class == classes["person"]]
        vehicles = [
            row
            for row in labels
            if row.target_class in (classes["motorcycle"], classes["bicycle"])
        ]

        if not people or not vehicles:
            for row in people + vehicles:
                is_vehicle = row in vehicles
                evidence.append(
                    CorrectionEvidence(
                        evidence_id=stable_id("unchanged", image_id, row.annotation_id),
                        image_id=image_id,
                        proposal_id=None,
                        vehicle_annotation_id=row.annotation_id if is_vehicle else None,
                        person_annotation_id=None if is_vehicle else row.annotation_id,
                        intersection_over_person_area=None,
                        normalized_center_distance=None,
                        person_vehicle_height_ratio=None,
                        relative_vertical_position=None,
                        state="unchanged",
                    )
                )
            continue

        graph: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
        metrics_by_pair: dict[tuple[str, str], dict[str, float]] = {}
        candidate_pairs: set[tuple[str, str]] = set()

        for vehicle in vehicles:
            rule_name = (
                "motorcycle"
                if vehicle.target_class == classes["motorcycle"]
                else "bicycle"
            )
            rule = rules[rule_name]
            if type(rule) is not dict:
                raise ValueError(f"Malformed candidate rule: {rule_name}")
            disabled_rule = _is_disabled_rule(rule)

            for person in people:
                metrics = _pair_metrics(person, vehicle)
                pair = (vehicle.annotation_id, person.annotation_id)
                metrics_by_pair[pair] = metrics
                if not disabled_rule and _is_candidate(metrics, rule):
                    candidate_pairs.add(pair)
                    vehicle_node = ("vehicle", vehicle.annotation_id)
                    person_node = ("person", person.annotation_id)
                    graph[vehicle_node].add(person_node)
                    graph[person_node].add(vehicle_node)

        proposal_for_pair: dict[tuple[str, str], tuple[str, str]] = {}
        visited: set[tuple[str, str]] = set()

        for start in sorted(graph):
            if start in visited:
                continue

            component: set[tuple[str, str]] = set()
            pending = [start]
            while pending:
                node = pending.pop()
                if node in visited:
                    continue
                visited.add(node)
                component.add(node)
                pending.extend(graph[node] - visited)

            vehicle_ids = sorted(key for kind, key in component if kind == "vehicle")
            person_ids = sorted(key for kind, key in component if kind == "person")
            parents = [annotation_by_id[key] for key in vehicle_ids + person_ids]

            if len(vehicle_ids) != 1 or len(person_ids) != 1:
                proposal, review = _make_review_case(
                    image,
                    parents,
                    base_annotations_ref=base_annotations_ref,
                    policy_ref=policy_ref,
                    state="unresolved",
                    reason="Multiple candidate occupants or vehicles; human review required",
                )
                pair_state = "ambiguous"
            else:
                vehicle = annotation_by_id[vehicle_ids[0]]
                person = annotation_by_id[person_ids[0]]
                rule_name = (
                    "motorcycle"
                    if vehicle.target_class == classes["motorcycle"]
                    else "bicycle"
                )
                already_included = _box_contains(
                    vehicle.bbox_xyxy,
                    person.bbox_xyxy,
                )

                if already_included:
                    joint_box = vehicle.bbox_xyxy
                    rule_id = _ALREADY_COMPLIANT_RULE
                    reason = (
                        "Person box is inside the vehicle box; confirm whether "
                        "this is the same occupant. Acceptance removes only the "
                        "person annotation."
                    )
                else:
                    boxes = (vehicle.bbox_xyxy, person.bbox_xyxy)
                    joint_box = (
                        min(box[0] for box in boxes),
                        min(box[1] for box in boxes),
                        max(box[2] for box in boxes),
                        max(box[3] for box in boxes),
                    )
                    rule_id = f"{rule_name}_joint_box_v1"
                    reason = "Possible occupant association; human confirmation required"

                touches_border = any(
                    x1 == 0 or y1 == 0 or x2 == image.width or y2 == image.height
                    for x1, y1, x2, y2 in (vehicle.bbox_xyxy, person.bbox_xyxy)
                )
                if touches_border:
                    reason += "; a box touches the image boundary"

                proposal, review = _make_review_case(
                    image,
                    parents,
                    base_annotations_ref=base_annotations_ref,
                    policy_ref=policy_ref,
                    state="proposed",
                    reason=reason,
                    target_class=vehicle.target_class,
                    bbox_xyxy=joint_box,
                    rule_id=rule_id,
                )
                pair_state = "candidate"

            proposals.append(proposal)
            review_items.append(review)
            for vehicle_id in vehicle_ids:
                for person_id in person_ids:
                    pair = (vehicle_id, person_id)
                    if pair in candidate_pairs:
                        proposal_for_pair[pair] = (proposal.proposal_id, pair_state)

        for vehicle in vehicles:
            for person in people:
                pair = (vehicle.annotation_id, person.annotation_id)
                metrics = metrics_by_pair[pair]
                linked = proposal_for_pair.get(pair)
                evidence.append(
                    CorrectionEvidence(
                        evidence_id=stable_id("pair-evidence-v1", image_id, *pair),
                        image_id=image_id,
                        proposal_id=linked[0] if linked else None,
                        vehicle_annotation_id=vehicle.annotation_id,
                        person_annotation_id=person.annotation_id,
                        intersection_over_person_area=metrics["intersection_over_person_area"],
                        normalized_center_distance=metrics["normalized_center_distance"],
                        person_vehicle_height_ratio=metrics["person_vehicle_height_ratio"],
                        relative_vertical_position=metrics["relative_vertical_position"],
                        state=linked[1] if linked else "not_candidate",
                    )
                )

        linked_vehicles = {vehicle_id for vehicle_id, _ in proposal_for_pair}
        linked_people = {person_id for _, person_id in proposal_for_pair}
        for row in vehicles:
            if row.annotation_id not in linked_vehicles:
                evidence.append(
                    CorrectionEvidence(
                        evidence_id=stable_id("unchanged", image_id, row.annotation_id),
                        image_id=image_id,
                        proposal_id=None,
                        vehicle_annotation_id=row.annotation_id,
                        person_annotation_id=None,
                        intersection_over_person_area=None,
                        normalized_center_distance=None,
                        person_vehicle_height_ratio=None,
                        relative_vertical_position=None,
                        state="unchanged",
                    )
                )
        for row in people:
            if row.annotation_id not in linked_people:
                evidence.append(
                    CorrectionEvidence(
                        evidence_id=stable_id("unchanged", image_id, row.annotation_id),
                        image_id=image_id,
                        proposal_id=None,
                        vehicle_annotation_id=None,
                        person_annotation_id=row.annotation_id,
                        intersection_over_person_area=None,
                        normalized_center_distance=None,
                        person_vehicle_height_ratio=None,
                        relative_vertical_position=None,
                        state="unchanged",
                    )
                )

    with policy_path.open("rb") as stream:
        final_policy_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if final_policy_digest != policy_digest:
        raise ValueError("Correction policy changed while proposals were being generated")

    return proposals, review_items, evidence

def accepted_change_from_proposal(
    proposal: CorrectionProposal,
    review: ReviewItem,
    decision: ReviewDecision,
    annotations: list[Annotation],
) -> AnnotationChange | None:
    if decision.outcome not in ("accept", "reject", "edit", "defer"):
        raise ValueError(f"Unsupported review outcome: {decision.outcome!r}")

    if (
        decision.review_id != proposal.review_id
        or review.review_id != proposal.review_id
        or review.subject_ref != proposal.proposal_id
        or review.kind != "motorcycle_bicycle_correction"
        or review.image_ids != (proposal.image_id,)
        or set(review.annotation_ids) != set(proposal.parent_annotation_ids)
        or decision.base_artifact_ref != review.base_artifact_ref
    ):
        raise ValueError("Proposal, review and decision do not refer to the same case")

    if (
        not isinstance(decision.decision_id, str)
        or not decision.decision_id.strip()
        or not isinstance(decision.actor, str)
        or not decision.actor.strip()
    ):
        raise ValueError("An accepted correction requires a decision ID and reviewer")

    if decision.outcome != "accept":
        return None

    if proposal.state != "proposed":
        raise ValueError("Only a proposed correction can be accepted")

    annotations_by_id = {}
    for annotation in annotations:
        if annotation.annotation_id in annotations_by_id:
            raise ValueError(f"Duplicate annotation ID: {annotation.annotation_id}")
        annotations_by_id[annotation.annotation_id] = annotation

    try:
        parents = [
            annotations_by_id[annotation_id]
            for annotation_id in proposal.parent_annotation_ids
        ]
    except KeyError as exc:
        raise ValueError(f"Proposal references missing annotation {exc.args[0]}") from exc

    if any(parent.image_id != proposal.image_id for parent in parents):
        raise ValueError("Proposal contains a parent from another image")

    vehicles = [
        parent
        for parent in parents
        if parent.target_class in ("motorcycle", "bicycle")
    ]
    if (
        len(vehicles) != 1
        or not any(parent.target_class == "pedestrian" for parent in parents)
        or any(
            parent.target_class not in ("motorcycle", "bicycle", "pedestrian")
            for parent in parents
        )
    ):
        raise ValueError("An accepted proposal must merge one vehicle and its occupant(s)")

    vehicle = vehicles[0]
    if (
        proposal.target_class != vehicle.target_class
        or proposal.bbox_xyxy is None
        or proposal.rule_id is None
    ):
        raise ValueError("Proposal replacement does not match its vehicle")

    change_id = stable_id(
        "motorcycle-bicycle-change-v1",
        proposal.proposal_id,
        decision.decision_id,
    )

    if proposal.rule_id == _ALREADY_COMPLIANT_RULE:
        people = [row for row in parents if row.target_class == "pedestrian"]
        if (
            len(parents) != 2
            or len(vehicles) != 1
            or len(people) != 1
            or proposal.bbox_xyxy != vehicles[0].bbox_xyxy
        ):
            raise ValueError("Invalid already-compliant removal proposal")

        return AnnotationChange(
            change_id=change_id,
            image_id=proposal.image_id,
            base_annotations_ref=review.base_artifact_ref,
            parent_annotation_ids=(people[0].annotation_id,),
            replacement_annotations=(),
            rule_id=proposal.rule_id,
            decision_ref=decision.decision_id,
        )

    replacement = Annotation(
        annotation_id=stable_id(
            "motorcycle-bicycle-proposal-replacement-v1", proposal.proposal_id
        ),
        image_id=proposal.image_id,
        source_ref=f"derived:correction:{change_id}:0",
        raw_class_id=None,
        raw_class_name=None,
        bbox_xyxy=proposal.bbox_xyxy,
        target_class=proposal.target_class,
        mapping_action=MappingAction.MAP,
    )

    return AnnotationChange(
        change_id=change_id,
        image_id=proposal.image_id,
        base_annotations_ref=review.base_artifact_ref,
        parent_annotation_ids=proposal.parent_annotation_ids,
        replacement_annotations=(replacement,),
        rule_id=proposal.rule_id,
        decision_ref=decision.decision_id,
    )

def apply_review_decisions(
    annotations: list[Annotation],
    images: list[ImageRecord],
    proposals: list[CorrectionProposal],
    reviews: list[ReviewItem],
    decisions: list[ReviewDecision],
    *,
    base_annotations_ref: str,
) -> tuple[list[Annotation], list[AnnotationChange]]:
    proposals_by_review = {row.review_id: row for row in proposals}
    reviews_by_id = {row.review_id: row for row in reviews}

    if len(proposals_by_review) != len(proposals):
        raise ValueError("Proposals contain duplicate review IDs")
    if len(reviews_by_id) != len(reviews):
        raise ValueError("Review items contain duplicate IDs")
    if proposals_by_review.keys() != reviews_by_id.keys():
        raise ValueError("Every proposal must have exactly one review item")

    for review_id, proposal in proposals_by_review.items():
        review = reviews_by_id[review_id]
        if (
            review.subject_ref != proposal.proposal_id
            or review.image_ids != (proposal.image_id,)
            or set(review.annotation_ids) != set(proposal.parent_annotation_ids)
            or review.base_artifact_ref != base_annotations_ref
        ):
            raise ValueError(f"Review does not match proposal {proposal.proposal_id}")

    decision_ids = set()
    decided_reviews = set()
    accepted_decisions = []
    accepted_changes = []

    for decision in decisions:
        if (
            not decision.decision_id.strip()
            or not decision.review_id.strip()
            or decision.decision_id in decision_ids
            or decision.review_id in decided_reviews
        ):
            raise ValueError("Decisions contain empty or duplicate IDs")
        if decision.review_id not in proposals_by_review:
            raise ValueError(f"Decision references unknown review {decision.review_id}")
        if decision.base_artifact_ref != base_annotations_ref:
            raise ValueError(f"Decision {decision.decision_id} refers to a stale base")

        proposal = proposals_by_review[decision.review_id]
        review = reviews_by_id[decision.review_id]
        change = accepted_change_from_proposal(
            proposal, review, decision, annotations
        )

        decision_ids.add(decision.decision_id)
        decided_reviews.add(decision.review_id)

        if change is not None:
            accepted_changes.append(change)
            accepted_decisions.append(decision)

    effective_annotations = apply_changes(
        annotations,
        accepted_changes,
        accepted_decisions,
        base_annotations_ref=base_annotations_ref,
        images=images,
    )
    return effective_annotations, accepted_changes

def apply_changes(
    annotations: list[Annotation],
    changes: list[AnnotationChange],
    decisions: list[ReviewDecision],
    *,
    base_annotations_ref: str,
    images: list[ImageRecord] | None = None,
) -> list[Annotation]:
    """Apply only accepted changes to the exact annotation base reviewed."""
    if type(base_annotations_ref) is not str or not base_annotations_ref.strip():
        raise ValueError("A pinned base annotation reference is required")

    annotations_by_id = {}
    for annotation in annotations:
        if not annotation.annotation_id.strip() or annotation.annotation_id in annotations_by_id:
            raise ValueError("Base annotations contain an empty or duplicate annotation ID")
        annotations_by_id[annotation.annotation_id] = annotation

    images_by_id = {}
    if images is not None:
        images_by_id = {image.image_id: image for image in images}
        if len(images_by_id) != len(images):
            raise ValueError("Image manifest contains duplicate image IDs")

    decisions_by_review = {}
    decisions_by_id = {}
    decision_ids = set()
    for decision in decisions:
        if (
            not decision.decision_id.strip()
            or not decision.review_id.strip()
            or decision.decision_id in decision_ids
        ):
            raise ValueError("Review decisions contain an empty or duplicate decision ID")
        if decision.review_id in decisions_by_review:
            raise ValueError(f"Duplicate decision for review {decision.review_id}")
        if decision.base_artifact_ref != base_annotations_ref:
            raise ValueError(f"Decision {decision.decision_id} refers to a stale base")
        if decision.outcome not in ("accept", "reject", "edit", "defer"):
            raise ValueError(f"Unsupported outcome for decision {decision.decision_id}")
        if not decision.actor.strip():
            raise ValueError(f"Decision {decision.decision_id} requires a reviewer")

        decision_ids.add(decision.decision_id)
        decisions_by_review[decision.review_id] = decision
        decisions_by_id[decision.decision_id] = decision

    changes_by_decision = {}
    for change in changes:
        if not change.change_id.strip() or change.change_id in {
            row.change_id for row in changes if row is not change
        }:
            raise ValueError("Changes contain an empty or duplicate change ID")
        if change.base_annotations_ref != base_annotations_ref:
            raise ValueError(f"Change {change.change_id} refers to a stale base")
        if not change.parent_annotation_ids or len(
            set(change.parent_annotation_ids)
        ) != len(change.parent_annotation_ids):
            raise ValueError(f"Change {change.change_id} has invalid parent IDs")

        if not change.decision_ref.strip():
            raise ValueError(f"Change {change.change_id} has an empty decision reference")
        if change.decision_ref in changes_by_decision:
            raise ValueError(
                f"Multiple changes reference decision {change.decision_ref}"
            )
        changes_by_decision[change.decision_ref] = change

        for parent_id in change.parent_annotation_ids:
            parent = annotations_by_id.get(parent_id)
            if parent is None:
                raise ValueError(f"Change {change.change_id} references missing parent {parent_id}")
            if parent.image_id != change.image_id:
                raise ValueError(f"Change {change.change_id} has a parent from another image")

    decisions_without_changes = decision_ids - set(changes_by_decision)
    if decisions_without_changes:
        raise ValueError(
            "Decisions reference unknown changes: "
            f"{sorted(decisions_without_changes)}"
        )

    consumed_parent_ids = set()
    replacement_rows = []
    replacement_ids = set()

    for decision_id, change in sorted(changes_by_decision.items()):
        decision = decisions_by_id.get(decision_id)

        # No decision, rejection, deferral, or a CVAT edit awaiting acceptance leaves
        # the current annotations untouched.
        if decision is None or decision.outcome != "accept":
            continue

        if consumed_parent_ids.intersection(change.parent_annotation_ids):
            raise ValueError("An annotation parent is consumed by multiple accepted changes")

        parents = [annotations_by_id[key] for key in change.parent_annotation_ids]

        if not change.replacement_annotations:
            if (
                change.rule_id != _ALREADY_COMPLIANT_RULE
                or len(parents) != 1
                or parents[0].target_class != "pedestrian"
            ):
                raise ValueError("Invalid person-only removal change")

            image = images_by_id.get(change.image_id)
            if (
                image is None
                or image.decode_state != "readable"
                or not valid_dimensions(image.width, image.height)
                or not valid_box(parents[0].bbox_xyxy, image.width, image.height)
            ):
                raise ValueError(
                    f"Removal {change.change_id} has invalid image or parent geometry"
                )

            consumed_parent_ids.add(parents[0].annotation_id)
            continue

        if change.rule_id == _ALREADY_COMPLIANT_RULE:
            raise ValueError(
                "Already-compliant change must not have replacement annotations"
            )
        if len(change.replacement_annotations) != 1:
            raise ValueError(f"Accepted merge {change.change_id} must have one joint box")

        vehicle_parents = [
            row for row in parents if row.target_class in ("motorcycle", "bicycle")
        ]
        if len(vehicle_parents) != 1:
            raise ValueError(f"Change {change.change_id} must consume exactly one vehicle")
        if any(
            row.target_class not in ("motorcycle", "bicycle", "pedestrian")
            for row in parents
        ):
            raise ValueError(f"Change {change.change_id} consumes an unrelated class")

        replacement = change.replacement_annotations[0]
        if (
            replacement.image_id != change.image_id
            or replacement.target_class != vehicle_parents[0].target_class
            or replacement.mapping_action != MappingAction.MAP
        ):
            raise ValueError(f"Change {change.change_id} has an invalid replacement class or image")

        image = images_by_id.get(change.image_id)
        if (
            image is None
            or image.decode_state != "readable"
            or not valid_dimensions(image.width, image.height)
        ):
            raise ValueError(
                f"Accepted change {change.change_id} requires readable image dimensions"
            )

        if not valid_box(replacement.bbox_xyxy, image.width, image.height):
            raise ValueError(f"Accepted change {change.change_id} has an invalid replacement box")

        for parent in parents:
            if not valid_box(parent.bbox_xyxy, image.width, image.height):
                raise ValueError(f"Change {change.change_id} consumes an invalid parent box")

        replacement_id = stable_id(
            "motorcycle-bicycle-replacement-v1", change.change_id, 0
        )
        if replacement_id in annotations_by_id or replacement_id in replacement_ids:
            raise ValueError(f"Replacement ID collision for change {change.change_id}")

        # The merged box is derived from multiple source rows, so it must not claim
        # one parent's raw class or source row as its own provenance.
        derived = replace(
            replacement,
            annotation_id=replacement_id,
            source_ref=f"derived:correction:{change.change_id}:0",
            raw_class_id=None,
            raw_class_name=None,
            mapping_action=MappingAction.MAP,
        )
        replacement_rows.append((change.change_id, derived))
        replacement_ids.add(replacement_id)
        consumed_parent_ids.update(change.parent_annotation_ids)

    retained = [
        row for row in annotations if row.annotation_id not in consumed_parent_ids
    ]
    retained.extend(
        row for _, row in sorted(replacement_rows, key=lambda item: item[0])
    )
    return retained

class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    result = {}

    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)

        try:
            repeated = key in result
        except TypeError as exc:
            raise ValueError("Correction policy keys must be scalar values") from exc

        if repeated:
            raise ValueError(f"Duplicate correction policy key: {key!r}")

        result[key] = loader.construct_object(value_node, deep=deep)

    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _unique_mapping,
)


def load_correction_policy(path: Path) -> dict[str, object]:
    """Load a version-1 policy; an all-null class rule is disabled."""
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()

    try:
        policy = yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader)
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid correction policy YAML: {path}") from exc

    required = {
        "version",
        "revision",
        "classes",
        "convention",
        "eligibility",
        "metric_definitions",
        "candidate_rules",
        "review",
    }
    if type(policy) is not dict or set(policy) != required:
        raise ValueError("Correction policy has missing or unexpected top-level fields")

    if type(policy["version"]) is not int or policy["version"] != 1:
        raise ValueError("Only correction policy version 1 is supported")
    if type(policy["revision"]) is not str or not policy["revision"].strip():
        raise ValueError("Correction policy revision must be a nonempty string")

    expected_classes = {"person", "motorcycle", "bicycle"}
    classes = policy["classes"]
    if (
        type(classes) is not dict
        or set(classes) != expected_classes
        or any(type(value) is not str or not value.strip() for value in classes.values())
        or len(set(classes.values())) != len(classes)
    ):
        raise ValueError("Policy must map person, motorcycle and bicycle to distinct classes")

    expected_convention = {
        "joint_box_includes_visible_occupants": True,
        "remove_duplicate_occupant_person_on_accept": True,
        "use_visible_extent_only": True,
    }
    if policy["convention"] != expected_convention:
        raise ValueError("Unsupported or incomplete occupant convention")

    expected_eligibility = {
        "require_readable_image": True,
        "require_mapped_annotations": True,
        "coordinate_space": "original_pixel_xyxy",
    }
    if policy["eligibility"] != expected_eligibility:
        raise ValueError("Unsupported or incomplete correction eligibility policy")

    expected_metrics = {
        "intersection_over_person_area":
            "intersection_area / person_box_area",
        "normalized_center_distance":
            "center_distance / vehicle_box_diagonal",
        "person_vehicle_height_ratio":
            "person_box_height / vehicle_box_height",
        "relative_vertical_position":
            "(person_center_y - vehicle_center_y) / vehicle_box_height",
    }
    if policy["metric_definitions"] != expected_metrics:
        raise ValueError("Correction metric definitions differ from the supported version")

    threshold_names = {
        "min_intersection_over_person_area",
        "max_normalized_center_distance",
        "min_person_vehicle_height_ratio",
        "max_person_vehicle_height_ratio",
        "min_relative_vertical_position",
        "max_relative_vertical_position",
    }
    rules = policy["candidate_rules"]
    if type(rules) is not dict or set(rules) != {"motorcycle", "bicycle"}:
        raise ValueError("Policy must define rules for motorcycle and bicycle")

    for vehicle in ("motorcycle", "bicycle"):
        rule = rules[vehicle]
        if type(rule) is not dict or set(rule) != threshold_names:
            raise ValueError(f"Policy rule {vehicle!r} has missing or unexpected thresholds")

        if all(value is None for value in rule.values()):
            continue
        if any(value is None for value in rule.values()):
            raise ValueError(
                f"{vehicle}: thresholds must be numeric or all null to disable the rule"
            )

        values = {}
        for name, value in rule.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Policy requires a finite numeric value for {vehicle}.{name}")
            values[name] = float(value)

        if not 0 <= values["min_intersection_over_person_area"] <= 1:
            raise ValueError(f"{vehicle}: overlap threshold must be between 0 and 1")
        if values["max_normalized_center_distance"] <= 0:
            raise ValueError(f"{vehicle}: center-distance threshold must be positive")
        if (
            values["min_person_vehicle_height_ratio"] <= 0
            or values["max_person_vehicle_height_ratio"]
            <= values["min_person_vehicle_height_ratio"]
        ):
            raise ValueError(f"{vehicle}: height-ratio thresholds are invalid")
        if (
            values["min_relative_vertical_position"]
            > values["max_relative_vertical_position"]
        ):
            raise ValueError(f"{vehicle}: vertical-position thresholds are reversed")

    if policy["review"] != {
        "automatic_application": False,
        "require_decision_for_every_case": True,
    }:
        raise ValueError("Version 1 requires human review and forbids automatic application")

    policy["_source_ref"] = {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return policy