from collections import Counter, defaultdict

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
from .corrections import _ALREADY_COMPLIANT_RULE
from .validation import valid_box, valid_dimensions

_VEHICLE_CLASSES = {"motorcycle", "bicycle"}
_RELEVANT_CLASSES = {"pedestrian", "motorcycle", "bicycle"}


def build_correction_report(
    revision: str,
    annotations: list[Annotation],
    effective_annotations: list[Annotation],
    images: list[ImageRecord],
    proposals: list[CorrectionProposal],
    evidence: list[CorrectionEvidence],
    reviews: list[ReviewItem],
    decisions: list[ReviewDecision],
    changes: list[AnnotationChange],
    *,
    edited_review_ids: set[str] | None = None,
) -> dict:
    image_by_id = {image.image_id: image for image in images}
    annotations_by_id = {row.annotation_id: row for row in annotations}
    proposals_by_review = {row.review_id: row for row in proposals}
    reviews_by_id = {row.review_id: row for row in reviews}
    decisions_by_review = {row.review_id: row for row in decisions}
    decisions_by_id = {row.decision_id: row for row in decisions}
    edited_review_ids = edited_review_ids or set()

    if (
        len(image_by_id) != len(images)
        or len(annotations_by_id) != len(annotations)
        or len({row.annotation_id for row in effective_annotations})
        != len(effective_annotations)
        or len(proposals_by_review) != len(proposals)
        or len(reviews_by_id) != len(reviews)
        or len(decisions_by_review) != len(decisions)
        or len(decisions_by_id) != len(decisions)
    ):
        raise ValueError("Correction report inputs must have unique identities")
    if set(proposals_by_review) != set(reviews_by_id):
        raise ValueError("Correction proposals and review items must match")
    if set(edited_review_ids) - set(reviews_by_id):
        raise ValueError("Edited review IDs must refer to known correction reviews")
    if any(row.image_id not in image_by_id for row in annotations):
        raise ValueError("Correction report annotations require known images")
    if any(row.image_id not in image_by_id for row in effective_annotations):
        raise ValueError("Effective annotations require known images")

    dataset_ids = sorted({image.dataset_id for image in images})
    classes = _RELEVANT_CLASSES | {
        row.target_class for row in (*annotations, *effective_annotations)
    }
    annotation_counts = Counter(
        (image_by_id[row.image_id].dataset_id, row.target_class)
        for row in annotations
    )
    effective_counts = Counter(
        (image_by_id[row.image_id].dataset_id, row.target_class)
        for row in effective_annotations
    )
    eligible_by_class = defaultdict(set)
    held_by_class = defaultdict(set)
    eligible_by_dataset = defaultdict(set)
    held_by_dataset = defaultdict(set)
    invalid_boxes = Counter()
    unverifiable_boxes = Counter()
    unmapped_annotations = Counter()

    for row in annotations:
        image = image_by_id[row.image_id]
        dataset_class = (image.dataset_id, row.target_class)
        if row.target_class in _RELEVANT_CLASSES:
            if row.mapping_action == MappingAction.MAP:
                if image.decode_state == "readable":
                    eligible_by_class[dataset_class].add(image.image_id)
                    eligible_by_dataset[image.dataset_id].add(image.image_id)
                else:
                    held_by_class[dataset_class].add(image.image_id)
                    held_by_dataset[image.dataset_id].add(image.image_id)
            else:
                unmapped_annotations[dataset_class] += 1

            if not valid_dimensions(image.width, image.height):
                unverifiable_boxes[dataset_class] += 1
            elif not valid_box(row.bbox_xyxy, image.width, image.height):
                invalid_boxes[dataset_class] += 1

    candidate_pairs = Counter()
    for row in evidence:
        if row.state not in ("candidate", "ambiguous"):
            continue
        if row.vehicle_annotation_id is None or row.person_annotation_id is None:
            raise ValueError("Candidate evidence must identify both annotations")
        vehicle = annotations_by_id.get(row.vehicle_annotation_id)
        person = annotations_by_id.get(row.person_annotation_id)
        if (
            vehicle is None
            or person is None
            or vehicle.image_id != row.image_id
            or person.image_id != row.image_id
            or vehicle.target_class not in _VEHICLE_CLASSES
            or person.target_class != "pedestrian"
        ):
            raise ValueError("Candidate evidence has inconsistent annotation references")
        candidate_pairs[
            (image_by_id[row.image_id].dataset_id, vehicle.target_class)
        ] += 1

    counters = defaultdict(Counter)

    def proposal_classes(proposal: CorrectionProposal) -> set[str]:
        if proposal.target_class is not None:
            return {proposal.target_class}

        parent_classes = {
            annotations_by_id[parent_id].target_class
            for parent_id in proposal.parent_annotation_ids
            if parent_id in annotations_by_id
        }
        relevant = parent_classes & _RELEVANT_CLASSES
        return relevant or {"unassigned"}

    for proposal in proposals:
        if proposal.image_id not in image_by_id:
            raise ValueError("Correction proposals require known images")
        if any(parent not in annotations_by_id for parent in proposal.parent_annotation_ids):
            raise ValueError("Correction proposals require known parent annotations")
        dataset_id = image_by_id[proposal.image_id].dataset_id
        for target_class in proposal_classes(proposal):
            counts = counters[(dataset_id, target_class)]
            if proposal.state == "proposed":
                counts["proposed_changes"] += 1
                if proposal.rule_id == _ALREADY_COMPLIANT_RULE:
                    counts["already_compliant_instances"] += 1
            elif proposal.state == "unresolved":
                counts["unresolved_cases"] += 1

    accepted_decision_ids = set()
    consumed_parent_ids = set()
    changes_by_decision = {change.decision_ref: change for change in changes}
    if len(changes_by_decision) != len(changes):
        raise ValueError("Correction changes must reference unique decisions")

    for change in changes:
        decision = decisions_by_id.get(change.decision_ref)
        if decision is None or decision.outcome != "accept":
            raise ValueError("Applied correction changes require accepted decisions")
        proposal = proposals_by_review.get(decision.review_id)
        if proposal is None or proposal.image_id != change.image_id:
            raise ValueError("Applied correction changes require a matching proposal")
        dataset_id = image_by_id[change.image_id].dataset_id
        report_class = proposal.target_class or next(
            (
                annotations_by_id[parent_id].target_class
                for parent_id in proposal.parent_annotation_ids
                if annotations_by_id[parent_id].target_class in _VEHICLE_CLASSES
            ),
            "unassigned",
        )
        counts = counters[(dataset_id, report_class)]
        if decision.review_id in edited_review_ids:
            counts["edited_changes"] += 1
        else:
            counts["accepted_changes"] += 1
        accepted_decision_ids.add(decision.decision_id)

        for parent_id in change.parent_annotation_ids:
            parent = annotations_by_id.get(parent_id)
            if parent is None or parent.image_id != change.image_id:
                raise ValueError("Applied changes require known same-image parents")
            if parent_id in consumed_parent_ids:
                raise ValueError("A parent annotation cannot be consumed more than once")
            consumed_parent_ids.add(parent_id)
            counters[(dataset_id, parent.target_class)][
                "consumed_parent_annotations"
            ] += 1

        for replacement in change.replacement_annotations:
            counters[(dataset_id, replacement.target_class)][
                "replacement_instances"
            ] += 1

    for decision in decisions:
        proposal = proposals_by_review.get(decision.review_id)
        if proposal is None:
            raise ValueError("Review decisions require a matching proposal")
        if decision.outcome == "accept":
            if decision.decision_id not in accepted_decision_ids:
                raise ValueError("Accepted review decisions require an applied change")
            continue

        dataset_id = image_by_id[proposal.image_id].dataset_id
        for target_class in proposal_classes(proposal):
            counts = counters[(dataset_id, target_class)]
            if decision.outcome == "reject":
                counts["rejected_changes"] += 1
            elif decision.outcome == "defer":
                counts["deferred_changes"] += 1
            elif decision.outcome == "edit":
                counts["cvat_edit_pending"] += 1
            else:
                raise ValueError(f"Unsupported correction outcome: {decision.outcome}")
            if decision.outcome in ("edit", "defer"):
                counts["pending_cases"] += 1

    for review_id, proposal in proposals_by_review.items():
        if review_id not in decisions_by_review:
            dataset_id = image_by_id[proposal.image_id].dataset_id
            for target_class in proposal_classes(proposal):
                counters[(dataset_id, target_class)]["pending_cases"] += 1
    review_complete = all(
        review_id in decisions_by_review
        and decisions_by_review[review_id].outcome in ("accept", "reject")
        for review_id in reviews_by_id
    )

    by_dataset = []
    for dataset_id in dataset_ids:
        class_rows = []
        dataset_classes = sorted(
            classes
            | {
                target_class
                for report_dataset, target_class in counters
                if report_dataset == dataset_id
            }
        )
        for target_class in dataset_classes:
            key = (dataset_id, target_class)
            counts = counters[key]
            class_rows.append({
                "target_class": target_class,
                "eligible_images": len(eligible_by_class[key]),
                "base_annotations": annotation_counts[key],
                "candidate_pairs": candidate_pairs[key],
                "already_compliant_instances": counts["already_compliant_instances"],
                "proposed_changes": counts["proposed_changes"],
                "accepted_changes": counts["accepted_changes"],
                "edited_changes": counts["edited_changes"],
                "rejected_changes": counts["rejected_changes"],
                "deferred_changes": counts["deferred_changes"],
                "cvat_edit_pending": counts["cvat_edit_pending"],
                "pending_cases": counts["pending_cases"],
                "unresolved_cases": counts["unresolved_cases"],
                "invalid_boxes": invalid_boxes[key],
                "unverifiable_boxes": unverifiable_boxes[key],
                "unmapped_annotations": unmapped_annotations[key],
                "consumed_parent_annotations": counts[
                    "consumed_parent_annotations"
                ],
                "replacement_instances": counts["replacement_instances"],
                "restored_corrections": 0,
                "final_annotations": effective_counts[key],
            })
        by_dataset.append({
            "dataset_id": dataset_id,
            "eligible_images": len(eligible_by_dataset[dataset_id]),
            "held_images": len(held_by_dataset[dataset_id]),
            "by_target_class": class_rows,
        })

    return {
        "schema": "motorcycle-bicycle-correction-report",
        "schema_version": 1,
        "revision": revision,
        "state": "applied",
        "review_complete": review_complete,
        "by_dataset": by_dataset,
        "metric_definitions": {
            "eligible_images": (
                "Unique readable images with at least one mapped pedestrian, "
                "motorcycle or bicycle annotation; class rows count images "
                "containing that target class."
            ),
            "candidate_pairs": (
                "Evidence pairs in candidate or ambiguous state, attributed "
                "to the vehicle target class."
            ),
            "proposed_changes": (
                "Proposals with a replacement box; already-compliant cases "
                "are included."
            ),
            "already_compliant_instances": (
                "Proposed cases using the already-compliant rule; this is a "
                "subset of proposed_changes."
            ),
            "accepted_changes": (
                "Applied reviewer acceptances not originating from the "
                "validated CVAT-return review."
            ),
            "edited_changes": (
                "Applied acceptances from the validated CVAT-return review."
            ),
            "rejected_changes": "Review cases explicitly rejected by a reviewer.",
            "deferred_changes": (
                "Review cases explicitly deferred; they remain pending."
            ),
            "cvat_edit_pending": (
                "Cases sent for CVAT editing but not yet finally accepted."
            ),
            "pending_cases": (
                "Cases without a final decision, including defer and CVAT "
                "edit requests awaiting a validated return."
            ),
            "invalid_boxes": (
                "Input boxes that fail geometry validation when image "
                "dimensions are valid."
            ),
            "unverifiable_boxes": (
                "Input boxes whose image dimensions are missing or invalid."
            ),
            "unresolved_cases": (
                "Correction proposals explicitly emitted in unresolved state."
            ),
            "consumed_parent_annotations": (
                "Original annotations consumed by accepted changes, grouped "
                "by each parent's target class."
            ),
            "replacement_instances": (
                "Replacement annotations created by accepted changes, "
                "grouped by target class."
            ),
            "final_annotations": (
                "Annotations in the effective output, grouped by target class."
            ),
            "held_images": (
                "Images with a mapped relevant annotation that were not "
                "readable."
            ),
            "restored_corrections": (
                "Applied changes reversed by this restoration revision."
            ),
            "overlap": (
                "An ambiguous case involving multiple vehicle classes may "
                "be counted in each implicated class row."
            ),
        },
    }


def build_restoration_report(
    source_report: dict | None,
    revision: str,
    source_revision: str,
) -> dict:
    if source_report is None:
        return {
            "schema": "motorcycle-bicycle-correction-report",
            "schema_version": 1,
            "revision": revision,
            "state": "restored",
            "source_revision": source_revision,
            "source_report_available": False,
            "by_dataset": [],
            "limitations": [
                "The source application predates correction reporting; "
                "per-dataset restoration counts are unavailable."
            ],
        }

    if (
        type(source_report) is not dict
        or source_report.get("schema") != "motorcycle-bicycle-correction-report"
        or source_report.get("schema_version") != 1
        or type(source_report.get("by_dataset")) is not list
    ):
        raise ValueError("Source correction report is invalid")

    by_dataset = []
    restored_total = 0
    for dataset in source_report["by_dataset"]:
        if type(dataset) is not dict or type(dataset.get("by_target_class")) is not list:
            raise ValueError("Source correction report has invalid dataset rows")
        class_rows = []
        for source_row in dataset["by_target_class"]:
            if (
                type(source_row) is not dict
                or type(source_row.get("accepted_changes")) is not int
                or type(source_row.get("edited_changes")) is not int
                or type(source_row.get("base_annotations")) is not int
                or type(source_row.get("final_annotations")) is not int
            ):
                raise ValueError("Source correction report has invalid class rows")
            row = dict(source_row)
            row["annotations_before_restore"] = row["final_annotations"]
            row["restored_corrections"] = (
                row["accepted_changes"] + row["edited_changes"]
            )
            row["final_annotations"] = row["base_annotations"]
            restored_total += row["restored_corrections"]
            class_rows.append(row)
        by_dataset.append({
            **dataset,
            "by_target_class": class_rows,
        })

    return {
        **source_report,
        "revision": revision,
        "state": "restored",
        "source_revision": source_revision,
        "source_report_available": True,
        "restored_corrections": restored_total,
        "by_dataset": by_dataset,
    }
