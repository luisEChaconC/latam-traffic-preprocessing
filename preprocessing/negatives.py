from .contracts import (
    Annotation,
    AnnotationObservation,
    ImageAssessment,
    ImageAssessmentDecision,
    ImageRecord,
    MappingAction,
    ReviewItem,
)
from .utils import stable_id

_ASSESSMENTS = frozenset({
    "verified_negative",
    "missing_annotation",
    "unknown",
    "complete_positive",
})


def _annotation_ref(source_ref: str) -> str:
    return source_ref.rsplit("#line=", 1)[0] if "#line=" in source_ref else source_ref


def _has_complete_label_parse(
    image: ImageRecord,
    annotations: list[Annotation],
    observations: list[AnnotationObservation],
) -> bool:
    if image.association_state != "associated" or len(image.annotation_refs) != 1:
        return False

    observations_by_ref = {}
    for row in observations:
        if row.source_ref in image.annotation_refs:
            observations_by_ref.setdefault(row.source_ref, []).append(row)

    for ref in image.annotation_refs:
        rows = observations_by_ref.get(ref, [])
        if len(rows) != 1:
            return False

        observation = rows[0]
        annotation_count = sum(_annotation_ref(row.source_ref) == ref for row in annotations)
        if (
            observation.parse_state != "parsed"
            or observation.label_state not in ("empty", "nonempty")
            or type(observation.record_count) is not int
            or observation.record_count < 0
            or observation.record_count != annotation_count
            or (observation.record_count == 0) != (observation.label_state == "empty")
        ):
            return False

    return True


def assess_images(
    images: list[ImageRecord],
    annotations: list[Annotation],
    observations: list[AnnotationObservation],
    decisions: list[ImageAssessmentDecision],
    *,
    base_annotations_ref: str,
    taxonomy_ref: str,
    target_classes: set[str],
) -> tuple[list[ImageAssessment], list[ReviewItem]]:
    # Empty/missing labels never establish a negative without an explicit decision.
    for name, value in (
        ("base_annotations_ref", base_annotations_ref),
        ("taxonomy_ref", taxonomy_ref),
    ):
        if type(value) is not str or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")

    if (
        type(target_classes) is not set
        or not target_classes
        or any(type(value) is not str or not value.strip() for value in target_classes)
    ):
        raise ValueError("target_classes must be a nonempty set of class names")

    images_by_id = {}
    for image in images:
        if type(image.image_id) is not str or not image.image_id.strip():
            raise ValueError("Images require nonempty IDs")
        if image.image_id in images_by_id:
            raise ValueError(f"Duplicate image ID: {image.image_id!r}")
        images_by_id[image.image_id] = image

    annotations_by_image = {image_id: [] for image_id in images_by_id}
    annotation_ids = set()
    for annotation in annotations:
        if annotation.annotation_id in annotation_ids:
            raise ValueError(f"Duplicate annotation ID: {annotation.annotation_id!r}")
        annotation_ids.add(annotation.annotation_id)
        if annotation.image_id not in images_by_id:
            raise ValueError(f"Annotation refers to unknown image: {annotation.image_id!r}")
        if annotation.mapping_action == MappingAction.MAP and (
            annotation.target_class not in target_classes
        ):
            raise ValueError(
                f"Mapped annotation has an unknown target class: {annotation.annotation_id!r}"
            )
        annotations_by_image[annotation.image_id].append(annotation)

    observations_by_image: dict[str, list[AnnotationObservation]] = {
        image_id: [] for image_id in images_by_id
    }
    observation_keys = set()
    for observation in observations:
        if observation.image_id is None:
            continue
        if observation.image_id not in images_by_id:
            raise ValueError(f"Observation refers to unknown image: {observation.image_id!r}")
        key = (observation.image_id, observation.source_ref)
        if key in observation_keys:
            raise ValueError(f"Duplicate annotation observation: {key!r}")
        observation_keys.add(key)
        observations_by_image[observation.image_id].append(observation)

    for image_id, image_observations in observations_by_image.items():
        for observation in image_observations:
            if observation.parse_state != "parsed":
                continue
            annotation_count = sum(
                _annotation_ref(row.source_ref) == observation.source_ref
                for row in annotations_by_image[image_id]
            )
            if (
                type(observation.record_count) is not int
                or observation.record_count != annotation_count
                or (observation.record_count == 0) != (observation.label_state == "empty")
                or (
                    observation.record_count > 0
                    and observation.label_state != "nonempty"
                )
            ):
                raise ValueError(
                    f"Parsed observation disagrees with annotations for image {image_id!r}"
                )

    decisions_by_image = {}
    decision_ids = set()
    for decision in decisions:
        if not isinstance(decision, ImageAssessmentDecision):
            raise ValueError("Expected ImageAssessmentDecision records")
        if decision.decision_id in decision_ids:
            raise ValueError(f"Duplicate image assessment decision ID: {decision.decision_id!r}")
        decision_ids.add(decision.decision_id)
        if decision.image_id not in images_by_id:
            raise ValueError(f"Decision refers to unknown image: {decision.image_id!r}")
        if decision.image_id in decisions_by_image:
            raise ValueError(f"Multiple assessment decisions for image: {decision.image_id!r}")
        if (
            decision.base_annotations_ref != base_annotations_ref
            or decision.taxonomy_ref != taxonomy_ref
        ):
            raise ValueError(f"Decision is stale for image: {decision.image_id!r}")
        if decision.assessment not in _ASSESSMENTS:
            raise ValueError(f"Unsupported assessment for image: {decision.image_id!r}")
        decisions_by_image[decision.image_id] = decision

    assessments = []
    reviews = []

    for image_id, image in sorted(images_by_id.items()):
        image_annotations = annotations_by_image[image_id]
        relevant = [
            row
            for row in image_annotations
            if row.mapping_action == MappingAction.MAP and row.target_class in target_classes
        ]
        decision = decisions_by_image.get(image_id)

        if decision is None:
            assessment = "unknown"
            evidence_ref = base_annotations_ref
            decision_ref = None
        else:
            assessment = decision.assessment
            evidence_ref = decision.evidence_ref
            decision_ref = decision.decision_id

        if assessment == "verified_negative" and relevant:
            raise ValueError(
                f"Image {image_id!r} has target annotations and cannot be verified negative"
            )
        if assessment == "complete_positive":
            if not relevant:
                raise ValueError(
                    f"Image {image_id!r} has no mapped target annotations"
                )
            if not _has_complete_label_parse(
                image, image_annotations, observations_by_image[image_id]
            ):
                raise ValueError(
                    f"Image {image_id!r} does not have a complete, consistent label parse"
                )

        assessments.append(
            ImageAssessment(
                image_id=image_id,
                base_annotations_ref=base_annotations_ref,
                taxonomy_ref=taxonomy_ref,
                assessment=assessment,
                evidence_ref=evidence_ref,
                decision_ref=decision_ref,
            )
        )

        if assessment in ("unknown", "missing_annotation"):
            reason = (
                "No explicit assessment decision; inspect the image and its labels."
                if assessment == "unknown"
                else "Relevant objects are present but their annotations are incomplete or absent."
            )
            reviews.append(
                ReviewItem(
                    review_id=stable_id(
                        "image-assessment-review-v1",
                        base_annotations_ref,
                        taxonomy_ref,
                        image_id,
                        assessment,
                    ),
                    kind="image_assessment",
                    image_ids=(image_id,),
                    annotation_ids=tuple(sorted(row.annotation_id for row in image_annotations)),
                    subject_ref=image_id,
                    base_artifact_ref=base_annotations_ref,
                    reason=reason,
                )
            )

    return assessments, reviews
