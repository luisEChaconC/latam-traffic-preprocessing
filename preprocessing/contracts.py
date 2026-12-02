import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from .utils import stable_id


class MappingAction(StrEnum):
    # How to handle a source class when preparing the final labels.
    UNMAPPED = "unmapped"
    MAP = "map"
    EXCLUDE = "exclude"
    IGNORE = "ignore"
    REQUIRES_RELABEL = "requires_relabel"


@dataclass(frozen=True)
class DatasetSpec:
    # Where a dataset is stored, its label format and its original classes.
    dataset_id: str
    root: str
    images_dir: str
    labels_dir: str
    classes: dict[str, str]
    annotation_format: str = "yolo_bbox"

    def __post_init__(self) -> None:
        if not self.dataset_id.strip():
            raise ValueError("dataset_id must not be empty")
        if self.images_dir == self.labels_dir:
            raise ValueError("Image and label directories must differ")


@dataclass(frozen=True)
class SourceFile:
    # An original file and the details needed to check whether it has changed.
    dataset_id: str
    path: str
    kind: str
    sha256: str | None
    size_bytes: int | None
    read_state: str


@dataclass(frozen=True)
class ImageRecord:
    # An image's ID, location, size and links to its labels.
    image_id: str
    dataset_id: str
    image_path: str
    original_split: str | None
    annotation_refs: tuple[str, ...]
    association_state: str
    width: int | None
    height: int | None
    decode_state: str
    image_hash: str | None
    perceptual_hash: str | None = None


@dataclass(frozen=True)
class AnnotationObservation:
    # What was found in a label file, without assuming the labels are complete.
    image_id: str | None
    source_ref: str
    declared_format: str | None
    parse_state: str
    label_state: str
    record_count: int | None


@dataclass(frozen=True)
class Annotation:
    # One box in image pixels, with its original class and any assigned final class.
    annotation_id: str
    image_id: str
    source_ref: str
    raw_class_id: str | None
    raw_class_name: str | None
    bbox_xyxy: tuple[float, float, float, float]
    target_class: str | None = None
    mapping_action: MappingAction = MappingAction.UNMAPPED

@dataclass(frozen=True)
class GeneratedAnnotation:
    # A model-generated label that has passed image-frame geometry validation.
    annotation_id: str
    image_id: str
    dataset_id: str
    target_class: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    run_id: str
    origin: Literal["prelabel"] = "prelabel"

    def __post_init__(self) -> None:
        for name in (
            "annotation_id",
            "image_id",
            "dataset_id",
            "target_class",
            "run_id",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

        if type(self.origin) is not str or self.origin != "prelabel":
            raise ValueError("Generated annotation origin must be 'prelabel'")

        if (
            type(self.bbox_xyxy) is not tuple
            or len(self.bbox_xyxy) != 4
            or any(type(value) is not float or not math.isfinite(value)
                   for value in self.bbox_xyxy)
        ):
            raise ValueError("Generated annotation box must contain four finite floats")

        x1, y1, x2, y2 = self.bbox_xyxy
        if not (0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError("Generated annotation box must have positive extent")

        if (
            type(self.confidence) is not float
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence must be finite and between zero and one")


@dataclass(frozen=True)
class PrelabelImageOutcome:
    # The latest processing outcome for one image in a prelabel run.
    run_id: str
    image_id: str
    dataset_id: str
    status: Literal["pending", "complete", "skipped", "failed"]
    generated_label_count: int
    error: str | None = None
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "image_id", "dataset_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

        if type(self.status) is not str or self.status not in (
            "pending",
            "complete",
            "skipped",
            "failed",
        ):
            raise ValueError(f"Unsupported prelabel image status: {self.status!r}")

        if type(self.generated_label_count) is not int or self.generated_label_count < 0:
            raise ValueError("generated_label_count must be a nonnegative integer")

        for name in ("error", "skip_reason"):
            value = getattr(self, name)
            if value is not None and (type(value) is not str or not value.strip()):
                raise ValueError(f"{name} must be nonempty text or None")

        if self.status == "failed":
            if self.error is None or self.skip_reason is not None:
                raise ValueError("Failed outcomes require error and cannot have skip_reason")
        elif self.status == "skipped":
            if self.skip_reason is None or self.error is not None:
                raise ValueError("Skipped outcomes require skip_reason and cannot have error")
        elif self.error is not None or self.skip_reason is not None:
            raise ValueError("Only failed or skipped outcomes may have a reason")

        if self.status != "complete" and self.generated_label_count != 0:
            raise ValueError("Only complete outcomes may contain generated labels")

@dataclass(frozen=True)
class Issue:
    # A problem found in a file, image or label, with enough detail to review it.
    issue_id: str
    stage: str
    code: str
    severity: str
    source_ref: str
    message: str
    image_id: str | None = None
    annotation_id: str | None = None
    source_text: str | None = None


def issue(
    stage: str,
    code: str,
    source_ref: str,
    message: str,
    *,
    image_id: str | None = None,
    annotation_id: str | None = None,
    source_text: str | None = None,
    severity: str = "error",
) -> Issue:
    # Create a problem record with a repeatable ID and a link to its source.
    return Issue(
        issue_id=stable_id(
            "issue",
            stage,
            code,
            source_ref,
            image_id or "",
            annotation_id or "",
        ),
        stage=stage,
        code=code,
        severity=severity,
        source_ref=source_ref,
        message=message,
        image_id=image_id,
        annotation_id=annotation_id,
        source_text=source_text,
    )


@dataclass(frozen=True)
class FormattingChange:
    # The text before and after a formatting change, with its original line number.
    source_ref: str
    line_number: int
    before: str
    after: str


@dataclass(frozen=True)
class ClassRule:
    # How one original class should be mapped or handled, and why.
    dataset_id: str
    raw_class_key: str
    action: MappingAction
    target_class: str | None
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.action, MappingAction) or self.action == MappingAction.UNMAPPED:
            raise ValueError("Rules need an explicit mapping action")
        if (self.action == MappingAction.MAP) != bool(self.target_class):
            raise ValueError("Only map rules must specify a target class")
        if not self.reason.strip():
            raise ValueError("Rules require a reason")


@dataclass
class FileInventory:
    # Source files and file-level issues before image discovery and association.
    files: list[SourceFile]
    issues: list[Issue]


@dataclass
class SourceInventory:
    # The files, images and problems found when checking the source folders.
    files: list[SourceFile]
    images: list[ImageRecord]
    issues: list[Issue]


@dataclass
class CanonicalResult:
    # Labels in the common box format, plus file checks and any problems found.
    annotations: list[Annotation]
    observations: list[AnnotationObservation]
    issues: list[Issue]
    formatting_changes: list[FormattingChange]


@dataclass(frozen=True)
class DuplicateCandidate:
    # Two images that may be copies or look nearly the same.
    left_image_id: str
    right_image_id: str
    method: Literal["sha256", "phash"]
    distance: int | None
    run_id: str


@dataclass(frozen=True)
class DuplicateDecision:
    # Whether images are duplicates, which one to keep and any label differences.
    decision_id: str
    image_ids: tuple[str, ...]
    relationship: Literal["exact_duplicate", "near_duplicate", "distinct", "unresolved"]
    representative_id: str | None
    label_conflict: bool
    reason: str
    evidence_ref: str


@dataclass(frozen=True)
class ReviewItem:
    # A case that needs someone to review it before a change is made.
    review_id: str
    kind: str
    image_ids: tuple[str, ...]
    annotation_ids: tuple[str, ...]
    subject_ref: str
    base_artifact_ref: str
    reason: str


@dataclass(frozen=True)
class ReviewDecision:
    # A reviewer's decision about a case and the data version they checked.
    decision_id: str
    review_id: str
    base_artifact_ref: str
    outcome: Literal["accept", "reject", "edit", "defer"]
    actor: str
    payload_ref: str | None
    reason: str


@dataclass(frozen=True)
class AnnotationChange:
    # Labels to add, remove, replace or merge, tied to the version being changed.
    change_id: str
    image_id: str
    base_annotations_ref: str
    parent_annotation_ids: tuple[str, ...]
    replacement_annotations: tuple[Annotation, ...]
    rule_id: str | None
    decision_ref: str

@dataclass(frozen=True)
class CorrectionProposal:
    proposal_id: str
    review_id: str
    image_id: str
    state: Literal["proposed", "unchanged", "unresolved"]
    parent_annotation_ids: tuple[str, ...]
    target_class: str | None
    bbox_xyxy: tuple[float, float, float, float] | None
    rule_id: str | None
    evidence_ref: str
    policy_ref: str
    reason: str

    def __post_init__(self) -> None:
        for name in (
            "proposal_id",
            "review_id",
            "image_id",
            "evidence_ref",
            "policy_ref",
            "reason",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

        if self.state not in ("proposed", "unchanged", "unresolved"):
            raise ValueError("Unsupported correction proposal state")

        if len(set(self.parent_annotation_ids)) != len(self.parent_annotation_ids):
            raise ValueError("Proposal parent annotation IDs must be unique")

        if self.state == "proposed":
            if len(self.parent_annotation_ids) < 2:
                raise ValueError("A joint-box proposal requires at least two parent annotations")
            if type(self.target_class) is not str or not self.target_class.strip():
                raise ValueError("A proposed correction requires a target class")
            if self.rule_id is None or not self.rule_id.strip():
                raise ValueError("A proposed correction requires a policy rule ID")
            if (
                type(self.bbox_xyxy) is not tuple
                or len(self.bbox_xyxy) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in self.bbox_xyxy)
            ):
                raise ValueError("A proposed correction requires four finite box coordinates")
        elif self.target_class is not None or self.bbox_xyxy is not None:
            raise ValueError("Only proposed corrections may include a replacement box")

@dataclass(frozen=True)
class CorrectionEvidence:
    evidence_id: str
    image_id: str
    proposal_id: str | None
    vehicle_annotation_id: str | None
    person_annotation_id: str | None
    intersection_over_person_area: float | None
    normalized_center_distance: float | None
    person_vehicle_height_ratio: float | None
    relative_vertical_position: float | None
    state: Literal[
        "candidate",
        "not_candidate",
        "ambiguous",
        "unchanged",
        "unresolved",
    ]

    def __post_init__(self) -> None:
        for name in ("evidence_id", "image_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

        if self.proposal_id is not None and not self.proposal_id.strip():
            raise ValueError("proposal_id must be nonempty when provided")

        metrics = (
            self.intersection_over_person_area,
            self.normalized_center_distance,
            self.person_vehicle_height_ratio,
            self.relative_vertical_position,
        )

        if self.state in ("candidate", "not_candidate", "ambiguous"):
            if (
                self.vehicle_annotation_id is None
                or self.person_annotation_id is None
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in metrics)
            ):
                raise ValueError("Pair evidence requires both annotations and finite metrics")

        if self.state in ("candidate", "ambiguous") and self.proposal_id is None:
            raise ValueError("Candidate evidence must link to a proposal")

        if self.state == "unchanged":
            if (self.vehicle_annotation_id is None) == (self.person_annotation_id is None):
                raise ValueError("Unchanged evidence must identify one unmatched annotation")
            if any(value is not None for value in metrics):
                raise ValueError("Unchanged evidence must not contain pair metrics")

        if self.state == "unresolved" and (
            self.vehicle_annotation_id is None and self.person_annotation_id is None
        ):
            raise ValueError("Unresolved evidence must identify at least one annotation")

@dataclass(frozen=True)
class ImageDecision:
    # Whether to keep an image, leave it out or put it on hold, and why.
    image_id: str
    action: Literal["retain", "exclude", "hold"]
    reason: str
    decision_ref: str


@dataclass(frozen=True)
class SplitAssignment:
    # A provisional partition, separate from the original source split.
    image_id: str
    split: Literal["train", "val", "test"]

    def __post_init__(self) -> None:
        if type(self.image_id) is not str or not self.image_id.strip():
            raise ValueError("Split assignments require a nonempty image ID")
        if type(self.split) is not str or self.split not in ("train", "val", "test"):
            raise ValueError("Split must be train, val or test")


@dataclass(frozen=True)
class DatasetPartitionAssignment:
    image_id: str
    dataset_id: str
    image_sha256: str
    partition: Literal["Development", "Test-LATAM", "Test-non-LATAM"]
    original_split: str | None

    def __post_init__(self) -> None:
        for name in ("image_id", "dataset_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

        if (
            type(self.image_sha256) is not str
            or len(self.image_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.image_sha256)
        ):
            raise ValueError("image_sha256 must be a lowercase SHA-256 digest")
        if self.partition not in ("Development", "Test-LATAM", "Test-non-LATAM"):
            raise ValueError("Unknown dataset-level partition")
        if self.original_split is not None and type(self.original_split) is not str:
            raise ValueError("original_split must be text or null")


@dataclass(frozen=True)
class ExperimentalPartitionAssignment:
    image_id: str
    image_sha256: str
    group_id: str
    partition: Literal["Development", "Test-LATAM", "Test-non-LATAM"]
    original_split: str | None
    validation_fold: int | None

    def __post_init__(self) -> None:
        if any(
            type(value) is not str or not value.strip() for value in (self.image_id, self.group_id)
        ):
            raise ValueError(
                "Experimental partition assignments require nonempty image and group IDs"
            )
        if self.partition not in ("Development", "Test-LATAM", "Test-non-LATAM"):
            raise ValueError("Unknown experimental partition")
        if self.original_split is not None and type(self.original_split) is not str:
            raise ValueError("original_split must be text or null")
        if self.validation_fold is not None and type(self.validation_fold) is not int:
            raise ValueError("validation_fold must be an integer or null")


@dataclass(frozen=True)
class RandomSplitConfig:
    # Requested proportions; the split producer determines rounding and assignments.
    seed: int
    train_fraction: float
    val_fraction: float
    test_fraction: float

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("Split seed must be an integer")

        fractions = (self.train_fraction, self.val_fraction, self.test_fraction)

        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in fractions):
            raise ValueError("Split fractions must be finite numbers between zero and one")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Split fractions must sum to one")


@dataclass(frozen=True)
class ImageAssessment:
    # Whether labels are complete or no target objects exist, with supporting evidence.
    image_id: str
    base_annotations_ref: str
    taxonomy_ref: str
    assessment: Literal["verified_negative", "missing_annotation", "unknown", "complete_positive"]
    evidence_ref: str
    decision_ref: str | None

    def __post_init__(self) -> None:
        for name in ("image_id", "base_annotations_ref", "taxonomy_ref", "evidence_ref"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.assessment not in (
            "verified_negative",
            "missing_annotation",
            "unknown",
            "complete_positive",
        ):
            raise ValueError("Unsupported image assessment")
        if self.decision_ref is not None and (
            type(self.decision_ref) is not str or not self.decision_ref.strip()
        ):
            raise ValueError("decision_ref must be a nonempty string or null")


@dataclass(frozen=True)
class ImageAssessmentDecision:
    # A reviewer decision tied to the exact annotation and taxonomy revisions.
    decision_id: str
    image_id: str
    assessment: Literal["verified_negative", "missing_annotation", "unknown", "complete_positive"]
    actor: str
    evidence_ref: str
    base_annotations_ref: str
    taxonomy_ref: str
    reason: str

    def __post_init__(self) -> None:
        for name in (
            "decision_id",
            "image_id",
            "actor",
            "evidence_ref",
            "base_annotations_ref",
            "taxonomy_ref",
            "reason",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

        if self.assessment not in (
            "verified_negative",
            "missing_annotation",
            "unknown",
            "complete_positive",
        ):
            raise ValueError("Unsupported image assessment")


@dataclass(frozen=True)
class SceneAssignment:
    # Which scene an image belongs to and whether that choice has been reviewed.
    image_id: str
    scene_id: str | None
    method: str
    evidence_ref: str
    review_state: Literal["proposed", "reviewed", "unresolved"]


@dataclass(frozen=True)
class SceneEmbeddingRow:
    image_id: str
    row_index: int
    image_sha256: str
