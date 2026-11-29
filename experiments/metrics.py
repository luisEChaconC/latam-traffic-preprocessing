from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby

from .contracts import BaselineConfig, Prediction, require_integer, require_probability
from .inputs import CompletedExport, validate_predictions
from .matching import Match, _match_group

OPERATING_IOU = 0.50
AP_IOUS = tuple(percent / 100 for percent in range(50, 96, 5))
METRICS_PROTOCOL = {
    "operating_iou": OPERATING_IOU,
    "prediction_order": "descending confidence, ascending prediction ID within image and class",
    "ground_truth_order": "greatest unmatched IoU, lowest box index on ties",
    "threshold_rule": "maximum validation F1; highest threshold on ties",
    "threshold_comparison": "inclusive; null selects no predictions; missing class is unavailable",
    "unsupported_predictions": "audit by ID outside target-class metrics",
    "ap_ious": AP_IOUS,
    "ap_interpolation": "101 recall levels, maximizing precision at recall >= level; "
    "unreached levels contribute zero; tied confidence enters atomically",
    "ap_averaging": "unweighted mean over IoUs and classes with partition ground-truth support",
    "ap_prediction_range": "retained mapped predictions from inclusive confidence floor to 1; "
    "subject to recorded NMS and detection cap; no extrapolation",
    "micro_averaging": "pool counts from classes with an available operating threshold",
    "macro_averaging": "mean over defined class metrics with an available operating threshold",
}


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int

    def __add__(self, other):
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)


@dataclass(frozen=True)
class Scores:
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class CurvePoint:
    threshold: float | None
    counts: Counts
    scores: Scores


@dataclass(frozen=True)
class OperatingPoint:
    support: dict[int, int]
    thresholds: dict[int, float | None]
    counts_by_class: dict[int, Counts]
    scores_by_class: dict[int, Scores]
    counts_by_image: dict[str, Counts]
    matches: tuple[Match, ...]
    micro_counts: Counts | None
    micro: Scores
    macro: Scores


@dataclass(frozen=True)
class AveragePrecision:
    confidence_floor: float
    max_detections: int
    ap50_by_class: dict[int, float | None]
    ap50_95_by_class: dict[int, float | None]
    map50: float | None
    map50_95: float | None


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _scores(counts):
    tp, fp, fn = counts.tp, counts.fp, counts.fn

    return Scores(_ratio(tp, tp + fp), _ratio(tp, tp + fn), _ratio(2 * tp, 2 * tp + fp + fn))


def _mean(values):
    defined = [value for value in values if value is not None]

    return _ratio(sum(defined), len(defined))


def _ap(support, points):
    if support == 0:
        return None

    # Compare recall levels by integer products to avoid rounding at grid boundaries.
    precision_by_recall = [0.0] * 101

    for point in points:
        precision = point.scores.precision
        if precision is not None:
            level = 100 * point.counts.tp // support
            precision_by_recall[level] = max(precision_by_recall[level], precision)

    for level in range(99, -1, -1):
        precision_by_recall[level] = max(precision_by_recall[level], precision_by_recall[level + 1])

    return sum(precision_by_recall) / 101


class DetectionMetrics:
    def __init__(
        self,
        export: CompletedExport,
        config: BaselineConfig,
        predictions: Iterable[Prediction],
        split: str,
    ):
        predictions = tuple(predictions)
        validate_predictions(predictions, export, config, split)
        self.split = split
        self.confidence_floor = config.confidence_floor
        self.max_detections = config.max_detections
        self._support = dict.fromkeys(sorted(export.classes), 0)
        self._image_ids = []
        self._truths = defaultdict(list)
        self._predictions = defaultdict(list)

        for image in sorted(export.images, key=lambda image: image.image_id):
            if image.split != split:
                continue
            if not image.ground_truth:
                raise ValueError("Unexpected empty annotation in positive-only export")
            self._image_ids.append(image.image_id)

            for truth in sorted(image.ground_truth, key=lambda truth: truth.box_index):
                self._support[truth.class_id] += 1
                self._truths[image.image_id, truth.class_id].append(truth)

        unsupported = []

        for prediction in sorted(predictions, key=lambda row: (-row.confidence, row.prediction_id)):
            if prediction.target_class_id is None:
                unsupported.append(prediction.prediction_id)
            else:
                self._predictions[prediction.image_id, prediction.target_class_id].append(
                    prediction
                )

        self.unsupported_prediction_ids = tuple(unsupported)
        self._groups = sorted(self._truths.keys() | self._predictions.keys())

    def _matches(self, minimum_iou, thresholds):
        for image_id, class_id in self._groups:
            if class_id not in thresholds:
                continue

            threshold = thresholds[class_id]
            key = (image_id, class_id)
            predictions = (
                row
                for row in self._predictions.get(key, ())
                if threshold is not None and row.confidence >= threshold
            )

            yield from _match_group(
                image_id, class_id, self._truths.get(key, ()), predictions, minimum_iou
            )

    def _curves(self, minimum_iou):
        by_class = {class_id: [] for class_id in self._support}
        floors = dict.fromkeys(self._support, self.confidence_floor)

        for match in self._matches(minimum_iou, floors):
            if match.confidence is not None:
                by_class[match.class_id].append((match.confidence, match.box_index is not None))

        result = {}

        for class_id, observations in by_class.items():
            support = self._support[class_id]
            counts = Counts(0, 0, support)
            points = [CurvePoint(None, counts, _scores(counts))]
            tp = fp = 0

            for confidence, group in groupby(
                sorted(observations, reverse=True), key=lambda row: row[0]
            ):
                for _, matched in group:
                    tp += matched
                    fp += not matched

                counts = Counts(tp, fp, support - tp)
                points.append(CurvePoint(confidence, counts, _scores(counts)))

            result[class_id] = tuple(points)

        return result

    def curves(self) -> dict[int, tuple[CurvePoint, ...]]:
        return self._curves(OPERATING_IOU)

    def select_thresholds(self) -> dict[int, float | None]:
        if self.split != "val":
            raise ValueError("Class thresholds can only be selected on validation")

        thresholds = {}

        for class_id, points in self.curves().items():
            if self._support[class_id]:
                # Descending thresholds put the no-prediction endpoint first.
                # Compare exact F1 ratios so mathematically equal scores remain tied.
                best = max(
                    points,
                    key=lambda point: Fraction(
                        2 * point.counts.tp,
                        2 * point.counts.tp + point.counts.fp + point.counts.fn,
                    ),
                )
                thresholds[class_id] = best.threshold

        return thresholds

    def operating_point(self, thresholds: Mapping[int, float | None]) -> OperatingPoint:
        for class_id, threshold in thresholds.items():
            require_integer(class_id, "class ID")
            if class_id not in self._support:
                raise ValueError(f"Unknown threshold class ID: {class_id}")
            if threshold is not None:
                require_probability(threshold, "confidence threshold")
                if threshold < self.confidence_floor:
                    raise ValueError("Threshold falls below recorded confidence floor")

        thresholds = dict(sorted(thresholds.items()))
        matches = tuple(self._matches(OPERATING_IOU, thresholds))
        by_class = dict.fromkeys(thresholds, Counts(0, 0, 0))
        by_image = dict.fromkeys(self._image_ids, Counts(0, 0, 0))

        for match in matches:
            has_prediction = match.prediction_id is not None
            has_truth = match.box_index is not None
            counts = Counts(
                int(has_prediction and has_truth), int(not has_truth), int(not has_prediction)
            )
            by_class[match.class_id] += counts
            by_image[match.image_id] += counts

        micro_counts = sum(by_class.values(), Counts(0, 0, 0)) if by_class else None
        scores = {class_id: _scores(counts) for class_id, counts in by_class.items()}

        return OperatingPoint(
            support=dict(self._support),
            thresholds=thresholds,
            counts_by_class=by_class,
            scores_by_class=scores,
            counts_by_image=by_image,
            matches=matches,
            micro_counts=micro_counts,
            micro=_scores(micro_counts) if micro_counts is not None else Scores(None, None, None),
            macro=Scores(
                _mean(score.precision for score in scores.values()),
                _mean(score.recall for score in scores.values()),
                _mean(score.f1 for score in scores.values()),
            ),
        )

    def average_precision(self) -> AveragePrecision:
        by_iou = []

        for minimum_iou in AP_IOUS:
            curves = self._curves(minimum_iou)
            by_iou.append(
                {
                    class_id: _ap(self._support[class_id], points)
                    for class_id, points in curves.items()
                }
            )

        ap50 = by_iou[0]
        ap50_95 = {
            class_id: _mean(scores[class_id] for scores in by_iou) for class_id in self._support
        }

        return AveragePrecision(
            self.confidence_floor,
            self.max_detections,
            ap50,
            ap50_95,
            _mean(ap50.values()),
            _mean(ap50_95.values()),
        )
