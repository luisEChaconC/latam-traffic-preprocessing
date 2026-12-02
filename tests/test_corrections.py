import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from preprocessing.contracts import (
    Annotation,
    AnnotationChange,
    CorrectionEvidence,
    ImageRecord,
    MappingAction,
    ReviewDecision,
)
from preprocessing.corrections import (
    accepted_change_from_proposal,
    apply_changes,
    apply_review_decisions,
    load_correction_policy,
    propose_changes,
)
from preprocessing.storage import read_records, write_records
from preprocessing.utils import stable_id
from preprocessing.correction_review_application import apply_correction_review
from preprocessing.viewers.correction_review_viewer import export_correction_review

class ProposeChangesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

        image_path = self.root / "scene.png"
        Image.new("RGB", (100, 100)).save(image_path)
        self.image = ImageRecord(
            "image-1",
            "dataset",
            "scene.png",
            None,
            ("labels/scene.txt",),
            "associated",
            100,
            100,
            "readable",
            hashlib.sha256(image_path.read_bytes()).hexdigest(),
        )

        policy_path = self.root / "policy.yaml"
        policy_path.write_text("test policy", encoding="utf-8")
        self.policy = {
            "classes": {
                "person": "pedestrian",
                "motorcycle": "motorcycle",
                "bicycle": "bicycle",
            },
            "candidate_rules": {
                kind: {
                    "min_intersection_over_person_area": 0.1,
                    "max_normalized_center_distance": 1.0,
                    "min_person_vehicle_height_ratio": 0.1,
                    "max_person_vehicle_height_ratio": 2.0,
                    "min_relative_vertical_position": -2.0,
                    "max_relative_vertical_position": 2.0,
                }
                for kind in ("motorcycle", "bicycle")
            },
            "_source_ref": {
                "path": str(policy_path),
                "sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            },
        }
        self.vehicle = Annotation(
            "motorcycle-1",
            "image-1",
            "labels/scene.txt#line=1",
            "1",
            "motorcycle",
            (20.0, 30.0, 80.0, 90.0),
            "motorcycle",
            MappingAction.MAP,
        )
        self.person = Annotation(
            "person-1",
            "image-1",
            "labels/scene.txt#line=2",
            "2",
            "person",
            (35.0, 10.0, 55.0, 50.0),
            "pedestrian",
            MappingAction.MAP,
        )

    def propose(self, annotations):
        return propose_changes(
            self.root,
            [self.image],
            annotations,
            self.policy,
            base_annotations_ref="annotations-v1",
        )

    def test_single_candidate_produces_reviewable_proposal(self):
        proposals, reviews, evidence = self.propose([self.vehicle, self.person])

        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].state, "proposed")
        self.assertEqual(
            proposals[0].bbox_xyxy,
            (20.0, 10.0, 80.0, 90.0),
        )
        self.assertEqual(reviews[0].subject_ref, proposals[0].proposal_id)
        self.assertEqual(evidence[0].state, "candidate")
        self.assertEqual(evidence[0].proposal_id, proposals[0].proposal_id)

    def test_disabled_bicycle_rule_keeps_pair_as_non_candidate(self):
        self.policy["candidate_rules"]["bicycle"] = {
            name: None for name in self.policy["candidate_rules"]["bicycle"]
        }
        bicycle = Annotation(
            "bicycle-1",
            "image-1",
            "labels/scene.txt#line=1",
            "3",
            "bicycle",
            self.vehicle.bbox_xyxy,
            "bicycle",
            MappingAction.MAP,
        )

        proposals, reviews, evidence = self.propose([bicycle, self.person])

        self.assertEqual(proposals, [])
        self.assertEqual(reviews, [])
        pair_evidence = [
            row
            for row in evidence
            if row.vehicle_annotation_id == bicycle.annotation_id
            and row.person_annotation_id == self.person.annotation_id
        ]
        self.assertEqual(len(pair_evidence), 1)
        self.assertEqual(pair_evidence[0].state, "not_candidate")

    def test_many_to_one_candidate_is_unresolved(self):
        second_vehicle = Annotation(
            "motorcycle-2",
            "image-1",
            "labels/scene.txt#line=3",
            "1",
            "motorcycle",
            (15.0, 30.0, 75.0, 90.0),
            "motorcycle",
            MappingAction.MAP,
        )

        proposals, reviews, evidence = self.propose(
            [self.vehicle, second_vehicle, self.person]
        )

        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].state, "unresolved")
        self.assertEqual(len(reviews), 1)
        self.assertEqual(
            sum(row.state == "ambiguous" for row in evidence),
            2,
        )

    def test_evidence_records_round_trip_through_parquet(self):
        _, _, evidence = self.propose([self.vehicle, self.person])
        path = self.root / "evidence.parquet"

        write_records(path, evidence, CorrectionEvidence)

        self.assertEqual(list(read_records(path, CorrectionEvidence)), evidence)

    def make_change(self, change_id, parent_ids, *, base_ref="annotations-v1"):
        decision_id = f"{change_id}-decision"
        review_id = stable_id(
            "motorcycle-bicycle-review-v1",
            base_ref,
            "image-1",
            *sorted(parent_ids),
        )
        decision = ReviewDecision(
            decision_id,
            review_id,
            base_ref,
            "accept",
            "reviewer",
            None,
            "Confirmed the joint box.",
        )
        replacement = Annotation(
            f"{change_id}-replacement",
            "image-1",
            "manual-edit",
            "1",
            "motorcycle",
            (20.0, 10.0, 80.0, 90.0),
            "motorcycle",
            MappingAction.MAP,
        )
        change = AnnotationChange(
            change_id,
            "image-1",
            base_ref,
            tuple(parent_ids),
            (replacement,),
            "motorcycle_joint_box_v1",
            decision_id,
        )
        return change, decision

    def test_accept_applies_joint_box_with_derived_provenance(self):
        change, decision = self.make_change(
            "change-1",
            (self.vehicle.annotation_id, self.person.annotation_id),
        )

        effective = apply_changes(
            [self.vehicle, self.person],
            [change],
            [decision],
            base_annotations_ref="annotations-v1",
            images=[self.image],
        )

        self.assertEqual(len(effective), 1)
        replacement = effective[0]
        self.assertEqual(
            replacement.annotation_id,
            stable_id("motorcycle-bicycle-replacement-v1", "change-1", 0),
        )
        self.assertEqual(replacement.source_ref, "derived:correction:change-1:0")
        self.assertIsNone(replacement.raw_class_id)
        self.assertIsNone(replacement.raw_class_name)
        self.assertEqual(replacement.target_class, "motorcycle")

    def test_reject_or_missing_decision_keeps_original_annotations(self):
        change, decision = self.make_change(
            "change-1",
            (self.vehicle.annotation_id, self.person.annotation_id),
        )
        rejected = ReviewDecision(
            decision.decision_id,
            decision.review_id,
            decision.base_artifact_ref,
            "reject",
            decision.actor,
            None,
            "Not the same rider.",
        )
        edit = ReviewDecision(
            decision.decision_id,
            decision.review_id,
            decision.base_artifact_ref,
            "edit",
            decision.actor,
            None,
            "Needs CVAT editing.",
        )
        original = [self.vehicle, self.person]

        self.assertEqual(
            apply_changes(
                original,
                [change],
                [rejected],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            ),
            original,
        )
        self.assertEqual(
            apply_changes(
                original,
                [change],
                [edit],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            ),
            original,
        )
        self.assertEqual(
            apply_changes(
                original,
                [change],
                [],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            ),
            original,
        )

    def test_accepted_already_compliant_change_removes_only_person(self):
        decision_id = "remove-person-decision"
        review_id = stable_id(
            "motorcycle-bicycle-review-v1",
            "annotations-v1",
            "image-1",
            self.person.annotation_id,
        )
        decision = ReviewDecision(
            decision_id,
            review_id,
            "annotations-v1",
            "accept",
            "reviewer",
            None,
            "Person is already included in the vehicle box.",
        )
        change = AnnotationChange(
            "remove-person-change",
            "image-1",
            "annotations-v1",
            (self.person.annotation_id,),
            (),
            "already_compliant_remove_person_v1",
            decision_id,
        )

        effective = apply_changes(
            [self.vehicle, self.person],
            [change],
            [decision],
            base_annotations_ref="annotations-v1",
            images=[self.image],
        )

        self.assertEqual(effective, [self.vehicle])

    def test_unaccepted_removal_keeps_original_annotations(self):
        decision_id = "remove-person-decision"
        review_id = stable_id(
            "motorcycle-bicycle-review-v1",
            "annotations-v1",
            "image-1",
            self.person.annotation_id,
        )
        rejected = ReviewDecision(
            decision_id,
            review_id,
            "annotations-v1",
            "reject",
            "reviewer",
            None,
            "Keep both annotations.",
        )
        change = AnnotationChange(
            "remove-person-change",
            "image-1",
            "annotations-v1",
            (self.person.annotation_id,),
            (),
            "already_compliant_remove_person_v1",
            decision_id,
        )
        original = [self.vehicle, self.person]

        self.assertEqual(
            apply_changes(
                original,
                [change],
                [rejected],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            ),
            original,
        )
        self.assertEqual(
            apply_changes(
                original,
                [change],
                [],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            ),
            original,
        )

    def test_stale_base_and_missing_parent_are_rejected(self):
        stale_change, stale_decision = self.make_change(
            "stale-change",
            (self.vehicle.annotation_id, self.person.annotation_id),
            base_ref="annotations-v0",
        )
        with self.assertRaisesRegex(ValueError, "stale base"):
            apply_changes(
                [self.vehicle, self.person],
                [stale_change],
                [stale_decision],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            )

        missing_parent_change, missing_parent_decision = self.make_change(
            "missing-parent-change",
            ("missing-vehicle", self.person.annotation_id),
        )
        with self.assertRaisesRegex(ValueError, "missing parent"):
            apply_changes(
                [self.vehicle, self.person],
                [missing_parent_change],
                [missing_parent_decision],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            )

    def test_two_accepted_changes_cannot_consume_the_same_parent(self):
        second_person = Annotation(
            "person-2",
            "image-1",
            "labels/scene.txt#line=3",
            "2",
            "person",
            (40.0, 12.0, 60.0, 52.0),
            "pedestrian",
            MappingAction.MAP,
        )
        first_change, first_decision = self.make_change(
            "change-1",
            (self.vehicle.annotation_id, self.person.annotation_id),
        )
        second_change, second_decision = self.make_change(
            "change-2",
            (self.vehicle.annotation_id, second_person.annotation_id),
        )

        with self.assertRaisesRegex(ValueError, "consumed by multiple"):
            apply_changes(
                [self.vehicle, self.person, second_person],
                [first_change, second_change],
                [first_decision, second_decision],
                base_annotations_ref="annotations-v1",
                images=[self.image],
            )
    def test_accepted_proposal_builds_change_linked_to_decision(self):
        proposals, reviews, _ = self.propose([self.vehicle, self.person])
        proposal = proposals[0]
        review = reviews[0]
        decision = ReviewDecision(
            "decision-1",
            review.review_id,
            review.base_artifact_ref,
            "accept",
            "reviewer",
            None,
            "Confirmed the joint box.",
        )

        change = accepted_change_from_proposal(
            proposal, review, decision, [self.vehicle, self.person]
        )

        self.assertIsNotNone(change)
        self.assertEqual(change.decision_ref, decision.decision_id)
        self.assertEqual(
            change.parent_annotation_ids,
            proposal.parent_annotation_ids,
        )

        effective = apply_changes(
            [self.vehicle, self.person],
            [change],
            [decision],
            base_annotations_ref="annotations-v1",
            images=[self.image],
        )
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].bbox_xyxy, proposal.bbox_xyxy)

    def test_rejected_proposal_does_not_create_change(self):
        proposals, reviews, _ = self.propose([self.vehicle, self.person])
        review = reviews[0]
        decision = ReviewDecision(
            "decision-1",
            review.review_id,
            review.base_artifact_ref,
            "reject",
            "reviewer",
            None,
            "The person is a pedestrian.",
        )

        change = accepted_change_from_proposal(
            proposals[0], review, decision, [self.vehicle, self.person]
        )

        self.assertIsNone(change)

    def test_apply_review_decisions_applies_only_accepted_proposals(self):
        proposals, reviews, _ = self.propose([self.vehicle, self.person])
        review = reviews[0]
        decision = ReviewDecision(
            "decision-1",
            review.review_id,
            "annotations-v1",
            "accept",
            "reviewer",
            None,
            "Confirmed the joint box.",
        )

        effective, changes = apply_review_decisions(
            [self.vehicle, self.person],
            [self.image],
            proposals,
            reviews,
            [decision],
            base_annotations_ref="annotations-v1",
        )

        self.assertEqual(len(changes), 1)
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].bbox_xyxy, proposals[0].bbox_xyxy)

    def test_rejected_proposal_keeps_original_annotations(self):
        proposals, reviews, _ = self.propose([self.vehicle, self.person])
        review = reviews[0]
        decision = ReviewDecision(
            "decision-1",
            review.review_id,
            "annotations-v1",
            "reject",
            "reviewer",
            None,
            "The person is a pedestrian.",
        )

        effective, changes = apply_review_decisions(
            [self.vehicle, self.person],
            [self.image],
            proposals,
            reviews,
            [decision],
            base_annotations_ref="annotations-v1",
        )

        self.assertEqual(changes, [])
        self.assertEqual(effective, [self.vehicle, self.person])
        
    def test_viewer_decision_is_applied_to_the_matching_base(self):
        proposals, reviews, evidence = self.propose([self.vehicle, self.person])
        bundle_temp = tempfile.TemporaryDirectory()
        self.addCleanup(bundle_temp.cleanup)
        bundle_dir = Path(bundle_temp.name) / "review"
        export_correction_review(
            self.root,
            [self.image],
            [self.vehicle, self.person],
            proposals,
            reviews,
            evidence,
            bundle_dir,
            base_annotations_ref="annotations-v1",
            pilot_controls=[{
                "image_id": self.image.image_id,
                "dataset": "Pilot",
                "outcome": "visible_rider",
                "note": "",
            }],
        )
        bundle = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
        self.assertEqual(len(bundle["pilot_controls"]), 1)
        self.assertIsNotNone(bundle["images"][self.image.image_id]["preview"])
        viewer_html = (bundle_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("Controles informativos del piloto", viewer_html)
        decisions_path = self.root / "decisions.json"
        decisions_path.write_text(
            json.dumps({
                "schema": "correction-review-decisions",
                "schema_version": 1,
                "base_revision": bundle["base_revision"],
                "viewer_snapshot_id": bundle["snapshot_id"],
                "session_id": bundle["session_id"],
                "decisions": [{
                    "decision_id": "decision-1",
                    "review_id": reviews[0].review_id,
                    "base_artifact_ref": "annotations-v1",
                    "outcome": "accept",
                    "actor": "reviewer",
                    "payload_ref": None,
                    "reason": "Confirmed.",
                }],
            }),
            encoding="utf-8",
        )

        effective, changes, decisions = apply_correction_review(
            bundle_dir / "bundle.json",
            decisions_path,
            [self.vehicle, self.person],
            [self.image],
            proposals,
            reviews,
            expected_base_annotations_ref="annotations-v1",
        )

        self.assertEqual(len(changes), 1)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].bbox_xyxy, proposals[0].bbox_xyxy)


class CorrectionPolicyLoadTests(unittest.TestCase):
    def setUp(self):
        self.policy_path = (
            Path(__file__).resolve().parents[1]
            / "config"
            / "correction_policy.yaml"
        )

    def test_all_null_bicycle_rule_loads_as_disabled(self):
        policy = load_correction_policy(self.policy_path)

        self.assertTrue(
            all(
                value is None
                for value in policy["candidate_rules"]["bicycle"].values()
            )
        )
        self.assertTrue(
            all(
                isinstance(value, (int, float))
                for value in policy["candidate_rules"]["motorcycle"].values()
            )
        )

    def test_partially_null_rule_is_rejected(self):
        policy = yaml.safe_load(self.policy_path.read_text(encoding="utf-8"))
        policy["candidate_rules"]["bicycle"][
            "max_normalized_center_distance"
        ] = 1.0
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "policy.yaml"
            path.write_text(yaml.safe_dump(policy), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "all null to disable"):
                load_correction_policy(path)

if __name__ == "__main__":
    unittest.main()
