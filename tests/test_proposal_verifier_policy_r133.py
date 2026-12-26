"""Synthetic detection policies, not cassette accuracy measurements."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_proposal_verifier_r133 as runner


def gold(box):
    return {"class_id": 0, "bbox_xyxy": box, "keypoints": [[0, 0, 0], [0, 0, 0]]}


def prediction(box, confidence):
    return {**gold(box), "confidence": confidence}


def stage(pairs):
    return {"final_anchor_ids": [anchor for anchor, _ in pairs],
            "predictions": [value for _, value in pairs]}


class FrozenPolicies(unittest.TestCase):
    def test_admission_recovers_only_when_the_complete_pipeline_adds_no_extra(self):
        targets = {"image": [gold([0, 0, 10, 10]), gold([30, 0, 40, 10])]}
        first = prediction([0, 0, 10, 10], .9)
        recovery = prediction([30, 0, 40, 10], .2)
        extra = prediction([80, 0, 90, 10], .15)
        baseline = {"image": stage([(1, first)])}
        lower = {"image": stage([(1, first), (2, recovery), (3, extra)])}
        before = copy.deepcopy((baseline, lower))
        chosen = runner.select_threshold(targets, baseline, lower,
                                         {"image": {1: 0.0, 2: 3.0, 3: -1.0}}, "admission")
        self.assertEqual(chosen["threshold_logit"], 3.0)
        self.assertEqual(chosen["selection_utility"], 1)
        self.assertEqual(chosen["changes"]["gained"], ["image/R002"])
        self.assertEqual(chosen["changes"]["lost"], [])
        self.assertEqual(chosen["selected_measurement"]["detection"]["fp"], 0)
        self.assertEqual((baseline, lower), before)
        blocked = runner.select_threshold(targets, baseline, lower,
                                          {"image": {1: 0.0, 2: 1.0, 3: 3.0}}, "admission")
        self.assertIsNone(blocked["threshold_logit"])
        self.assertEqual(blocked["status"], "abstain_keep_baseline")

    def test_weak_duplicate_of_detected_front_is_not_a_recovery_positive(self):
        targets = {"image": [gold([0, 0, 10, 10])]}
        first = prediction([0, 0, 10, 10], .9)
        # Exact IoU 0.50 survives the existing strict-greater-than NMS rule.
        duplicate = prediction([0, 0, 20, 10], .2)
        baseline = {"image": stage([(1, first)])}
        lower = {"image": stage([(1, first), (2, duplicate)])}
        chosen = runner.select_threshold(targets, baseline, lower,
                                         {"image": {1: 0.0, 2: 10.0}}, "admission")
        self.assertIsNone(chosen["threshold_logit"])
        self.assertEqual(chosen["selection_utility"], 0)
        self.assertEqual(chosen["trials"][0]["new_extra_anchor_ids"], [["image", 2]])
        self.assertEqual(chosen["trials"][0]["detection"]["duplicate_fp"], 1)

    def test_rejection_uses_strict_cut_and_keeps_invalid_roi_outputs(self):
        targets = {"image": [gold([0, 0, 10, 10])]}
        first = prediction([0, 0, 10, 10], .9)
        extra = prediction([30, 0, 40, 10], .7)
        invalid = prediction([80, 0, 80, 10], .6)
        baseline = {"image": stage([(1, first), (2, extra), (3, invalid)])}
        chosen = runner.select_threshold(targets, baseline, baseline,
                                         {"image": {1: 2.0, 2: -1.0}}, "rejection")
        self.assertEqual(chosen["threshold_logit"], float(np.nextafter(-1.0, np.inf)))
        self.assertEqual(chosen["selection_utility"], 1)
        output = runner.policy_outputs(baseline, baseline, {"image": {1: 2.0, 2: -1.0}},
                                       chosen["threshold_logit"], "rejection")
        self.assertEqual(output["image"]["final_anchor_ids"], [1, 3])
        self.assertEqual(output["image"]["predictions"], [first, invalid])
        self.assertEqual(chosen["selected_measurement"]["detection"]["fp"], 1)
        self.assertEqual(chosen["changes"]["lost"], [])

    def test_extra_identity_includes_the_image_and_baseline_is_immutable(self):
        old_extra = prediction([0, 0, 10, 10], .9)
        recovery = prediction([30, 0, 40, 10], .2)
        new_extra = prediction([80, 0, 90, 10], .15)
        targets = {"a": [], "b": [gold([30, 0, 40, 10])]}
        baseline = {"a": stage([(1, old_extra)]), "b": stage([])}
        lower = {"a": stage([(1, old_extra)]), "b": stage([(2, recovery), (1, new_extra)])}
        chosen = runner.select_threshold(targets, baseline, lower,
                                         {"a": {1: 4.0}, "b": {1: 2.0, 2: 2.0}}, "admission")
        self.assertIsNone(chosen["threshold_logit"])
        self.assertEqual(chosen["trials"][0]["new_extra_anchor_ids"], [["b", 1]])
        changed = copy.deepcopy(lower)
        changed["a"]["predictions"][0]["bbox_xyxy"][0] = 0.1
        with self.assertRaisesRegex(AssertionError, "unchanged subset"):
            runner.policy_outputs(baseline, changed, {"a": {}, "b": {}}, None, "admission")


if __name__ == "__main__":
    unittest.main()
