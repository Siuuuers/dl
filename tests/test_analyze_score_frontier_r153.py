"""Meaningful boundaries for the separately declared scalar-family diagnostic."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_score_frontier_r153 import (
    direct_at, direct_signature, frontier, prefix_labels, suppression_reference,
    validate_prefixes,
)
from pose_scoring import _box_iou


def target(box):
    return {"class_id": 0, "bbox_xyxy": box, "keypoints": [[0, 0, 0], [0, 0, 0]]}


def proposal(anchor, box, score):
    return {"anchor": anchor, "prediction": {**target(box), "confidence": float(np.float32(score))}}


class ScalarFrontierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suppress = staticmethod(suppression_reference())

    def test_ties_invalids_and_ambiguous_greedy_owners(self):
        gold = [target([0, 0, 20, 10]), target([0, 0, 20, 10])]
        pool = [proposal(101, [0, 0, 10, 10], .8), proposal(102, [10, 0, 20, 10], .8),
                proposal(100, [30, 0, 30, 10], .9), proposal(103, [0, 0, 10, 10], .4),
                proposal(104, [40, 0, 50, 10], .25), proposal(105, [60, 0, 70, 10], .1)]
        selected, score = direct_at(gold, pool, 0.0, self.suppress)
        labels = prefix_labels(gold, selected)
        self.assertEqual([r["anchor"] for r in selected], [100, 101, 102, 104, 105])
        self.assertEqual([(r["anchor"], r["reference_index"]) for r in labels[:3]],
                         [(100, None), (101, 0), (102, 1)])
        self.assertEqual((score["tp"], score["fp"], score["other_fp"]), (2, 3, 3))
        self.assertGreater(len(validate_prefixes(gold, pool, labels, self.suppress)), 6)
        tied = float(np.float32(.8))
        at_tie, _ = direct_at(gold, pool, tied, self.suppress)
        below_tie, _ = direct_at(gold, pool, float(np.nextafter(np.float32(.8), np.float32(-np.inf))), self.suppress)
        self.assertEqual([r["anchor"] for r in at_tie], [100])
        self.assertEqual([r["anchor"] for r in below_tie], [100, 101, 102])
        at025, _ = direct_at(gold, pool, .25, self.suppress)
        self.assertEqual([r["anchor"] for r in at025], [100, 101, 102])

    def test_exact_iou_boundary_and_invalid_tie_interleaving(self):
        broad, half = [0, 0, 20, 10], [0, 0, 10, 10]
        self.assertEqual(_box_iou(broad, half), .5)
        gold = [target(broad)]
        valid = [proposal(1, broad, .75), proposal(2, half, .75)]
        invalid = proposal(3, [30, 0, 30, 10], .75)
        signatures = []
        for pool in ([invalid, *valid], [valid[0], invalid, valid[1]], [*valid, invalid]):
            selected, score = direct_at(gold, pool, 0.0, self.suppress)
            labels = prefix_labels(gold, selected)
            validate_prefixes(gold, pool, labels, self.suppress)
            signature = direct_signature(selected, score)
            signatures.append({k: v for k, v in signature.items() if k != "anchors"})
            self.assertEqual((score["tp"], score["duplicate_fp"], score["other_fp"]), (1, 1, 1))
        self.assertTrue(all(x == signatures[0] for x in signatures))

    def test_one_global_tie_group_has_no_partial_operating_point(self):
        rows = []
        for group, anchor in (("dominant", 1), ("other29", 2)):
            label = {"anchor": anchor, "score": .5, "classification": "matched",
                     "reference_index": 0, "invalid_geometry": None}
            rows.append({"subgroup": group, "arms": {"candidate": {"positive_score_labels": [label]}}})
        states, ties = frontier(rows, "candidate")
        self.assertEqual(len(states), 2)
        self.assertEqual([s["counts"]["all30"]["matched"] for s in states], [0, 2])
        self.assertEqual(states[0]["cutoff"], {"lower": .5, "lower_closed": True, "upper": 1.0, "upper_closed": True})
        self.assertEqual(states[1]["cutoff"], {"lower": 0.0, "lower_closed": True, "upper": .5, "upper_closed": False})
        self.assertEqual(ties["largest_equal_score_group"], 2)


if __name__ == "__main__":
    unittest.main()
