"""Scientific failure controls for cached dense orientation decomposition."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_orientation_failure_r147 import analyze_array, maximum_matching, source_points


def front(x=100, y=100, visibility=(2, 2)):
    return {"class_id": 0, "keypoints": [[x, y, visibility[0]], [x + 20, y, visibility[1]]]}


def array(rows):
    """Rows are (score, left x/y/conf, right x/y/conf) in original coordinates."""
    result = np.zeros((1, 11, len(rows)), dtype=np.float32)
    for i, (score, left, right) in enumerate(rows):
        result[0, 4, i] = score
        result[0, 5:, i] = (*left, *right)
        result[0, [6, 9], i] += np.float32(8)
    return result


class DenseDecompositionTests(unittest.TestCase):
    def test_different_anchors_cannot_supply_left_and_right_halves(self):
        dense = array([(.9, (100, 100, .9), (800, 100, .9)),
                       (.9, (800, 100, .9), (120, 100, .9))])
        public, _ = analyze_array([front()], dense, "original", [0, 1], [0, 1])
        self.assertEqual(public["5"]["masks"]["geometry"]["matched_complete_pairs"], 0)
        self.assertEqual(public["5"]["reference_support_categories"]["geometry_absent"], 1)

    def test_strict_object_inclusive_point_gate_and_disjoint_candidates(self):
        dense = array([(.25, (100, 100, .5), (120, 100, .5)),
                       (.9, (100, 100, .49), (120, 100, .49))])
        public, _ = analyze_array([front()], dense, "original", [1], [1])
        masks = public["5"]["masks"]
        self.assertEqual([masks[m]["matched_complete_pairs"] for m in ("geometry", "object", "points", "joint")], [1, 1, 1, 0])
        self.assertEqual(public["5"]["reference_support_categories"]["gates_on_different_anchors"], 1)
        dense[0, 4, 0] = np.nextafter(np.float32(.25), np.float32(1))
        changed, _ = analyze_array([front()], dense, "original", [0, 1], [0])
        self.assertEqual(changed["5"]["masks"]["joint"]["matched_complete_pairs"], 1)

    def test_augmenting_path_and_shared_anchor_capacity(self):
        self.assertEqual(len(maximum_matching({0: [10, 11], 1: [10]})), 2)
        dense = array([(.9, (102, 100, .9), (122, 100, .9))])
        public, _ = analyze_array([front(100), front(104)], dense, "original", [0], [0])
        result = public["5"]["masks"]["joint"]
        self.assertEqual((result["references_with_any_candidate"], result["matched_complete_pairs"], result["availability_minus_matching"]), (2, 1, 1))

    def test_unknown_and_original_support_remain_excluded(self):
        dense = array([(.9, (-1, 100, .9), (19, 100, .9)),
                       (.9, (100, 100, .9), (120, 100, .9))])
        gold = [front(0), front(100, visibility=(2, 0))]
        public, _ = analyze_array(gold, dense, "original", [0, 1], [0, 1])
        self.assertEqual(public["5"]["masks"]["geometry"]["complete_reference_pairs"], 1)
        self.assertEqual(public["5"]["masks"]["geometry"]["matched_complete_pairs"], 0)
        self.assertEqual(source_points(dense, "original")[0, 0, 0], -1)
        empty, _ = analyze_array([], dense, "original", [0, 1], [0, 1])
        self.assertIsNone(empty["5"]["masks"]["joint"]["coverage"])


if __name__ == "__main__":
    unittest.main()
