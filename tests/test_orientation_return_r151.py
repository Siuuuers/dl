"""Boundary and ownership cases for the saved-output R151 diagnostic."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_orientation_return_r151 import (
    extras_analysis, mapped_dense, maximum_matching, overlaps, support_analysis,
)
from census_detector_holdout_r144 import _snapshot


def gold(box, known=2):
    points = [[box[0], box[3] - 1, 2], [box[2] - 1, box[3] - 1, 2]]
    for index in range(known, 2):
        points[index] = [0, 0, 0]
    return {"class_id": 0, "bbox_xyxy": box, "keypoints": points}


def prediction(box, confidence):
    return {"class_id": 0, "bbox_xyxy": box, "confidence": confidence,
            "keypoints": [[0, 0, .9], [1, 0, .9]]}


class OrientationReturnTests(unittest.TestCase):
    def test_matching_reassigns_and_does_not_count_shared_anchor_twice(self):
        self.assertEqual(maximum_matching({0: [0, 1], 1: [0]}), [(0, 1), (1, 0)])
        self.assertEqual(len(maximum_matching({0: [0], 1: [0]})), 1)
        self.assertEqual(maximum_matching({0: [], 1: []}), [])

    def test_branch_formats_unpadding_clipping_and_endpoint_boundaries(self):
        primary = np.zeros((1, 11, 1), dtype=np.float32)
        primary[0, :5, 0] = [0, 8, 20, 28, .4]
        primary[0, 5:, 0] = [-2, 6, .5, 1285, 730, .5]
        alternate = primary.copy()
        alternate[0, :4, 0] = [10, 18, 20, 20]
        a = mapped_dense(primary, "one2one")
        b = mapped_dense(alternate, "one2many")
        for first, second in zip(a, b):
            np.testing.assert_array_equal(first, second)
        self.assertEqual(a[0][0].tolist(), [0, 0, 20, 20])
        self.assertEqual(a[2][0, :, :2].tolist(), [[0, 0], [1280, 720]])
        item = prediction(a[0][0].tolist(), float(a[1][0]))
        item["keypoints"] = a[2][0].tolist()
        snapshot = _snapshot("fixture", [gold([0, 0, 20, 20])], [item], ["A0"], 1280, 720)
        self.assertEqual(snapshot["score"]["returned_endpoints"], 1)
        self.assertFalse(next(iter(snapshot["pairs"].values()))["available"])

    def test_strict_score_inclusive_iou_and_postclip_miss_partition(self):
        references = [gold([0, 0, 10, 10], 0), gold([100, 0, 110, 10], 1)]
        boxes = np.zeros((19320, 4), dtype=np.float32)
        boxes[0] = [0, 0, 20, 10]  # IoU exactly .5 passes the overlap gate.
        boxes[1] = [100, 0, 110, 10]
        scores = np.zeros(19320, dtype=np.float32)
        scores[:2] = [.25, .3]  # Exact .25 does not pass the score gate.
        valid = np.zeros(19320, dtype=bool)
        valid[:2] = True
        frame = {"primary_pool_anchor_ids": [0, 1], "primary_pool_invalid_anchor_ids": list(range(2, 300)),
                 "one2one": {"native_anchor_ids": [1], "final_anchor_ids": []}}
        snapshot = _snapshot("fixture", references, [], [], 1280, 720)
        matrix = overlaps(references, boxes, valid)
        self.assertEqual(matrix[0, 0], .5)
        result = support_analysis(references, frame, "one2one", snapshot, boxes, scores, valid, matrix)
        self.assertEqual(result["miss_support_bottlenecks"]["confidence_gate"], 1)
        self.assertEqual(result["miss_support_bottlenecks"]["postclip_selection"], 1)
        self.assertEqual(result["stages"]["raw_valid"]["maximum_reference_anchor_matching"], 2)
        self.assertEqual(result["stages"]["object_score"]["maximum_reference_anchor_matching"], 1)

    def test_extras_keep_invalids_and_null_zero_overlap_owner(self):
        references = [gold([10, 10, 20, 20]), gold([30, 10, 40, 20])]
        outputs = [prediction([10, 10, 20, 20], .9), prediction([10, 10, 20, 20], .8),
                   prediction([0, 0, 0, 1], .7), prediction([18, 18, 25, 25], .6),
                   prediction([50, 50, 60, 60], .5)]
        snapshot = _snapshot("fixture", references, outputs, [str(i) for i in range(5)], 1280, 720)
        result = extras_analysis(references, {"predictions": outputs, "final_anchor_ids": list(range(5))}, snapshot)
        self.assertEqual(set(result["counts"].values()), {1})
        self.assertEqual(sum(result["counts"].values()), 4)
        empty = next(row for row in result["rows"] if row["category"] == "valid_other_zero_overlap")
        self.assertIsNone(empty["best_overlapping_gold_index"])
        self.assertIsNone(empty["box_area_ratio_to_best_overlapping_reference"])
        self.assertEqual(snapshot["score"]["fp"], 4)


if __name__ == "__main__":
    unittest.main()
