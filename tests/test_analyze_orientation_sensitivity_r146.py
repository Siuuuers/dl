"""Original-support and invalid-box controls for cached R146 analysis."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_orientation_sensitivity_r146 import score_snapshot
from orientation_sensitivity_r146 import affine_for, canonical, transform_gold


def front(x):
    return {"class_id": 0, "bbox_xyxy": [x, 90, x + 10, 100],
            "keypoints": [[x, 100, 2], [x + 10, 100, 2]]}


def prediction(gold):
    row = deepcopy(gold)
    row["confidence"] = .9
    for point in row["keypoints"]:
        point[2] = 1
    return row


class CachedAnalysisTests(unittest.TestCase):
    def test_canvas_padding_point_is_not_original_support(self):
        gold = [front(0)]
        matrix = affine_for(0)
        row = prediction(transform_gold(gold, matrix)[0])
        row["keypoints"][0][0] -= 1
        public, private = score_snapshot(gold, [row], [12], matrix, "canvas_0", "one2one")
        self.assertEqual(public["proxy_boxes"]["matched_reference_proxies"], 1)
        self.assertEqual(private["proxy_box_score_canvas_coordinate_diagnostics"]["returned_endpoints"], 2)
        support = public["proxy_boxes"]["original_support_corners_under_proxy_owners"]
        self.assertEqual(support["returned_endpoints"], 1)
        self.assertEqual(support["missing_endpoints"], 1)
        self.assertEqual(support["complete_pairs"]["available"], 0)
        self.assertEqual(private["inverse_raw_point_records"][0]["keypoints"][0][0], -1)
        self.assertEqual(public["pairs"]["5"]["eligible_output_pairs"], 0)
        self.assertEqual(public["pairs"]["5"]["matched_complete_pairs"], 0)

    def test_invalid_boxes_remain_in_box_independent_pair_metric(self):
        gold = [front(100), front(200)]
        rows = [prediction(row) for row in gold]
        rows[0]["bbox_xyxy"][2] = rows[0]["bbox_xyxy"][0]
        rows[1]["bbox_xyxy"][0] = float("nan")
        public, private = score_snapshot(gold, rows, [14, 15],
            [[1., 0., 0.], [0., 1., 0.]], "original", "one2one")
        for radius in ("5", "10"):
            self.assertEqual(public["pairs"][radius]["matched_complete_pairs"], 2)
            self.assertEqual(public["pairs"][radius]["matched_pairs_on_invalid_box_outputs"], 2)
        proxy = public["proxy_boxes"]
        self.assertEqual(proxy["total_outputs"], 2)
        self.assertEqual(proxy["valid_box_outputs"], 0)
        self.assertEqual(proxy["invalid_box_outputs"], 2)
        self.assertEqual(proxy["missed_reference_proxies"], 2)
        self.assertEqual(proxy["unmatched_or_invalid_outputs"], 2)
        self.assertEqual({r["reason"] for r in private["invalid_boxes"]},
                         {"nonpositive_box_extent", "nonfinite_box"})
        self.assertEqual([r["prediction_id"] for r in private["inverse_raw_point_records"]],
                         ["original/one2one/A14", "original/one2one/A15"])
        self.assertEqual(private["invalid_boxes"][1]["bbox_xyxy"][0], None)
        canonical(private)  # Nonfinite box values are explicitly represented as null.


if __name__ == "__main__":
    unittest.main()
