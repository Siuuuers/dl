"""Bounded fixtures for R146 raw-point preservation and fail-closed parity."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_orientation_sensitivity_r146 import map_rows_unclamped, numeric_records, parity_check


def record():
    return {"class_id": 0, "bbox_xyxy": [0., 0., 10., 10.], "confidence": .8,
            "keypoints": [[0., 5., .9], [9., 5., .9]]}


def frame():
    value = {"primary_pool_predictions": [record()], "primary_pool_anchor_ids": [7],
             "primary_pool_invalid_anchor_ids": []}
    for head in ("one2many", "one2one"):
        value[head] = {"native_predictions": [record()], "predictions": [record()],
            "native_anchor_ids": [7], "final_anchor_ids": [7],
            "suppression": {"retained_native_prediction_indices": [0], "postclip_050_suppressed": [],
                "postclip_070_prepass": {"retained_primary_prediction_ids": [1],
                    "suppressed_predictions": []} if head == "one2many" else None}}
    return value


class RunnerContractTests(unittest.TestCase):
    def test_raw_points_remain_outside_original_and_canvas_bounds(self):
        rows = [[-5., -5., 1500., 1600., .8, 0., -4., -20., .9, 1500., 1600., .9]]
        original = map_rows_unclamped(rows, original=True)[0]
        canvas = map_rows_unclamped(rows, original=False)[0]
        self.assertEqual(original["bbox_xyxy"], [0., 0., 1280., 720.])
        self.assertEqual(canvas["bbox_xyxy"], [0., 0., 1472., 1472.])
        self.assertEqual(original["keypoints"][0][:2], [-4., -28.])
        self.assertEqual(original["keypoints"][1][:2], [1500., 1592.])
        self.assertEqual(canvas["keypoints"][0][:2], [-4., -20.])
        self.assertEqual(canvas["keypoints"][1][:2], [1500., 1600.])

    def test_parity_does_not_accept_changed_anchor_identity(self):
        old = frame()
        trace = {"input_tensor_sha256": "same-input", "heads": {
            name: {"decoded_sha256": "same-array"} for name in ("one2many", "one2one")}}
        self.assertTrue(parity_check(deepcopy(old), trace, old, trace)["passed"])
        changed = deepcopy(old)
        changed["one2many"]["final_anchor_ids"] = [8]
        with self.assertRaisesRegex(ValueError, "identity differs"):
            parity_check(changed, trace, old, trace)

    def test_numeric_parity_bounds_coordinates_and_probabilities_separately(self):
        old = record()
        small = deepcopy(old)
        small["bbox_xyxy"][0] += .04
        small["confidence"] += .00009
        self.assertTrue(numeric_records([small], [old])["passed"])
        excessive_coordinate = deepcopy(small)
        excessive_coordinate["keypoints"][0][0] += .051
        self.assertFalse(numeric_records([excessive_coordinate], [old])["passed"])
        excessive_probability = deepcopy(small)
        excessive_probability["keypoints"][1][2] += .00011
        self.assertFalse(numeric_records([excessive_probability], [old])["passed"])


if __name__ == "__main__":
    unittest.main()
