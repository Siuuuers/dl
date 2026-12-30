"""Small adversarial fixtures for audit identities and public/private separation."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_holdout_return_r145 import analyze, compare, concentration
from census_detector_holdout_r144 import _snapshot, census_frames


def box(x, confidence=None):
    value = {"class_id": 0, "bbox_xyxy": [x, 0, x + 10, 10],
             "keypoints": [[x, 5, 2 if confidence is None else 1],
                           [x + 9, 5, 2 if confidence is None else 1]]}
    if confidence is not None:
        value["confidence"] = confidence
    return value


def head(predictions, anchors):
    return {"predictions": predictions, "native_predictions": predictions, "final_anchor_ids": anchors}


class ReplayIdentityTests(unittest.TestCase):
    def test_equal_tp_does_not_hide_reference_loss(self):
        gold = [box(0), box(20), box(40)]
        before = _snapshot("private", gold, [box(0, .9), box(20, .8)], ["p0", "p1"], 100, 100)
        after = _snapshot("private", gold, [box(20, .9), box(40, .8)], ["q0", "q1"], 100, 100)
        change = compare(before, after)
        self.assertEqual(before["score"]["tp"], after["score"]["tp"])
        self.assertEqual(change["lost_reference_ids"], ["private/R001"])
        self.assertEqual(change["gained_reference_ids"], ["private/R003"])
        self.assertEqual(len(change["available_endpoints_lost"]), 2)
        self.assertEqual(len(change["available_endpoints_gained"]), 2)

    def test_same_anchor_number_across_heads_keeps_distinct_owners(self):
        name = "PRIVATE_PHOTO_SENTINEL"
        gold, dimensions = {name: [box(0), box(20)]}, {name: (100, 100)}
        frames = {name: {"one2one": head([box(0, .9)], [7]),
                         "one2many": head([box(20, .8)], [7]),
                         "primary_pool_predictions": [box(0, .9)]}}
        census = census_frames(frames, gold, dimensions)
        public, private = analyze(frames, gold, dimensions, census)
        combined = public["controls"]["primary_plus_all_residuals"]["metrics"]
        self.assertEqual((combined["tp"], combined["fn"], combined["fp"]), (2, 0, 0))
        owners = private["per_photo"][0]["snapshots"]["primary_plus_all_residuals"]["owners"]
        self.assertEqual(set(owners.values()), {"one2one/A7", "one2many/A7"})
        encoded = json.dumps(public)
        self.assertNotIn(name, encoded)
        self.assertNotIn("bbox_xyxy", encoded)
        self.assertNotIn("reference_id", encoded)

    def test_concentration_is_count_weighted_and_order_invariant(self):
        first = concentration([0, 1, 46, 1, 2, 1, 1])
        second = concentration([1, 2, 1, 1, 46, 1])
        self.assertEqual(first, second)
        self.assertEqual(first["photographs"], 6)
        self.assertEqual(first["largest_photo_share"], 46 / 52)
        self.assertEqual(first["inverse_herfindahl"], 52 ** 2 / (46 ** 2 + 2 ** 2 + 4))
        self.assertIsNone(concentration([0, 0])["inverse_herfindahl"])


if __name__ == "__main__":
    unittest.main()
