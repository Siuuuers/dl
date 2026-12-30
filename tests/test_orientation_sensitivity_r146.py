"""Focused controls for the R146 geometry and box-independent pair metric."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from orientation_sensitivity_r146 import (ANGLES, affine_for, geometry_checks,
    inverse_affine, inverse_predictions, render_view, score_ordered_pairs,
    transform_gold, transform_point)


def pair(x, y=100, confidence=None, width=10):
    return {"class_id": 0, "bbox_xyxy": [x, y - 10, x + width, y],
            "keypoints": [[x, y, 2 if confidence is None else 1],
                          [x + width, y, 2 if confidence is None else 1]],
            **({"confidence": confidence} if confidence is not None else {})}


class GeometryTests(unittest.TestCase):
    def test_clockwise_sign_roundtrip_and_full_source_preservation(self):
        self.assertEqual(transform_point([650, 360], affine_for(90)), [736.0, 746.0])
        for angle in ANGLES:
            matrix = affine_for(angle)
            self.assertTrue(geometry_checks(matrix)["source_boundary_preserved"])
            for point in ([0, 0], [1280, 720], [324.5, 604.25]):
                result = transform_point(transform_point(point, matrix), inverse_affine(matrix))
                for actual, expected in zip(result, point):
                    self.assertAlmostEqual(actual, expected, places=9)

    def test_zero_canvas_exact_pixels_and_unknown_slots(self):
        import numpy as np
        image = np.arange(720 * 1280 * 3, dtype=np.uint32).astype(np.uint8).reshape(720, 1280, 3)
        canvas, matrix = render_view(image, 0)
        self.assertEqual(canvas.shape, (1472, 1472, 3))
        self.assertTrue(np.array_equal(canvas[376:1096, 96:1376], image))
        self.assertTrue(np.all(canvas[:376] == 114))
        self.assertTrue(np.all(canvas[:, :96] == 114))
        self.assertEqual(matrix, [[1.0, -0.0, 96.0], [0.0, 1.0, 376.0]])
        gold = pair(100)
        gold["keypoints"][0] = [0, 0, 0]
        transformed = transform_gold([gold], affine_for(20))[0]
        self.assertEqual(transformed["keypoints"][0], [0, 0, 0])
        self.assertEqual(gold["keypoints"][0], [0, 0, 0])
        self.assertIn("proxy", transformed["box_target_semantics"])

    def test_inverse_keeps_outside_points_unclamped(self):
        matrix = affine_for(20)
        prediction = pair(100, confidence=.9)
        prediction["keypoints"][0] = transform_point([-3, 100], matrix) + [1]
        prediction["keypoints"][1] = transform_point([110, 100], matrix) + [1]
        mapped = inverse_predictions([prediction], matrix)[0]
        self.assertAlmostEqual(mapped["keypoints"][0][0], -3, places=9)
        self.assertEqual(score_ordered_pairs([pair(100)], [mapped], 5)["eligible_output_pairs"], 0)


class PairMetricTests(unittest.TestCase):
    def test_augmenting_path_resolves_crowding_and_preserves_partial_denominator(self):
        gold = [pair(100), pair(108), pair(250)]
        gold[2]["keypoints"][0] = [0, 0, 0]
        predictions = [pair(104, confidence=.9), pair(100, confidence=.8), pair(250, confidence=.7)]
        measured = score_ordered_pairs(gold, predictions, 5)
        self.assertEqual(measured["complete_reference_pairs"], 2)
        self.assertEqual(measured["matched_complete_pairs"], 2)
        self.assertEqual([(r["gold_index"], r["prediction_index"]) for r in measured["matches"]], [(0, 1), (1, 0)])
        self.assertEqual(measured["unassociated_output_pairs_not_false_positives"], 1)
        self.assertEqual(measured, score_ordered_pairs(gold, predictions, 5))
        self.assertGreaterEqual(score_ordered_pairs(gold, predictions, 10)["matched_complete_pairs"], 2)
        self.assertNotIn("fp", measured)

    def test_threshold_visibility_slots_and_empty_source(self):
        gold = pair(100, width=30)
        normal = pair(100, confidence=.9, width=30)
        low_score = deepcopy(normal); low_score["confidence"] = .25
        low_point = deepcopy(normal); low_point["keypoints"][0][2] = .49
        swapped = deepcopy(normal); swapped["keypoints"].reverse()
        result = score_ordered_pairs([gold], [low_score, low_point, swapped], 10)
        self.assertEqual(result["matched_complete_pairs"], 0)
        self.assertEqual(result["eligible_output_pairs"], 1)
        empty = score_ordered_pairs([], [normal], 5)
        self.assertIsNone(empty["coverage"])
        self.assertEqual(empty["unassociated_output_pairs_not_false_positives"], 1)

    def test_import_does_not_load_model_or_image_runtime(self):
        code = "import sys;sys.path.insert(0,'scripts');import orientation_sensitivity_r146;print([n for n in ('torch','ultralytics','cv2','numpy','PIL') if n in sys.modules])"
        result = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True).strip()
        self.assertEqual(json.loads(result), [])


if __name__ == "__main__":
    unittest.main()
