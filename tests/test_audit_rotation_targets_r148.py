"""Focused native geometry fixtures; no source photographs or labels are read."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_rotation_targets_r148 as audit


def condition(angle=0, scale=1., tx=.5, ty=.5, canvas=(1280, 736)):
    return {"id": "fixture", "clockwise_degrees": angle, "scale": scale,
            "x_center_fraction": tx, "y_center_fraction": ty,
            "canvas_width_height": list(canvas), "suites": ["fixture"]}


def analytic_points(points, spec):
    """Float64 screen-coordinate clockwise rotation independent of native code."""
    radians = math.radians(spec["clockwise_degrees"])
    cosine, sine = math.cos(radians), math.sin(radians)
    x, y = points[..., 0].astype(np.float64) - 640, points[..., 1].astype(np.float64) - 360
    return np.stack((spec["scale"] * (cosine * x - sine * y) + spec["x_center_fraction"] * spec["canvas_width_height"][0],
                     spec["scale"] * (sine * x + cosine * y) + spec["y_center_fraction"] * spec["canvas_width_height"][1]), axis=-1)


class NativeTargetFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package_root = Path(importlib.util.find_spec("ultralytics").origin).parent
        cls.augment, cls.Instances = audit.load_native(package_root)

    def test_zero_angle_native_rectangle_adds_eight_rows(self):
        rp, params = audit.native_params(self.augment, condition())
        np.testing.assert_array_equal(params["M"], np.array([[1, 0, 0], [0, 1, 8], [0, 0, 1]], np.float32))
        points = np.array([[[100, 200, 2], [200, 200, 2]]], np.float32)
        got = rp.apply_keypoints(points.copy(), params["M"], params["size"])
        np.testing.assert_allclose(got[..., :2], [[[100, 208], [200, 208]]], atol=audit.TOLERANCE, rtol=0)

    def test_clockwise_sign_and_independent_coordinates(self):
        points = np.array([[[0, 0, 0], [1280, 720, 2]], [[800, 360, 2], [640, 200, 2]]], np.float32)
        for angle in audit.ANGLES:
            for scale, tx, ty, canvas in ((1., .5, .5, (1280, 736)), (.85, .45, .55, (1472, 1472))):
                spec = condition(angle, scale, tx, ty, canvas)
                rp, params = audit.native_params(self.augment, spec)
                got = rp.apply_keypoints(points.copy(), params["M"], params["size"])
                np.testing.assert_allclose(got[..., :2], analytic_points(points, spec), atol=audit.TOLERANCE, rtol=0)
                # Independently undo translation, scale and clockwise rotation.
                radians = math.radians(angle)
                inverse_basis = np.array([[math.cos(radians), math.sin(radians)], [-math.sin(radians), math.cos(radians)]])
                shifted = got[..., :2].astype(np.float64) - [tx * canvas[0], ty * canvas[1]]
                restored = shifted @ inverse_basis.T / scale + [640, 360]
                np.testing.assert_allclose(restored, points[..., :2], atol=audit.TOLERANCE, rtol=0)
        rp, params = audit.native_params(self.augment, condition(20))
        got = rp.apply_keypoints(points.copy(), params["M"], params["size"])
        self.assertGreater(float(got[1, 0, 1]), 368.)

    def test_enclosure_matches_independent_width_height_formula(self):
        box = np.array([[200, 300, 400, 330]], np.float32)
        for angle in audit.ANGLES:
            spec = condition(angle, .85, .45, .55)
            rp, params = audit.native_params(self.augment, spec)
            got = rp.apply_bboxes(box.copy(), params["M"])[0]
            radians = math.radians(angle)
            w = .85 * (abs(math.cos(radians)) * 200 + abs(math.sin(radians)) * 30)
            h = .85 * (abs(math.sin(radians)) * 200 + abs(math.cos(radians)) * 30)
            center = analytic_points(np.array([[300, 315]], np.float64), spec)[0]
            expected = np.r_[center - [w / 2, h / 2], center + [w / 2, h / 2]]
            np.testing.assert_allclose(got, expected, atol=audit.TOLERANCE, rtol=0)

    def test_unknowns_remain_masked_and_canvas_upper_border_is_inclusive(self):
        rp = self.augment.RandomPerspective(perspective=0)
        points = np.array([[[100, 50, 2], [0, 0, 2]],
                           [[100.001, 50, 2], [-.001, 25, 2]],
                           [[0, 0, 0], [50, 50.001, 2]]], np.float32)
        identity = np.eye(3, dtype=np.float32)
        transformed = rp.apply_keypoints(points.copy(), identity, (100, 50))
        np.testing.assert_array_equal(transformed[..., 2], [[2, 2], [0, 0], [0, 0]])
        instance = self.Instances(np.tile([0, 0, 100, 50], (3, 1)).astype(np.float32),
                                  segments=np.zeros((0, 1000, 2), np.float32), keypoints=transformed.copy(),
                                  bbox_format="xyxy", normalized=False)
        instance.clip(100, 50)
        np.testing.assert_array_equal(instance.keypoints[..., 2], transformed[..., 2])
        self.assertTrue(np.all(instance.keypoints[..., :2] >= 0))
        self.assertLessEqual(float(instance.keypoints[..., 0].max()), 100)
        self.assertLessEqual(float(instance.keypoints[..., 1].max()), 50)
        _, params = audit.native_params(self.augment, condition())
        unknown = rp.apply_keypoints(np.zeros((1, 2, 3), np.float32), params["M"], params["size"])
        np.testing.assert_array_equal(unknown, [[[0, 8, 0], [0, 8, 0]]])
        self.assertFalse(np.any(unknown[..., 2] != 0))

    def test_native_filter_uses_strict_thresholds(self):
        after = np.array([[0, 0, 2, 10], [0, 0, 2.001, 10], [0, 0, 10, 2], [0, 0, 10, 2.001],
                          [0, 0, 2.5, 4], [0, 0, 2.501, 4], [0, 0, 300, 3], [0, 0, 299.9, 3]], np.float32)
        before = after.copy()
        before[4:6] = [0, 0, 10, 10]
        got = self.augment.RandomPerspective.box_candidates(before.T, after.T, area_thr=.1)
        np.testing.assert_array_equal(got, [False, True, False, True, False, True, False, True])

    def test_horizontal_flip_swaps_complete_records_and_one_known_slot(self):
        points = np.array([[[.2, .3, 2], [.8, .4, 2]], [[.2, .3, 2], [0, 0, 0]]], np.float32)
        instances = self.Instances(np.array([[.5, .5, .6, .2], [.5, .5, .6, .2]], np.float32),
                                   segments=np.zeros((0, 1000, 2), np.float32), keypoints=points.copy(),
                                   bbox_format="xywh", normalized=True)
        flip = self.augment.RandomFlip(p=1, direction="horizontal", flip_idx=[1, 0])
        got = flip.apply_instances({"instances": instances},
                                   {"flip": True, "h": 1, "w": 1, "direction": "horizontal", "flip_idx": [1, 0]})
        expected = np.array([[[.2, .4, 2], [.8, .3, 2]], [[1, 0, 0], [.8, .3, 2]]], np.float32)
        np.testing.assert_allclose(got["instances"].keypoints, expected, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(got["instances"].keypoints[..., 2], [[2, 2], [0, 2]])

    def test_aabb_and_lower_points_do_not_identify_rotated_silhouette_box(self):
        rectangle = np.array([[0, 0], [100, 0], [100, 10], [0, 10]], np.float64)
        trapezoid = np.array([[20, 0], [80, 0], [100, 10], [0, 10]], np.float64)
        tight = lambda polygon: np.r_[polygon.min(axis=0), polygon.max(axis=0)]
        np.testing.assert_array_equal(tight(rectangle), tight(trapezoid))
        np.testing.assert_array_equal(rectangle[-2:], trapezoid[-2:])
        rectangle_box = tight(analytic_points(rectangle, condition(20, canvas=(1472, 1472))))
        trapezoid_box = tight(analytic_points(trapezoid, condition(20, canvas=(1472, 1472))))
        self.assertGreater(float(np.max(np.abs(rectangle_box - trapezoid_box))), 1)
        rp, params = audit.native_params(self.augment, condition(20, canvas=(1472, 1472)))
        shared_annotation = np.stack([tight(rectangle), tight(trapezoid)]).astype(np.float32)
        native_boxes = rp.apply_bboxes(shared_annotation, params["M"])
        np.testing.assert_array_equal(native_boxes[0], native_boxes[1])
        np.testing.assert_allclose(native_boxes[0], rectangle_box, atol=audit.TOLERANCE, rtol=0)

    def test_stage_partition_distinguishes_crop_and_whole_target_loss(self):
        boxes = np.array([[30, 20, 60, 30], [100, 100, 101.5, 110],
                          [200, 100, 220, 110], [50, 20, 80, 30]], np.float32)
        points = np.array([[[35, 25, 2], [55, 25, 2]], [[100.1, 105, 2], [101.4, 105, 2]],
                           [[0, 0, 0], [0, 0, 0]], [[55, 25, 2], [0, 0, 0]]], np.float32)
        normalized = np.zeros((4, 11), np.float32)
        normalized[:, 1:3] = (boxes[:, :2] + boxes[:, 2:]) / 2 / [1280, 720]
        normalized[:, 3:5] = (boxes[:, 2:] - boxes[:, :2]) / [1280, 720]
        normalized_points = points.copy()
        normalized_points[..., :2] /= [1280, 720]
        normalized[:, 5:] = normalized_points.reshape(4, 6)
        source = audit.pixel_instances(self.Instances, normalized)
        report, arrays, _ = audit.run_condition(self.augment, self.Instances, condition(tx=.45), normalized,
                                                source.bboxes.copy(), source.keypoints.copy(),
                                                [{"anonymous_id": "fixture", "row_start": 0, "row_stop": 4}])
        np.testing.assert_array_equal(arrays["keep"], [False, False, True, True])
        self.assertEqual(report["endpoint_counts"], {"source_known": 5, "lost_to_canvas": 3,
                         "canvas_surviving_lost_to_target_filter": 2, "retained_known": 0, "unknown_to_known": 0})
        transitions = report["source_to_result_known_category_transitions"]
        self.assertEqual(transitions["2"]["dropped"], 2)
        self.assertEqual(transitions["1"]["0"], 1)
        self.assertEqual(transitions["0"]["0"], 1)
        self.assertTrue(report["native_staged_parity"]["exact_retained_row_identities"])

    def test_fixed_grid_has_shared_centered_controls_without_repeat_execution(self):
        grid = audit.conditions()
        self.assertEqual(len(grid), 196)
        self.assertEqual(sum("centered" in c["suites"] for c in grid), 14)
        self.assertEqual(sum("rectangular_stress" in c["suites"] for c in grid), 189)
        for angle in audit.ANGLES:
            draws = {(c["scale"], c["x_center_fraction"], c["y_center_fraction"]) for c in grid
                     if c["clockwise_degrees"] == angle and "rectangular_stress" in c["suites"]}
            self.assertEqual(len(draws), 27)


if __name__ == "__main__":
    unittest.main()
