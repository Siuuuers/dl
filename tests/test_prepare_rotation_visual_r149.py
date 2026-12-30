"""Focused R149 rendering fixtures using synthetic pixels and targets only."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_rotation_visual_r149 as visual


class VisualTargetPreparationTests(unittest.TestCase):
    def test_zero_canvas_preserves_synthetic_pixels_and_crop_coordinates(self):
        geometry = visual.load_geometry()
        y, x = np.indices((720, 1280))
        rgb = np.stack((x % 251, y % 241, (x + y) % 239), axis=-1).astype(np.uint8)
        canvas, matrix = geometry.render_view(rgb, 0)
        np.testing.assert_array_equal(canvas[376:1096, 96:1376], rgb)
        np.testing.assert_array_equal(canvas[:376], 114)
        source_box = [100.25, 200.75, 150.25, 220.75]
        target = {"class_id": 0, "bbox_xyxy": source_box,
                  "keypoints": [[100.5, 220., 2], [0., 0., 0]]}
        moved = geometry.transform_gold([target], matrix)[0]
        source_crop = visual.crop_bounds(source_box, 1280, 720)
        view_crop = visual.crop_bounds(moved["bbox_xyxy"], 1472, 1472)
        self.assertEqual(np.subtract(view_crop, source_crop).tolist(), [96, 376, 96, 376])
        np.testing.assert_array_equal(canvas[view_crop[1]:view_crop[3], view_crop[0]:view_crop[2]],
                                      rgb[source_crop[1]:source_crop[3], source_crop[0]:source_crop[2]])
        self.assertEqual(moved["keypoints"][1], [0., 0., 0])

    def test_each_target_has_all_four_fixed_views_and_unknown_slots_stay_unknown(self):
        geometry = visual.load_geometry()
        gold = [{"class_id": 0, "bbox_xyxy": [100., 200., 160., 220.],
                 "keypoints": [[100., 220., 2], [160., 220., 2]]},
                {"class_id": 0, "bbox_xyxy": [200., 300., 260., 320.],
                 "keypoints": [[0., 0., 0], [260., 320., 2]]}]
        targets, rasters = {}, {}
        for name, angle in visual.VIEWS:
            targets[name] = gold if angle is None else geometry.transform_gold(gold, geometry.affine_for(angle))
            rasters[name] = np.zeros((720, 1280, 3), np.uint8) if angle is None else np.zeros((1472, 1472, 3), np.uint8)
        records = visual.target_view_records(targets, rasters)
        self.assertEqual(len(records), 2)
        self.assertEqual({(r["row_zero_based"], v["view"]) for r in records for v in r["views"]},
                         {(index, name) for index in range(2) for name, _ in visual.VIEWS})
        for view in records[1]["views"]:
            self.assertEqual(view["keypoints"][0], [0., 0., 0])
            self.assertEqual(view["keypoints"][1][2], 2)


if __name__ == "__main__":
    unittest.main()
