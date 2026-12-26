import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import proposal_appearance_r133 as verifier


def record(box, anchor=None):
    row = {"bbox_xyxy": box, "keypoints": [[0, 0, 0], [0, 0, 0]]}
    if anchor is not None:
        row["anchor"] = anchor
    return row


class ProposalTargets(unittest.TestCase):
    def test_partial_front_pixels_and_duplicates_are_not_background(self):
        refs = [record([0, 0, 10, 10]), record([5, 0, 15, 10]),
                record([30, 1, 30.01, 1.02])]
        proposals = [record([0, 0, 10, 10], 100), record([0, 0, 10, 10], 30),
                     record([5, 0, 15, 10], 40), record([0, 0, 15, 10], 50),
                     record([1, 1, 2, 2], 60), record([20, 0, 25, 5], 70),
                     record([30, 1, 30.01, 1.02], 80), record([0, 0, 0, 10], 90)]
        original = copy.deepcopy((proposals, refs))
        selection = verifier.select_training_examples(proposals, refs)
        statuses = {row["anchor"]: row["status"] for row in selection["ledger"]}
        self.assertEqual(statuses, {100: "ignored_duplicate", 30: "positive", 40: "positive",
                                   50: "ignored_multiple_eligible_references",
                                   60: "ignored_partial_overlap", 70: "background",
                                   80: "positive", 90: "ignored_invalid_geometry"})
        self.assertEqual(selection["positive_known_corner_counts"], {"0": 3})
        self.assertEqual(selection["unrepresented_reference_indices"], [])
        self.assertEqual((proposals, refs), original)
        reversed_selection = verifier.select_training_examples(proposals[::-1], refs)
        self.assertEqual([(r["anchor"], r["label"]) for r in selection["selected"]],
                         [(r["anchor"], r["label"]) for r in reversed_selection["selected"]])

    def test_empty_reference_and_bad_reference_have_different_meanings(self):
        selection = verifier.select_training_examples([record([1, 1, 2, 2], 1)], [])
        self.assertEqual(selection["selected"][0]["label"], 0)
        with self.assertRaisesRegex(ValueError, "reference geometry"):
            verifier.select_training_examples([record([1, 1, 2, 2], 1)], [record([0, 0, 0, 10])])
        with self.assertRaisesRegex(ValueError, "unique"):
            verifier.select_training_examples([record([1, 1, 2, 2], 1)] * 2, [])


class AppearanceContract(unittest.TestCase):
    def test_only_pixels_inside_the_declared_integer_crop_affect_features(self):
        rng = np.random.default_rng(133)
        raster = rng.integers(0, 256, size=(48, 150, 3), dtype=np.uint8)
        image = Image.fromarray(raster)
        self.assertEqual(verifier.crop_bounds(image, [10.2, 8.8, 130.1, 39.1]), (10, 8, 131, 40))
        changed = rng.integers(0, 256, size=raster.shape, dtype=np.uint8)
        changed[8:40, 10:131] = raster[8:40, 10:131]
        one = verifier.extract_features(image, [10.2, 8.8, 130.1, 39.1])
        two = verifier.extract_features(Image.fromarray(changed), [10.2, 8.8, 130.1, 39.1])
        self.assertEqual(one.shape, (1620,))
        self.assertEqual(one.dtype, np.dtype("float64"))
        np.testing.assert_array_equal(one, two)

    def test_tiny_visible_roi_is_preserved_but_off_image_roi_is_rejected(self):
        image = Image.new("RGB", (150, 48), (100, 100, 100))
        tiny = verifier.extract_features(image, [2.1, 2.1, 2.11, 2.12])
        np.testing.assert_array_equal(tiny, np.zeros(1620))
        self.assertEqual(verifier.crop_bounds(image, [-4, -8, 151, 51]), (0, 0, 150, 48))
        with self.assertRaisesRegex(ValueError, "intersection"):
            verifier.extract_features(image, [151, 1, 153, 2])
        with self.assertRaisesRegex(ValueError, "RGB"):
            verifier.extract_features(image.convert("L"), [1, 1, 2, 2])

    def test_json_roundtrip_and_fixed_fit_are_deterministic(self):
        labels = np.asarray([0] * 12 + [1] * 12)
        features = np.zeros((24, 1620))
        features[:, 0] = labels
        features[:, 1] = np.tile(np.linspace(0.1, 0.8, 12), 2)
        fitted = verifier.fit(features, labels)
        reloaded = json.loads(json.dumps(fitted, allow_nan=False))
        repeat = verifier.fit(features, labels)
        np.testing.assert_array_equal(verifier.decision_function(fitted, features),
                                      verifier.decision_function(reloaded, features))
        np.testing.assert_array_equal(fitted["coef"], repeat["coef"])
        ranks = verifier.score(reloaded, features)
        self.assertTrue(np.all(ranks[:12] < 0.5))
        self.assertTrue(np.all(ranks[12:] > 0.5))
        self.assertTrue(fitted["converged"])
        self.assertLessEqual(fitted["portable_max_absolute_logit_delta"], 1e-10)
        altered = copy.deepcopy(fitted)
        altered["feature_spec"]["resize_wh"] = [64, 64]
        with self.assertRaisesRegex(ValueError, "contract"):
            verifier.score(altered, features)
        altered = copy.deepcopy(fitted)
        altered["feature_versions"]["Pillow"] = "wrong"
        with self.assertRaisesRegex(ValueError, "versions"):
            verifier.score(altered, features)

    def test_unsupported_fit_partitions_fail_before_model_artifact(self):
        features = np.zeros((2, 1620))
        with self.assertRaisesRegex(ValueError, "both classes"):
            verifier.fit(features, [1, 1])
        with self.assertRaisesRegex(ValueError, "Sample weights"):
            verifier.fit(features, [0, 1], sample_weight=[1, 0])
        features[1, 4] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            verifier.fit(features, [0, 1])


if __name__ == "__main__":
    unittest.main()
