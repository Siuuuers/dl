"""Context isolation, numeric portability and provenance; one toy fit only."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import proposal_appearance_r133 as appearance
import proposal_context_r136 as context
import run_proposal_context_r136 as runner


class ContextFeatures(unittest.TestCase):
    def test_ordered_inside_half_has_the_exact_parent_feature_hash(self):
        rng = np.random.default_rng(136)
        image = Image.fromarray(rng.integers(0, 256, (120, 200, 3), dtype=np.uint8))
        boxes = [[20.2, 8.8, 60.6, 28.4], [70, 40, 150, 80], [2.1, 2.1, 2.11, 2.12]]
        original = copy.deepcopy(boxes)
        parent = np.stack([appearance.extract_features(image, box) for box in boxes])
        features = np.stack([context.extract_features(image, box) for box in boxes])
        self.assertEqual(features.shape, (3, 3240))
        np.testing.assert_array_equal(features[:, :1620], parent)
        self.assertEqual(context.array_hash(features[:, :1620], '<f8'), context.array_hash(parent, '<f8'))
        self.assertEqual(boxes, original)

    def test_surrounding_pixels_affect_context_but_not_inside(self):
        raster = np.full((120, 200, 3), 100, dtype=np.uint8)
        image = Image.fromarray(raster)
        box = [70, 40, 150, 80]
        before = context.extract_features(image, box)
        raster[30:39, 50:170] = np.random.default_rng(136).integers(0, 256, (9, 120, 3), dtype=np.uint8)
        after = context.extract_features(Image.fromarray(raster), box)
        np.testing.assert_array_equal(before[:1620], after[:1620])
        self.assertTrue(np.any(before[1620:] != after[1620:]))

    def test_pixels_outside_the_expanded_integer_crop_have_no_effect(self):
        rng = np.random.default_rng(137)
        raster = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
        box = [70, 40, 150, 80]
        changed = rng.integers(0, 256, raster.shape, dtype=np.uint8)
        changed[30:90, 50:170] = raster[30:90, 50:170]
        np.testing.assert_array_equal(context.extract_features(Image.fromarray(raster), box),
                                      context.extract_features(Image.fromarray(changed), box))

    def test_float_padding_clipping_tiny_roi_and_invalid_original(self):
        image = Image.new('RGB', (100, 50), (100, 100, 100))
        expanded = context.context_box(image, [20.2, 8.8, 60.6, 28.4])
        np.testing.assert_allclose(expanded, [10.1, .8, 70.7, 36.4], rtol=0, atol=1e-14)
        self.assertEqual(appearance.crop_bounds(image, expanded), (10, 0, 71, 37))
        self.assertEqual(appearance.crop_bounds(image, context.context_box(image, [1.5, 2.5, 6.5, 5.5])),
                         (0, 0, 15, 14))
        np.testing.assert_array_equal(context.extract_features(image, [2.1, 2.1, 2.11, 2.12]), np.zeros(3240))
        # Expansion would intersect the image, but the original ROI is invalid.
        with self.assertRaisesRegex(ValueError, 'intersection'):
            context.extract_features(image, [101, 1, 102, 2])
        with self.assertRaisesRegex(ValueError, 'positive dimensions'):
            context.extract_features(image, [1, 1, 1, 2])


class PortableModel(unittest.TestCase):
    def test_3240_native_parity_roundtrip_and_model_guards(self):
        labels = np.asarray([0] * 12 + [1] * 12)
        features = np.zeros((24, 3240))
        features[:, 0] = labels
        features[:, 1620] = labels
        features[:, 1621] = np.tile(np.linspace(.1, .8, 12), 2)
        model = context.fit(features, labels)  # One synthetic fit; no study data.
        self.assertEqual(model['native_portable_parity_rows'], 24)
        self.assertLessEqual(model['native_portable_max_absolute_logit_delta'], 1e-10)
        self.assertEqual(len(model['coef']), 3240)
        restored = json.loads(json.dumps(model, allow_nan=False))
        expected = context.decision_function(model, features)
        np.testing.assert_array_equal(expected, context.decision_function(restored, features))
        self.assertTrue(np.all(expected[:12] < 0) and np.all(expected[12:] > 0))
        self.assertEqual(context.decision_function(model, features[:0]).shape, (0,))
        bad = copy.deepcopy(model); bad['feature_spec']['context']['fraction'] = .5
        with self.assertRaisesRegex(ValueError, 'contract'):
            context.validate_artifact(bad)
        bad = copy.deepcopy(model); bad['mean'] = bad['mean'][:1620]
        with self.assertRaisesRegex(ValueError, 'model mean'):
            context.validate_artifact(bad)
        bad = copy.deepcopy(model); bad['scale'][0] = 0
        with self.assertRaisesRegex(ValueError, 'scaling'):
            context.validate_artifact(bad)
        bad = copy.deepcopy(model); bad['feature_versions']['Pillow'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'versions'):
            context.validate_artifact(bad)
        with self.assertRaisesRegex(ValueError, 'Both context fit classes'):
            context.fit(features, np.zeros(len(features)))


class Provenance(unittest.TestCase):
    def test_changed_protocol_or_sealed_model_is_rejected(self):
        protocol = {'parent_r134': {'p': '134'}, 'parent_r135': {'p': '135'},
                    'fixed_inputs': {'inside_feature_array_sha256_f64_le': 'inside', 'label_array_sha256_i8': 'labels'}}
        prior = {'inputs': {'staging_sha256': 'staging'},
                 'parent': {'input_manifest_sha256': 'manifest', 'train_proposals_sha256': 'proposals'}}
        sources = {'scripts/example.py': 'source'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner.write(root / 'protocol.json', {'changed': True})
            with self.assertRaisesRegex(AssertionError, 'Frozen R136 protocol'):
                runner.load_protocol(root / 'protocol.json')
            names = ('run-start.json', 'split.json', 'fit-input-summary.json', 'model.json',
                     'calibration.json.gz', 'fit-summary.json')
            for name in names:
                runner.write(root / name, {'fixture': name})
            seal = {'schema': 'r136-sealed-fit-v1', 'protocol_sha256': runner.PROTOCOL_SHA,
                    'source_sha256': sources, 'parent_r134_sha256': protocol['parent_r134'],
                    'parent_r135_sha256': protocol['parent_r135'], 'DEV_verifier_evaluation_started': False,
                    'files': {name: runner.sha(root / name) for name in names},
                    'input_sha256': {'staging': 'staging', 'data_manifest': 'manifest',
                        'train_proposals': 'proposals', 'inside_feature_matrix': 'inside', 'labels': 'labels'}}
            runner.write(root / 'sealed-fit.json', seal)
            runner.validate_seal(root, protocol, prior, sources)
            with self.assertRaisesRegex(AssertionError, 'source/protocol/parent'):
                runner.validate_seal(root, protocol, prior, {'scripts/example.py': 'changed'})
            runner.write(root / 'model.json', {'changed': True})
            with self.assertRaisesRegex(AssertionError, 'model.json'):
                runner.validate_seal(root, protocol, prior, sources)


if __name__ == '__main__':
    unittest.main()
