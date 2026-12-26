"""Synthetic portability/composition checks; no cassette fit or DEV use.

One suite execution performs two 32-row toy SVC fits: the portable implementation
and a separate native oracle. These are software checks, not the single study fit.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import proposal_appearance_r133 as appearance
import proposal_rbf_r135 as rbf
import run_proposal_rbf_r135 as runner


def parent_fixture():
    return {'schema': appearance.SCHEMA, 'feature_spec': copy.deepcopy(appearance.FEATURE_SPEC),
            'fit_spec': dict(appearance.FIT_SPEC), 'feature_versions': rbf.versions(appearance.FEATURE_PACKAGES),
            'classes': [0, 1], 'converged': True, 'mean': np.zeros(1620).tolist(),
            'scale': np.ones(1620).tolist(), 'coef': np.zeros(1620).tolist(), 'intercept': 0.0}


def record(box, confidence=None):
    row = {'class_id': 0, 'bbox_xyxy': box, 'keypoints': [[0, 0, 0], [0, 0, 0]]}
    if confidence is not None:
        row['confidence'] = confidence
    return row


def stage(items):
    return {'final_anchor_ids': [a for a, _ in items], 'predictions': [p for _, p in items]}


class PortableKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sklearn.svm import SVC
        from threadpoolctl import threadpool_limits
        cls.features = np.zeros((32, 1620), dtype=np.float64)
        cls.features[:, :2] = np.tile([[-1, -1], [-1, 1], [1, -1], [1, 1]], (8, 1))
        cls.labels = np.tile([0, 1, 1, 0], 8)
        cls.parent = parent_fixture()
        cls.model, cls.payload = rbf.fit(cls.features, cls.labels, cls.parent)
        cls.arrays = rbf.load_support_vectors(cls.payload, cls.model)
        # A separate native synthetic oracle checks unseen rows, not only training parity.
        cls.native = SVC(C=1.0, kernel='rbf', gamma=cls.model['resolved_gamma'], class_weight='balanced',
                         probability=False, tol=.001, shrinking=True, cache_size=256,
                         max_iter=100000, random_state=133)
        with threadpool_limits(limits=1):
            cls.native.fit(cls.features, cls.labels)

    def test_native_portable_parity_on_fit_and_unseen_rows_and_sign(self):
        values = rbf.decision_function(self.model, self.arrays, self.features)
        np.testing.assert_allclose(values, self.native.decision_function(self.features), atol=1e-9, rtol=1e-9)
        self.assertTrue(np.all(values[self.labels == 1] > 0))
        self.assertTrue(np.all(values[self.labels == 0] < 0))
        unseen = np.zeros((145, 1620))
        unseen[:, :3] = np.random.default_rng(135).normal(size=(145, 3))
        observed = rbf.decision_function(self.model, self.arrays, unseen)
        np.testing.assert_allclose(observed, self.native.decision_function(unseen), atol=1e-9, rtol=1e-9)
        segmented = np.concatenate([rbf.decision_function(self.model, self.arrays, part)
                                    for part in (unseen[:3], unseen[3:80], unseen[80:])])
        np.testing.assert_array_equal(observed, segmented)
        self.assertEqual(rbf.decision_function(self.model, self.arrays, unseen[:0]).shape, (0,))
        self.assertEqual(self.model['mean'], self.parent['mean'])
        self.assertEqual(self.model['scale'], self.parent['scale'])
        self.assertFalse(self.model['scaler_refitted'])

    def test_numeric_roundtrip_digest_dtype_and_no_pickle(self):
        model = json.loads(json.dumps(self.model, allow_nan=False))
        arrays = rbf.load_support_vectors(self.payload, model)
        np.testing.assert_array_equal(rbf.decision_function(model, arrays, self.features),
                                      rbf.decision_function(self.model, self.arrays, self.features))
        with self.assertRaisesRegex(ValueError, 'identity'):
            rbf.load_support_vectors(self.payload + b'changed', model)
        bad = dict(arrays)
        bad['support_vectors'] = bad['support_vectors'].astype(np.float32)
        with self.assertRaisesRegex(ValueError, 'numeric support'):
            rbf.decision_function(model, bad, self.features)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, support_vectors=np.array([object()], dtype=object),
                            dual_coef=arrays['dual_coef'], support_indices=arrays['support_indices'])
        payload = buffer.getvalue()
        model['support_vectors_bytes'] = len(payload)
        model['support_vectors_sha256'] = hashlib.sha256(payload).hexdigest()
        with self.assertRaisesRegex(ValueError, 'allow_pickle=False'):
            rbf.load_support_vectors(payload, model)

    def test_gamma_versions_shapes_and_convergence_contracts(self):
        for change, message in [({'resolved_gamma': self.model['resolved_gamma'] * 2}, 'gamma'),
                                ({'native_fit_status': 1}, 'contract'),
                                ({'iterations': [100000]}, 'convergence')]:
            bad = copy.deepcopy(self.model); bad.update(change)
            with self.assertRaisesRegex(ValueError, message):
                rbf.validate_artifact(bad)
        bad = copy.deepcopy(self.model); bad['portable_versions']['scipy'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'versions'):
            rbf.validate_artifact(bad)
        bad = copy.deepcopy(self.model); bad['scale'] = [1.0]
        with self.assertRaisesRegex(ValueError, 'scaler'):
            rbf.validate_artifact(bad)
        with self.assertRaisesRegex(ValueError, 'Both fit classes'):
            rbf.fit(self.features, np.zeros(len(self.features)), self.parent)
        invalid = self.features.copy(); invalid[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            rbf.decision_function(self.model, self.arrays, invalid)


class Composition(unittest.TestCase):
    def fixture(self, weak_is_front):
        good = record([0, 0, 10, 10], .9)
        strong_extra = record([30, 0, 40, 10], .7)
        weak = record([60, 0, 70, 10], .2)
        baseline = {'i': stage([(1, good), (2, strong_extra)])}
        lower = {'i': stage([(1, good), (2, strong_extra), (3, weak)])}
        gold = {'i': [record([0, 0, 10, 10])] + ([record([60, 0, 70, 10])] if weak_is_front else [])}
        scores = {'i': {1: 3.0, 2: -2.0, 3: -.5}}
        policies = {'admission': {'threshold_logit': -3.0}, 'rejection': {'threshold_logit': 0.0}}
        return gold, baseline, lower, scores, policies

    def test_composition_never_restores_rejected_strong_box(self):
        gold, baseline, lower, scores, policies = self.fixture(True)
        original = copy.deepcopy((baseline, lower))
        chosen = runner.calibrate_combined(gold, baseline, lower, scores, policies)
        self.assertTrue(chosen['enabled'])
        self.assertEqual(chosen['composition_trials'], 1)
        self.assertFalse(chosen['joint_threshold_search'])
        result = runner.combined_outputs(baseline, lower, scores, chosen)
        self.assertEqual(result['i']['final_anchor_ids'], [1, 3])
        self.assertNotIn(2, result['i']['final_anchor_ids'])
        self.assertEqual((baseline, lower), original)
        self.assertEqual(chosen['selected_measurement']['detection']['fn'], 0)
        self.assertEqual(chosen['selected_measurement']['detection']['fp'], 0)

    def test_failed_guard_restores_the_whole_original_baseline(self):
        gold, baseline, lower, scores, policies = self.fixture(False)
        chosen = runner.calibrate_combined(gold, baseline, lower, scores, policies)
        self.assertFalse(chosen['enabled'])
        self.assertEqual(chosen['status'], 'abstain_keep_baseline')
        self.assertFalse(chosen['guard']['no_new_unmatched_image_anchor'])
        self.assertEqual(chosen['attempted_changes']['new_extra_anchor_ids'], [['i', 3]])
        self.assertEqual(runner.combined_outputs(baseline, lower, scores, chosen), baseline)
        self.assertEqual(chosen['selected_changes']['added_output_ids'], [])
        self.assertEqual(chosen['selected_changes']['removed_output_ids'], [])


class FrozenProtocol(unittest.TestCase):
    def test_changed_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'protocol.json'
            runner.write(path, {'changed': True})
            with self.assertRaisesRegex(AssertionError, 'Frozen R135 protocol'):
                runner.load_protocol(path)


if __name__ == '__main__':
    unittest.main()
