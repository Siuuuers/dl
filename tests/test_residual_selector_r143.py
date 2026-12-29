"""R143 supervision and no-DEV-on-abstention boundary examples; no real fits."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_residual_selector_r143 as study


def prediction(box, score=.6):
    return {'bbox_xyxy': list(box), 'confidence': score, 'class_id': 0,
            'keypoints': [[0., 0., .1], [0., 0., .1]]}


def reference(box):
    return {'bbox_xyxy': list(box), 'class_id': 0,
            'keypoints': [[0., 0., 0], [0., 0., 0]]}


def frame(primary, alternate):
    return {'one2one': {'predictions': primary, 'final_anchor_ids': list(range(100, 100 + len(primary)))},
            'one2many': {'predictions': alternate, 'final_anchor_ids': list(range(200, 200 + len(alternate)))},
            'primary_pool_predictions': primary,
            'primary_pool_anchor_ids': list(range(100, 100 + len(primary)))}


class ResidualStudyContracts(unittest.TestCase):
    def test_full_pool_representative_is_fixed_before_conflict_filter(self):
        data = frame([prediction([0, 0, 12, 10], .4)],
                     [prediction([0, 0, 20, 10], .7), prediction([8, 0, 20, 10], .8)])
        rows, ledger, original = study.label_frame('example', data, [reference([0, 0, 20, 10])], 'fit')
        self.assertEqual(original['selected'][0]['anchor'], 200)
        self.assertEqual(ledger[0]['eligibility'], 'primary_conflict')
        self.assertEqual(len(rows), 1)
        candidate = rows[0]
        self.assertEqual(candidate['original_r142_fit_category'], 'duplicate_adequate_proposal')
        self.assertEqual(candidate['arm_labels'], {'residual_original': None, 'residual_usefulness': 0})
        self.assertEqual(candidate['category'], 'redundant_match_reassignment')
        self.assertEqual(candidate['delta_tp'], 0)
        self.assertEqual(candidate['delta_fp'], 1)
        self.assertEqual(candidate['matching_reassignments'], [{'reference_id': 'example/R001',
            'before_prediction_id': 'one2one/A100', 'after_prediction_id': 'one2many/A201'}])

    def test_useful_ambiguous_owner_stays_out_of_fitting_but_is_not_runtime_vetoed(self):
        data = frame([], [prediction([0, 0, 20, 10])])
        gold = [reference([0, 0, 10, 10]), reference([10, 0, 20, 10])]
        fit, _, _ = study.label_frame('example', data, gold, 'fit')
        calibration, ledger, _ = study.label_frame('example', data, gold, 'calibration')
        self.assertEqual(fit[0]['proposed_incremental_usefulness_label'], 1)
        self.assertEqual(fit[0]['adequate_owner'], 'multiple')
        self.assertEqual(fit[0]['arm_labels'], {'residual_original': None, 'residual_usefulness': None})
        self.assertEqual(calibration[0]['adequate_owner'], 'multiple')
        self.assertEqual(ledger[0]['eligibility'], 'residual_candidate')
        output = study.helper.apply_policy([], [], data['one2many']['predictions'], [200], [1.], 1.)
        self.assertEqual(len(output['added']), 1)

    def test_half_overlap_remains_eligible_and_invalid_primary_is_preserved(self):
        data = frame([prediction([0, 0, 10, 10]), prediction([100, 100, 100, 110])],
                     [prediction([0, 0, 20, 10]), prediction([10, 20, 10, 30])])
        rows, ledger, _ = study.label_frame('example', data, [reference([10, 0, 20, 10])], 'fit')
        self.assertEqual(rows[0]['primary_maximum_iou'], .5)
        self.assertEqual(rows[0]['arm_labels'], {'residual_original': 1, 'residual_usefulness': 1})
        self.assertEqual(rows[0]['before']['fp'], 2)
        self.assertEqual(rows[0]['after']['fp'], 2)
        self.assertEqual(rows[0]['delta_tp'], 1)
        self.assertEqual(ledger[1]['eligibility'], 'invalid_geometry')

    def test_no_reference_intersection_is_non_useful_without_claiming_background(self):
        data = frame([], [prediction([50, 50, 60, 60])])
        rows, _, _ = study.label_frame('example', data, [reference([0, 0, 10, 10])], 'fit')
        self.assertEqual(rows[0]['reference_overlap_category'], 'zero_intersection')
        self.assertEqual(rows[0]['category'], 'inadequate_localization')
        self.assertEqual(rows[0]['arm_labels'], {'residual_original': 0, 'residual_usefulness': 0})
        self.assertEqual(rows[0]['delta_fp'], 1)

    def test_abstaining_study_does_not_open_or_score_development(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('protocol.json', 'implementation.json', 'sealed-fit.json'):
                (root / name).write_text('{}\n')
            args = SimpleNamespace(protocol=root / 'protocol.json', implementation=root / 'implementation.json',
                fitted=root, output=root / 'evaluation', native=Path('/must-not-be-read'))
            seal = {'source_sha256': {'source': 'sealed'}}
            policies = {arm: {'status': 'abstain_keep_primary', 'threshold_logit': None} for arm in study.ARMS}
            with mock.patch.object(study, 'authenticate_implementation', return_value=({'development': {'limits': []}}, {})), \
                 mock.patch.object(study, 'load_fitted', return_value=(seal, {}, policies, [])), \
                 mock.patch.object(study, 'source_hashes', return_value=seal['source_sha256']), \
                 mock.patch.object(study.previous, 'development_frames', side_effect=AssertionError('DEV opened')) as opened, \
                 mock.patch.object(study.previous, 'score_frames', side_effect=AssertionError('DEV scored')) as scored, \
                 mock.patch.object(study.previous, 'measured', side_effect=AssertionError('DEV matched')) as measured, \
                 mock.patch.object(study.helper, 'fit', side_effect=AssertionError('Unexpected fit')) as fitted, \
                 redirect_stdout(io.StringIO()):
                study.evaluate_development(args)
            for operation in (opened, scored, measured, fitted):
                operation.assert_not_called()
            result = json.loads((args.output / 'results.json').read_text())
            self.assertEqual(result['status'], 'skipped_all_arms_abstained')
            self.assertFalse(result['work']['development_arrays_or_labels_read'])
            self.assertEqual(result['work']['development_images_scored_by_arm'], dict.fromkeys(study.ARMS, 0))
            self.assertTrue(all(not arm['new_development_measurement'] for arm in result['arms'].values()))
            self.assertFalse((args.output / 'comparators.json.gz').exists())


if __name__ == '__main__':
    unittest.main()
