"""Synthetic target, provenance and reporting checks; no real model execution."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import proposal_appearance_r133 as appearance
import run_proposal_adequacy_r134 as runner


def record(box):
    return {'class_id': 0, 'bbox_xyxy': box, 'keypoints': [[0, 0, 0], [0, 0, 0]]}


def stage(rows):
    return {'predictions': [row for _, row in rows], 'final_anchor_ids': [a for a, _ in rows]}


class ExpandedSupervision(unittest.TestCase):
    def test_only_partial_overlap_changes_and_inputs_are_immutable(self):
        refs = [record([0, 0, 10, 10]), record([5, 0, 15, 10]), record([30, 1, 30.01, 1.02])]
        boxes = [[0, 0, 10, 10], [0, 0, 10, 10], [5, 0, 15, 10], [0, 0, 15, 10],
                 [1, 1, 2, 2], [20, 0, 25, 5], [30, 1, 30.01, 1.02], [0, 0, 0, 10]]
        proposals, anchors = list(map(record, boxes)), [100, 30, 40, 50, 60, 70, 80, 90]
        unchanged = copy.deepcopy((proposals, refs, anchors))
        prior = appearance.select_training_examples(proposals, refs, anchors)
        selected = runner.expanded_selection(proposals, refs, anchors, prior)
        rows = {r['anchor']: r for r in selected['ledger']}
        self.assertEqual(rows[60]['status'], 'inadequate_overlap')
        self.assertEqual(rows[60]['parent_status'], 'ignored_partial_overlap')
        self.assertEqual(rows[60]['label'], 0)
        self.assertEqual(rows[70]['status'], 'background')
        self.assertEqual(rows[100]['status'], 'ignored_duplicate')
        self.assertEqual(rows[50]['status'], 'ignored_multiple_eligible_references')
        self.assertEqual(rows[90]['status'], 'ignored_invalid_geometry')
        self.assertEqual(rows[80]['status'], 'positive')
        self.assertEqual(rows[80]['known_corners'], 0)
        stripped = lambda r: {k: v for k, v in r.items() if k != 'parent_status'}
        old_rows = {r['anchor']: r for r in prior['ledger']}
        self.assertTrue(all(stripped(r) == old_rows[a] for a, r in rows.items() if a != 60))
        self.assertEqual((proposals, refs, anchors), unchanged)
        reversed_selection = runner.expanded_selection(proposals[::-1], refs, anchors[::-1])
        self.assertEqual([(r['anchor'], r['label']) for r in selected['selected']],
                         [(r['anchor'], r['label']) for r in reversed_selection['selected']])

    def test_exact_iou_boundary_and_empty_reference_semantics(self):
        refs = [record([0, 0, 10, 10])]
        at = runner.expanded_selection([record([0, 0, 20, 10])], refs, [1])['selected'][0]
        below = runner.expanded_selection([record([0, 0, 20.001, 10])], refs, [2])['selected'][0]
        self.assertEqual((at['status'], at['label'], at['reference_iou']), ('positive', 1, .5))
        self.assertEqual((below['status'], below['label']), ('inadequate_overlap', 0))
        self.assertLess(below['maximum_iou'], .5)
        empty = runner.expanded_selection([record([1, 1, 2, 2])], [], [3])['selected'][0]
        self.assertEqual((empty['status'], empty['label']), ('background', 0))

    def test_parent_ledger_change_is_rejected_before_features(self):
        refs, proposals = [record([0, 0, 10, 10])], [record([1, 1, 2, 2])]
        old = appearance.select_training_examples(proposals, refs, [1])
        old['ledger'][0]['maximum_iou'] = .1
        with self.assertRaisesRegex(AssertionError, 'parent selection ledger'):
            runner.expanded_selection(proposals, refs, [1], old)


class Provenance(unittest.TestCase):
    def test_changed_protocol_and_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = root / 'protocol.json'
            runner.write(protocol, {'changed': True})
            with self.assertRaisesRegex(AssertionError, 'Frozen R134 protocol'):
                runner.load_protocol(protocol)
            source = root / 'source.py'
            source.write_text('value = 1\n')
            pin = {'source.py': runner.sha(source)}
            runner.verify_sources(root, pin)
            source.write_text('value = 2\n')
            with self.assertRaisesRegex(AssertionError, 'Source identity'):
                runner.verify_sources(root, pin)

    def test_sealed_model_parent_and_source_changes_stop_evaluation(self):
        protocol = {'inputs': {'staging_sha256': 'staging'}, 'parent': {
            'input_manifest_sha256': 'manifest', 'train_proposals_sha256': 'proposals',
            'export_plan_sha256': 'plan', 'export_receipt_sha256': 'receipt'}}
        sources = {'scripts/example.py': 'unchanged'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ('run-start.json', 'split.json', 'fit-examples.json.gz', 'fit-input-summary.json',
                     'model.json', 'calibration.json.gz', 'fit-summary.json')
            for name in names:
                runner.write(root / name, {'fixture': name})
            seal = {'schema': 'r134-sealed-fit-v1', 'protocol_sha256': runner.PROTOCOL_SHA,
                    'source_sha256': sources, 'parent_sha256': protocol['parent'],
                    'DEV_verifier_evaluation_started': False,
                    'input_sha256': {'staging': 'staging', 'data_manifest': 'manifest',
                        'train_proposals': 'proposals', 'train_export_plan': 'plan',
                        'train_export_receipt': 'receipt'},
                    'files': {name: runner.sha(root / name) for name in names}}
            runner.write(root / 'sealed-fit.json', seal)
            runner.validate_seal(root, protocol, sources)
            with self.assertRaisesRegex(AssertionError, 'source/protocol/parent'):
                runner.validate_seal(root, protocol, {'scripts/example.py': 'changed'})
            other = copy.deepcopy(protocol)
            other['parent']['export_plan_sha256'] = 'changed'
            with self.assertRaisesRegex(AssertionError, 'source/protocol/parent'):
                runner.validate_seal(root, other, sources)
            runner.write(root / 'model.json', {'fixture': 'changed'})
            with self.assertRaisesRegex(AssertionError, 'Sealed fit model.json'):
                runner.validate_seal(root, protocol, sources)


class ImprovementAccounting(unittest.TestCase):
    def test_extra_reduction_is_a_tradeoff_if_a_corner_worsens(self):
        gold = record([0, 0, 10, 10])
        gold['keypoints'] = [[0, 0, 2], [10, 10, 2]]
        prediction = {**copy.deepcopy(gold), 'confidence': .9}
        prediction['keypoints'] = [[0, 0, 1], [10, 10, 1]]
        extra = {**record([30, 0, 40, 10]), 'confidence': .7}
        targets = {'image': [gold], 'empty': []}
        before = runner.parent.evaluate_stages(targets, {'image': stage([(1, prediction), (2, extra)]), 'empty': stage([])})
        clean = runner.parent.evaluate_stages(targets, {'image': stage([(1, prediction)]), 'empty': stage([])})
        outcome = runner.compare(before, clean, ['empty'])
        self.assertTrue(outcome['strict_improvement'])
        self.assertEqual(outcome['removed_extra_anchor_ids'], [['image', 2]])
        worse = copy.deepcopy(prediction)
        worse['keypoints'][0] = [20, 20, 1]
        changed = runner.parent.evaluate_stages(targets, {'image': stage([(1, worse)]), 'empty': stage([])})
        outcome = runner.compare(before, changed, ['empty'])
        self.assertFalse(outcome['strict_improvement'])
        self.assertEqual(outcome['interpretation'], 'tradeoff')
        self.assertTrue(outcome['common_endpoints']['worsened'])
        self.assertFalse(outcome['success_checks']['no_five_pixel_pair_lost'])


if __name__ == '__main__':
    unittest.main()
