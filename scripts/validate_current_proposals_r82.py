#!/usr/bin/env python3
"""Focused synthetic R82 stage and exact-control checks; no model is loaded."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import diagnose_current_proposals_r82 as study
from build_current_proposals_r82_notebook import build


def rejects(function):
    try: function()
    except (RuntimeError, ValueError): return True
    raise AssertionError('Expected rejection')


def target(box):
    return {'class_id': 0, 'bbox_xyxy': box, 'keypoints': [[box[0], box[3]-1., 2], [box[2]-1., box[3]-1., 2]]}


def fixture(boxes, scores, gold):
    raw = np.zeros((1, 11, len(boxes)), dtype=np.float32)
    for index, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box
        raw[0, :5, index] = [(x1+x2)/2., (y1+y2)/2.+8., x2-x1, y2-y1, score]
        raw[0, 5:, index] = [x1, y2+7., .9, x2-1., y2+7., .9]
    input_boxes = study.capture.stages.input_boxes(raw)
    native, _ = study.capture.stages.native_select(input_boxes, raw[0, 4], .25)
    suppressed, ties = study.capture.native_rank_trace(input_boxes, raw[0, 4], native)
    primary = study.capture.stages.prediction_records(raw, input_boxes, native)
    _, audit = study.capture.postclip_nms(primary)
    above = np.flatnonzero(raw[0, 4] > .25)
    trace = {'native_anchor_indices': native, 'postclip_anchor_indices': [native[index-1] for index in audit['retained_primary_prediction_ids']],
        'postclip_audit': audit, 'native_suppression': {str(index): value for index, value in suppressed.items()},
        'native_equal_maximum_choices': ties, 'descending_confident_anchor_indices': above[np.argsort(-raw[0, 4, above], kind='stable')].tolist()}
    return study.analyze_image('synthetic', 'fixture', [target(box) for box in gold], raw, trace, primary)


def validate(root, prepared_work):
    checks = {}
    rows, misses, duplicates, coverage = fixture([[0., 0., 10., 10.]], [.9], [[100., 100., 110., 110.]])
    assert misses[0]['stage'] == 'no_iou_eligible_decoded_box' and misses[0]['best_geometry_candidate'] is None and misses[0]['highest_confidence_eligible_candidate'] is None
    rows, misses, duplicates, coverage = fixture([[0., 0., 10., 10.]], [.25], [[0., 0., 10., 10.]])
    assert misses[0]['stage'] == 'confidence_gate' and misses[0]['highest_confidence_eligible_candidate']['prediction']['confidence'] == .25
    rows, misses, duplicates, coverage = fixture([[0., 0., 10., 10.], [.5, 0., 10.5, 10.]], [.9, .8], [[0., 0., 10., 10.], [3.5, 0., 13.5, 10.]])
    assert len(misses) == 1 and misses[0]['stage'] == 'native_nms' and len(misses[0]['native_suppression_witnesses']) == 1
    assert coverage['decoded']['maximum_one_to_one_matches'] == 2 and coverage['native_nms']['maximum_one_to_one_matches'] == 1
    rows, misses, duplicates, coverage = fixture([[-100., 0., 100., 10.], [5., 0., 105., 10.]], [.9, .8], [[0., 0., 100., 10.], [35., 0., 135., 10.]])
    assert len(misses) == 1 and misses[0]['stage'] == 'postclip_suppression' and len(misses[0]['postclip_suppression_witnesses']) == 1
    assert coverage['native_nms']['maximum_one_to_one_matches'] == 2 and coverage['postclip']['maximum_one_to_one_matches'] == 1
    rows, misses, duplicates, coverage = fixture([[0., 0., 10., 10.]], [.9], [[0., 0., 10., 10.], [2., 0., 12., 10.]])
    assert len(misses) == 1 and misses[0]['stage'] == 'retained_assignment_contention'
    assert all(graph['references_with_any_candidate'] == 2 and graph['maximum_one_to_one_matches'] == 1 for graph in coverage.values())
    checks['all_five_first_lost_stages_and_support_versus_matching'] = 'passed on explicit synthetic fixtures; no current stage outcomes measured'
    rows, misses, duplicates, coverage = fixture([[0., 0., 10., 10.], [3., 0., 13., 10.]], [.9, .8], [[0., 0., 10., 10.]])
    assert not misses and len(duplicates) == 1 and duplicates[0]['anchor_index'] == 1
    assert .5 <= duplicates[0]['competitors'][0]['prediction_pair_iou'] <= .7
    assert coverage['postclip']['candidate_count'] == 2 and coverage['postclip']['maximum_one_to_one_matches'] == 1
    checks['duplicate_competitor_reference_and_prediction_overlap_witness'] = 'passed'
    expected = study.controls(root)
    inputs = study.prior.load_inputs(study.prior.prepared_inputs(prepared_work))
    native = {key: deepcopy(value['original']) for key, value in expected.items()}
    gates = study.identity_gates(inputs, expected, native)
    assert all(gate['passed'] and gate['exact_original_records_equal'] for gate in gates.values())
    key = study.KEYS[0]
    image = next(image for image in sorted(native[key]) if native[key][image])
    changed = deepcopy(native)
    changed[key][image][0]['keypoints'][0][0] = math.nextafter(changed[key][image][0]['keypoints'][0][0], math.inf)
    gates = study.identity_gates(inputs, expected, changed)
    assert not gates[key]['passed'] and not gates[key]['exact_original_records_equal'] and gates[key]['unchanged_r78_decision_gate']['passed']
    checks['corner_only_subtolerance_change_fails_exact_gate'] = 'passed'
    signed_expected = deepcopy(expected)
    signed_expected[key]['original'][image][0]['keypoints'][0][0] = 0.
    signed_native = {name: deepcopy(value['original']) for name, value in signed_expected.items()}
    signed_native[key][image][0]['keypoints'][0][0] = -0.
    gates = study.identity_gates(inputs, signed_expected, signed_native)
    assert not gates[key]['passed'] and not gates[key]['exact_original_records_equal'] and gates[key]['unchanged_r78_decision_gate']['passed']
    checks['signed_zero_difference_fails_serialized_identity_gate'] = 'passed on an in-memory synthetic control variant'
    assert study.read(root / study.PROTOCOL_PATH) == study.protocol()
    closure = study.source_files(root)
    assert study.COMPANION_SCRIPT in closure and study.COMPANION_PROTOCOL in closure and study.R81 + 'replay-details.json.gz' in closure
    for relative in closure:
        if relative.endswith('.py'): compile((root / relative).read_text(), relative, 'exec')
    draft = build('0' * 40, study.sha(root / 'scripts/diagnose_current_proposals_r82.py'))
    code = [item for item in draft['cells'] if item['cell_type'] == 'code']
    assert len(code) == 4 and all(item['execution_count'] is None and not item['outputs'] for item in code)
    rejects(lambda: build('main', '0' * 64))
    checks['immutable_inherited_sources_companion_closure_and_four_cells'] = {'status': 'passed', 'files': len(closure), 'draft_pin': 'Syntax-only placeholder; not a published or executed notebook.'}
    return {'schema': 'current-proposals-r82-prepublication-validation-v1', 'status': 'passed', 'checks': checks,
        'source_files_sha256': closure, 'fresh_inference': False, 'model_loaded': False, 'current_companion_selection_executed': False,
        'limits': 'Synthetic stages and cached-control equality were checked. No current decoded proposal pool or new suppression result was measured; actual inference awaits source publication and independent source approval.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.ROOT)
    parser.add_argument('--prepared-work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.root.resolve(), args.prepared_work.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(study.encoded(result))
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']), 'model_loaded': False, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
