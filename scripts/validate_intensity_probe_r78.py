#!/usr/bin/env python3
"""Focused CPU validation of R78 transforms, input identities and archived replay."""
import argparse
from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import run_intensity_probe_r78 as study
from build_intensity_probe_r78_notebook import build


def rejects(function):
    try:
        function()
    except (RuntimeError, ValueError):
        return True
    raise AssertionError('Expected rejection')


def local_payload(root, r76=None, r77=None):
    """Read preserved evidence; git-show supplies only the small original manifests."""
    folders = {'r76': r76 or root / 'docs/thesis/evidence/branch-schedule-r76-return',
               'r77': r77 or root / 'docs/thesis/evidence/branch-schedule-r77-return'}
    payload = {}
    for name, folder in folders.items():
        for member in study.RETURNS[name]['members']:
            payload[name + '/' + member] = (folder / member).read_bytes()
        manifest = folder / 'return-manifest.json'
        payload[name + '/return-manifest.json'] = manifest.read_bytes() if manifest.exists() else subprocess.check_output(['git', 'show', study.RETURNS[name]['commit'] + ':' + study.RETURNS[name]['path'] + '/return-manifest.json'], cwd=root)
    payload['r73-manifest.json'] = (root / study.R73 / 'manifest.json').read_bytes()
    descriptors = study.reference_descriptors(json.loads(payload['r76/plan.json']), json.loads(payload['r73-manifest.json']))
    for values in descriptors.values():
        for row in values.values(): payload['reference-files/' + row['path']] = (root / row['path']).read_bytes()
    return payload


def validate(root, r76=None, r77=None):
    checks = {}
    image = np.array([[[0, 1, 127], [128, 212, 213], [254, 255, 10]]], dtype=np.uint8)
    before = image.copy()
    identity, receipt = study.transform(image, '1.0')
    assert np.array_equal(identity, image) and not np.shares_memory(identity, image)
    assert receipt['decoded_bgr_sha256'] == receipt['transformed_bgr_sha256'] and receipt['clipped_any_pixel_fraction'] == 0.
    dark, _ = study.transform(image, '0.8')
    bright, clipping = study.transform(image, '1.2')
    assert dark.tolist() == [[[0, 1, 102], [102, 170, 170], [203, 204, 8]]]
    assert bright.tolist() == [[[0, 1, 152], [154, 254, 255], [255, 255, 12]]]
    assert clipping['clipped_high_channel_fraction'] == 3/9 and clipping['clipped_any_pixel_fraction'] == 2/3
    assert np.array_equal(image, before)
    for gain in study.GAINS:
        a, _ = study.transform(np.ascontiguousarray(image[:, ::-1]), gain)
        b, _ = study.transform(image, gain)
        assert np.array_equal(a, b[:, ::-1])
    rejects(lambda: study.transform(image.astype(np.float32), '1.0'))
    rejects(lambda: study.transform(image, '1.1'))
    checks['identity_rounding_clipping_reflection_and_immutability'] = 'passed'
    assert study.read(root / study.PROTOCOL_PATH) == study.protocol()
    closure = study.source_files(root)
    for required in ('scripts/run_training_label_comparison_r61.py', 'scripts/run_corner_average_r58.py', 'scripts/pose_scoring.py', 'scripts/predict_pose_folder.py', 'scripts/run_flip_inference_r56.py'):
        assert required in closure
    for relative in closure:
        if relative.endswith('.py'): compile((root / relative).read_text(), relative, 'exec')
    draft = build('0' * 40, study.sha(root / 'scripts/run_intensity_probe_r78.py'))
    code = [c for c in draft['cells'] if c['cell_type'] == 'code']
    assert len(code) == 4 and all(c['execution_count'] is None and not c['outputs'] for c in code)
    rejects(lambda: build('main', '0' * 64))
    checks['source_closure_and_four_unexecuted_cells'] = {'status': 'passed', 'files': len(closure), 'draft_pin': 'syntactic placeholder used only in this test; not published'}
    payload = local_payload(root, r76, r77)
    inputs = study.load_inputs(payload)
    checks['four_checkpoint_metadata_and_archived_score_replay'] = 'passed'
    bad = deepcopy(json.loads(payload['r77/return-manifest.json']))
    bad['models']['constant_many']['model_sha256'] = '0' * 64
    rejects(lambda: study.validate_manifest('r77', bad))
    bad_payload = dict(payload)
    bad_payload['r77/native-predictions.json.gz'] += b'changed'
    rejects(lambda: study.load_inputs(bad_payload))
    checks['checkpoint_and_cached_prediction_corruption_rejected'] = 'passed'
    for key, expected in inputs['expected'].items():
        assert study.baseline_gate(inputs['references'], expected, expected)['passed']
    key, expected = next(iter(inputs['expected'].items()))
    changed = deepcopy(expected)
    image_id = next(i for i, rows in changed['original'].items() if rows)
    changed['original'][image_id][0]['confidence'] += .00002
    assert not study.baseline_gate(inputs['references'], expected, changed)['passed']
    changed = deepcopy(expected)
    changed['original'][image_id].pop()
    assert not study.baseline_gate(inputs['references'], expected, changed)['passed']
    gold = {'class_id': 0, 'bbox_xyxy': [0., 0., 40., 20.], 'keypoints': [[10., 10., 2], [30., 10., 2]]}
    prediction = {'class_id': 0, 'bbox_xyxy': [0., 0., 40., 20.], 'confidence': .9, 'keypoints': [[15., 10., .9], [30., 10., .9]]}
    from run_flip_inference_r56 import inverse_horizontal_predictions
    synthetic = {'original': {'threshold': [prediction]}, 'reflected': {'threshold': inverse_horizontal_predictions([prediction])}}
    crossing = deepcopy(synthetic)
    crossing['original']['threshold'][0]['keypoints'][0][0] += .02
    assert not study.baseline_gate({'test': {'threshold': [gold]}}, synthetic, crossing)['passed']
    masked = deepcopy(synthetic)
    masked['original']['threshold'][0]['keypoints'] = [[16., 10., .9], [34.99, 10., .9]]
    masked['reflected']['threshold'] = inverse_horizontal_predictions(masked['original']['threshold'])
    crossing = deepcopy(masked)
    crossing['original']['threshold'][0]['keypoints'][1][0] = 35.01
    gate = study.baseline_gate({'test': {'threshold': [gold]}}, masked, crossing)
    assert not gate['passed'] and any('individual_endpoint_within5' in reason for reason in gate['failures'])
    blocked = {key: {'1.0': value} for key, value in inputs['expected'].items()}
    blocked[next(iter(blocked))]['1.0'] = changed
    gates, measurements, details = study.analyze(inputs, blocked)
    assert not all(g['passed'] for g in gates.values()) and measurements == details == {}
    blocked[next(iter(blocked))]['0.8'] = changed
    rejects(lambda: study.analyze(inputs, blocked))
    checks['identity_score_count_threshold_crossing_and_blocked_treatment_rejection'] = 'passed'
    native = {key: {gain: values for gain in study.GAINS} for key, values in inputs['expected'].items()}
    gates, measurements, details = study.analyze(inputs, native)
    assert all(r['passed'] for r in gates.values()) and len(measurements) == len(details) == 4
    for result in measurements.values():
        for changes in result['detection_changes'].values():
            assert all(not change['gained'] and not change['lost'] for outputs in changes.values() for change in outputs.values())
    checks['same_prediction_three_gain_replay_control'] = 'passed (synthetic replay only; not model inference)'
    return {'schema': 'intensity-probe-r78-prepublication-validation-v1', 'status': 'passed', 'checks': checks,
        'source_files_sha256': closure, 'torch_available': importlib.util.find_spec('torch') is not None,
        'fresh_inference': False, 'training': False, 'limits': 'No checkpoint was loaded and no brightness sensitivity result was measured. GPU inference remains unexecuted.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=study.ROOT)
    p.add_argument('--r76-evidence', type=Path)
    p.add_argument('--r77-evidence', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = validate(args.root.resolve(), args.r76_evidence, args.r77_evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(study.encoded(result))
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']), 'fresh_inference': False, 'path': str(args.output)}))


if __name__ == '__main__':
    main()
