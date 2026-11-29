#!/usr/bin/env python3
"""Focused R81 transform and control-adapter checks; never load a checkpoint."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import run_spatial_value_probe_r81 as study
from build_spatial_value_probe_r81_notebook import build


def rejects(function):
    try: function()
    except (RuntimeError, ValueError): return True
    raise AssertionError('Expected rejection')


def validate(root, prepared_work):
    checks = {}
    for color in ((0, 0, 0), (32, 32, 32), (128, 128, 128), (224, 224, 224), (255, 255, 255), (15, 45, 60)):
        original = np.empty((720, 1280, 3), dtype=np.uint8)
        original[:] = color
        before = original.copy()
        identity, receipt = study.transform(original, 'identity')
        assert np.array_equal(identity, original) and identity.flags.c_contiguous and not np.shares_memory(identity, original)
        assert receipt['decoded_bgr_sha256'] == receipt['transformed_bgr_sha256'] and receipt['changed_pixels'] == 0
        global_array, global_receipt = study.transform(original, 'global_curve')
        local_array, local_receipt = study.transform(original, 'local_curve')
        expected = np.rint(np.asarray(color, dtype=np.float64) * (1. + .5 * (1. - max(color) / 255.))).astype(np.uint8)
        assert np.all(global_array == expected) and np.all(original <= local_array) and np.all(local_array <= global_array)
        if max(color) <= 63: assert np.array_equal(global_array, local_array) and local_receipt['mask']['one_fraction'] == 1.
        if max(color) >= 192: assert np.array_equal(local_array, original) and local_receipt['mask']['zero_fraction'] == 1.
        if max(color) in (0, 255): assert np.array_equal(global_array, original)
        if color == (128, 128, 128): assert original[0, 0, 0] < local_array[0, 0, 0] < global_array[0, 0, 0]
        assert all(row['common_gain_crossproduct_max_abs_error'] < 1e-14 and row['maximum_channel_increment'] <= 32 for row in (global_receipt, local_receipt))
        assert np.array_equal(original, before)
    rejects(lambda: study.transform(original.astype(np.float32), 'identity'))
    rejects(lambda: study.transform(original[:10], 'identity'))
    rejects(lambda: study.transform(original, 'gamma'))
    checks['black_dark_mid_bright_white_color_endpoints_common_gain_and_no_mutation'] = 'passed'
    ramp = np.tile(np.repeat(np.arange(256, dtype=np.uint8), 5)[None, :, None], (720, 1, 3))
    global_array, _ = study.transform(ramp, 'global_curve')
    local_array, local_receipt = study.transform(ramp, 'local_curve')
    assert np.all(np.diff(global_array[0, :, 0].astype(np.int16)) >= 0)
    assert np.all(ramp <= local_array) and np.all(local_array <= global_array)
    assert 0. < local_receipt['mask']['zero_fraction'] < 1. and 0. < local_receipt['mask']['one_fraction'] < 1.
    reflected = np.ascontiguousarray(local_array[:, ::-1])
    assert reflected.flags.c_contiguous and study.digest(reflected.tobytes()) == local_receipt['reflected_bgr_sha256']
    checks['nonuniform_transition_global_monotonicity_local_bound_and_reflected_raster'] = 'passed'
    assert study.read(root / study.PROTOCOL_PATH) == study.protocol()
    closure = study.source_files(root)
    for relative in closure:
        if relative.endswith('.py'): compile((root / relative).read_text(), relative, 'exec')
    draft = build('0' * 40, study.sha(root / 'scripts/run_spatial_value_probe_r81.py'))
    code = [item for item in draft['cells'] if item['cell_type'] == 'code']
    assert len(code) == 4 and all(item['execution_count'] is None and not item['outputs'] for item in code)
    rejects(lambda: build('main', '0' * 64))
    checks['frozen_protocol_all_inherited_source_hashes_and_four_unexecuted_cells'] = {'status': 'passed', 'files': len(closure), 'draft_pin': 'Syntactic placeholder for this check only; never published or executed.'}
    inputs = study.prior.load_inputs(study.prior.prepared_inputs(prepared_work))
    checks['original_input_hashes_and_all_archived_scores_replayed'] = 'passed'
    photos = {}
    for row in inputs['images']:
        original = cv2.imread(str(study.checked(prepared_work / 'images' / (row['id'] + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
        assert original.shape == (720, 1280, 3)
        before = original.copy()
        identity, identity_receipt = study.transform(original, 'identity')
        global_array, global_receipt = study.transform(original, 'global_curve')
        local_array, local_receipt = study.transform(original, 'local_curve')
        assert np.array_equal(identity, original) and np.array_equal(original, before)
        assert np.all(original <= local_array) and np.all(local_array <= global_array)
        assert global_receipt['maximum_channel_increment'] <= 32 and local_receipt['maximum_channel_increment'] <= 32
        assert global_receipt['common_gain_crossproduct_max_abs_error'] < 1e-14 and local_receipt['common_gain_crossproduct_max_abs_error'] < 1e-14
        photos[row['id']] = {receipt['treatment']: {'pixel_sha256': receipt['transformed_bgr_sha256'], 'mask_sha256': receipt['float64_little_endian_sha256']['mask'], 'changed_pixels': receipt['changed_pixels'], 'maximum_channel_increment': receipt['maximum_channel_increment']} for receipt in (identity_receipt, global_receipt, local_receipt)}
    checks['all_twenty_verified_photos_range_endpoints_gain_and_geometry'] = {'status': 'passed', 'photographs': len(photos), 'pixel_receipts': photos}
    historical_protocol, historical_gains = deepcopy(study.prior.protocol()), study.prior.GAINS
    native = {key: {treatment: expected for treatment in study.TREATMENTS} for key, expected in inputs['expected'].items()}
    gates, measurements, details = study.analyze(inputs, native)
    assert all(row['passed'] and row['exact_json_equal'] for row in gates.values()) and len(measurements) == len(details) == 4
    for key, measurement in measurements.items():
        assert measurement['baseline_arm'] == 'identity' and details[key]['native-predictions']['identity'] == inputs['expected'][key]
        for reference, arms in measurement['references'].items():
            assert set(arms) == set(study.TREATMENTS) and arms['identity'] == arms['global_curve'] == arms['local_curve']
            assert all(not change['gained'] and not change['lost'] for outputs in measurement['detection_changes'][reference].values() for change in outputs.values())
            assert all(not change['gained'] and not change['lost'] for outputs in measurement['paired_changes'][reference].values() for tolerances in outputs.values() for change in tolerances.values())
    assert study.prior.protocol() == historical_protocol and study.prior.GAINS == historical_gains
    checks['same_prediction_three_treatment_adapter_replay_without_historical_mutation'] = 'passed; synthetic replay only, not treatment inference'
    blocked = {key: {'identity': deepcopy(expected)} for key, expected in inputs['expected'].items()}
    first = next(iter(blocked))
    image_id = next(identity for identity, rows in blocked[first]['identity']['original'].items() if rows)
    blocked[first]['identity']['original'][image_id][0]['confidence'] += .00002
    gates, measurements, details = study.analyze(inputs, blocked)
    assert not all(row['passed'] for row in gates.values()) and measurements == details == {}
    blocked[first]['global_curve'] = blocked[first]['identity']
    rejects(lambda: study.analyze(inputs, blocked))
    controls, all_calls = study.expected_calls(inputs, False), study.expected_calls(inputs, True)
    assert len(controls) == 160 and len(all_calls) == len(set(map(tuple, all_calls))) == 480
    assert all_calls[:160] == controls and all(row[1] == 'identity' for row in controls) and all(row[1] != 'identity' for row in all_calls[160:])
    checks['failed_control_produces_no_measurement_and_rejects_treatment_predictions'] = 'passed'
    return {'schema': 'spatial-value-probe-r81-prepublication-validation-v1', 'status': 'passed', 'checks': checks,
        'source_files_sha256': closure, 'fresh_inference': False, 'training': False,
        'limits': 'No checkpoint was loaded. Transform checks and archived-prediction replay do not measure model response to the new treatments. The actual four notebook cells remain unexecuted until the source is published.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.ROOT)
    parser.add_argument('--prepared-work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.root.resolve(), args.prepared_work.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(study.encoded(result))
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']), 'fresh_inference': False, 'path': str(args.output)}))


if __name__ == '__main__':
    main()
