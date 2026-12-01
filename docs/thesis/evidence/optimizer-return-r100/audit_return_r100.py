#!/usr/bin/env python3
"""Audit R98's returned files and replay saved outputs; never load a model."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True

SOURCE = 'c8046572228878e283380a2a0467898769ea1cf9'
DRIVER = '27fea58c8a5842a7f77e7f58ebe1237b95f00ae6b02fbe874c5576568ea29593'
ROLES = ('reference', 'candidate')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--return-root', type=Path, required=True)
    parser.add_argument('--source-repository', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.return_root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inventory = read(root / 'inventory.json')
    for name, item in inventory.items():
        path = root / name
        assert path.is_file() and path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], name
    assert {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()} == set(inventory) | {'inventory.json'}
    stage, plan = read(root / 'staging.json'), read(root / 'observer-plan.json')
    assert stage['source'] == plan['source'] == SOURCE
    assert sha(root / 'source/scripts/run_optimizer_observer_r98.py') == DRIVER
    tree = subprocess.check_output(['git', '-C', str(args.source_repository), 'ls-tree', '-r', SOURCE, '--', 'scripts'], text=True)
    objects = {row.split('\t', 1)[1]: row.split('\t', 1)[0].split() for row in tree.splitlines()}
    bound_source_objects = {}
    for name, expected in plan['source_files_sha256'].items():
        assert sha(root / 'source' / name) == expected, name
        value = (root / 'source' / name).read_bytes()
        mode, kind, git_sha = objects[name]
        assert mode in ('100644', '100755') and kind == 'blob'
        assert hashlib.sha1(b'blob ' + str(len(value)).encode() + b'\0' + value).hexdigest() == git_sha, name
        bound_source_objects[name] = git_sha
    assert plan['inherited_staging_sha256'] == sha(root / 'staging.json')
    for name, expected in stage['provenance_sha256'].items():
        assert sha(root / 'inputs' / name) == expected, name
    for role, entries in stage['roles'].items():
        for row in entries:
            assert sha(root / 'datasets' / role / row['label']) == row['label_sha256']

    receipts = {role: read(root / role / 'receipt.json') for role in ROLES}
    for role, receipt in receipts.items():
        assert receipt == read(root / role / 'progress.json')
        assert receipt['source'] == SOURCE and receipt['status'] == 'complete'
        assert receipt['epochs'] == list(range(1, 31))
        assert [receipt[k] for k in ('batches', 'images', 'steps')] == [1080, 4260, 80]
        assert receipt['observer_plan_sha256'] == sha(root / 'observer-plan.json')
        assert receipt['staging_sha256'] == sha(root / 'staging.json')
        assert receipt['cpu_passivity_sha256'] == sha(root / 'cpu-passivity.json')
        assert receipt['optimizer_batch_indices'] == stage['budgets'][role]['optimizer_batch_indices']
        assert receipt['one2one_background_controller']['focal_beta'] == 2
        assert receipt['one2one_background_controller']['one2one_background_focal_beta'] == (2 if role == 'reference' else 1)
        obs = receipt['optimizer_observer']
        assert obs['completed_native_boundaries'] == 80 and obs['unscoped_optimizer_invocations'] == 0 and not obs['failures']
        assert obs['selected_capture_indices'] == [5, 40, 80]
        assert [b['global_batch_index'] for b in obs['pending_unstepped_batches']] == list(range(1071, 1080))
        for name, expected in receipt['observer_artifacts'].items():
            assert sha(root / role / name) == expected
        check = read(out / (role + '-independent-arithmetic.json'))
        assert check['status'] == 'passed' and check['capture_count'] == check['passed_capture_count'] == 3 and not check['failures']
        assert check['verification_script_sha256'] == sha(root / 'source/scripts/verify_optimizer_observer_r98.py')
        assert check['new_model_forwards'] == check['new_autograd_calls'] == check['native_optimizer_calls'] == 0
    a, b = [receipts[role] for role in ROLES]
    assert a['runtime'] == b['runtime'] and a['initial_state_sha256'] == b['initial_state_sha256']
    ea, eb = [r['one2one_background_controller']['epochs'] for r in (a, b)]
    assert [e['observed_image_ids'] for e in ea] == [e['observed_image_ids'] for e in eb]
    assert [[x['consumed_tensor_sha256'] for x in e['batches']] for e in ea] == [[x['consumed_tensor_sha256'] for x in e['batches']] for e in eb]
    assert sum(len(e['batches']) for e in ea) == 1080
    cpu = read(root / 'cpu-passivity.json')
    assert cpu['status'] == 'passed'
    for role in ROLES:
        off, on = [read(root / 'cpu-guard' / (role + suffix) / 'receipt.json') for suffix in ('-off', '-on')]
        for key in ('runtime', 'initial_state_sha256', 'losses', 'optimizer_trace', 'final_live_state', 'network_head_calls', 'model_invocations', 'one2one_background_controller'):
            assert off[key] == on[key], (role, key)
    trial = read(root / 'resource-trial/receipt.json')
    assert trial['status'] == 'trial-complete' and [trial[k] for k in ('batches', 'images', 'steps')] == [6, 24, 5]

    summary = read(root / 'evaluation/summary.json')
    assert summary['source'] == SOURCE and summary['staging_sha256'] == sha(root / 'staging.json')
    assert summary['actual_forward_calls'] == 40 and summary['runtime'] == a['runtime']
    assert summary['model_sha256'] == {role: receipts[role]['artifacts']['fit/weights/last.pt'] for role in ROLES}
    for name, expected in summary['evidence_sha256'].items():
        assert sha(root / 'evaluation' / name) == expected
    for state in summary['states'].values():
        assert state['before_sha256'] == state['after_sha256'] and state['image_forwards'] == 20
        assert state['warmup_forwards'] == state['optimizer_updates'] == state['model_backwards'] == 0

    sys.path.insert(0, str(root / 'source/scripts'))
    import run_one2one_background_r95 as scorer
    from evaluate_pose import parse_pose_labels
    from run_current_heads_r75 import mapped_records
    refs = {}
    for ref, item in stage['references'].items():
        assert sha(root / 'references' / ref / 'manifest.json') == item['manifest_sha256']
        refs[ref] = {}
        for identity, label in item['labels'].items():
            p = root / 'references' / ref / 'labels' / (identity + '.txt')
            assert sha(p) == label['sha256']
            refs[ref][identity] = parse_pose_labels(p.read_text(), 1280, 720, identity)
    assert sha(root / 'protocols' / scorer.PROTECTION_PATH) == stage['protection_identities_sha256']
    native = json.loads(gzip.decompress((root / 'evaluation/native-predictions.json.gz').read_bytes()))
    original_read = scorer.read_refs
    try:
        scorer.read_refs = lambda *_args, **_kwargs: refs
        measurement, details = scorer.score_outputs(root / 'protocols', native['predictions'], native['anchor_ids'])
    finally:
        scorer.read_refs = original_read
    assert measurement == summary['measurement']
    assert details == json.loads(gzip.decompress((root / 'evaluation/details.json.gz').read_bytes()))
    traces = read(root / 'evaluation/traces.json')
    assert len(traces) == 80
    input_hashes = {}
    missed_stages = []
    with np.load(root / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as raw:
        assert len(raw.files) == 400
        for trace in traces:
            role, head, image, prefix = [trace[k] for k in ('role', 'head', 'image_id', 'array_prefix')]
            decoded, stage_input, pool = [raw[prefix + '/' + k] for k in ('decoded', 'stage_input', 'pool_anchor_ids')]
            assert decoded.shape == (1, 11, 19320) and np.isfinite(decoded).all()
            assert hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256']
            if head == 'one2one':
                rebuilt = np.concatenate([decoded[0, :4, :][:, pool].T, decoded[0, 4, pool, None], np.zeros((300, 1), dtype=np.float32), decoded[0, 5:, :][:, pool].T], axis=1)
                assert np.array_equal(rebuilt, stage_input[0]) and len(set(pool.tolist())) == 300
                assert decoded[0, 4, pool].min() >= np.delete(decoded[0, 4], pool).max()
                keep = stage_input[0, :, 4] > .25
                assert np.array_equal(stage_input[0, keep], raw[prefix + '/preclip_rows'])
                assert np.array_equal(pool[keep], raw[prefix + '/selected_anchor_ids'])
                boxes = decoded[0, :4, :].T.copy()
                boxes[:, [1, 3]] -= np.float32(8)
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
                boxes = boxes.astype(np.float64)
                scores = decoded[0, 4, :]
                final = np.asarray(details['final_anchor_ids'][role][head][image], dtype=np.int64)
                for case in details['references']['r73'][role][head]['cases']:
                    if case['image'] != image or case['detected']:
                        continue
                    target = refs['r73'][image][case['reference_index']]
                    gold = np.asarray(target['bbox_xyxy'], dtype=np.float64)
                    area = np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)
                    ga = (gold[2] - gold[0]) * (gold[3] - gold[1])
                    intersection = np.maximum(np.minimum(boxes[:, 2], gold[2]) - np.maximum(boxes[:, 0], gold[0]), 0) * np.maximum(np.minimum(boxes[:, 3], gold[3]) - np.maximum(boxes[:, 1], gold[1]), 0)
                    scale = np.maximum(area, ga)
                    iou = (intersection / scale) / (area / scale + ga / scale - intersection / scale)
                    eligible = np.flatnonzero(iou >= .5)
                    eligible_raw_gate = eligible[scores[eligible] > .25]
                    eligible_pool = pool[iou[pool] >= .5]
                    eligible_gate = eligible_pool[scores[eligible_pool] > .25]
                    eligible_final = final[iou[final] >= .5]
                    reason = ('geometry' if not len(eligible) else 'top300' if not len(eligible_pool) else
                              'score_gate' if not len(eligible_gate) else 'suppression' if not len(eligible_final) else 'matching_competition')
                    best_anchor = int(eligible_pool[np.argmax(scores[eligible_pool])]) if len(eligible_pool) else None
                    missed_stages.append({'role': role, 'reference_id': case['reference_id'], 'reason': reason,
                        'known_corners': sum(p[2] == 2 for p in target['keypoints']), 'reference_box_xyxy': gold.tolist(),
                        'all_eligible_boxes': len(eligible), 'top300_eligible_boxes': len(eligible_pool),
                        'all_eligible_above_gate_boxes': len(eligible_raw_gate),
                        'best_eligible_raw_score': float(scores[eligible].max()) if len(eligible) else None,
                        'minimum_top300_score': float(scores[pool].min()),
                        'above_gate_eligible_boxes': len(eligible_gate), 'final_eligible_boxes': len(eligible_final),
                        'best_raw_box_iou': float(iou.max()), 'best_eligible_pool_anchor': best_anchor,
                        'best_eligible_pool_score': float(scores[best_anchor]) if best_anchor is not None else None,
                        'best_eligible_pool_iou': float(iou[best_anchor]) if best_anchor is not None else None,
                        'best_eligible_pool_box': boxes[best_anchor].tolist() if best_anchor is not None else None})
            else:
                assert np.array_equal(stage_input, decoded) and np.array_equal(pool, np.arange(19320))
            rows = raw[prefix + '/preclip_rows']
            assert mapped_records(rows) == native['predictions'][role][head][image]
            assert raw[prefix + '/selected_anchor_ids'].tolist() == native['anchor_ids'][role][head][image]
            input_hashes.setdefault(image, set()).add(trace['input_tensor_sha256'])
    assert len(input_hashes) == 20 and all(len(v) == 1 for v in input_hashes.values())

    projections, selected = [], {}
    for role in ROLES:
        ledger = read(root / role / 'observer/ledger.json')
        assert len(ledger) == 80
        assert [r['contributing_batches'][-1]['global_batch_index'] for r in ledger] == receipts[role]['optimizer_batch_indices']
        assert sum(r['contributing_batch_count'] for r in ledger) + 9 == 1080
        captures = [r for r in ledger if r['capture_selected']]
        assert [r['native_boundary_index'] for r in captures] == [5, 40, 80]
        assert [r['contributing_batches'][-1]['global_batch_index'] for r in captures] == [5, 430, 1070]
        selected[role] = [r['finite_probe']['preselected_targets'] for r in captures]
        for record in captures:
            assert record == read(root / role / 'observer' / ('update-%03d' % record['native_boundary_index']) / 'record.json')
            for p in record['classifier_projections']:
                row = {'role': role, 'update': record['native_boundary_index'], **p['identity'],
                    'anchor': p['metadata']['fixed_anchor'], 'score': p['metadata']['pre_step_probability'],
                    'quality_target': p['metadata']['native_target_q'],
                    'foreground_dloss_dlogit': p['metadata']['foreground_qfl_beta2_unscaled_dloss_dlogit'],
                    'negative_accumulated_gradient_projection': p['jacobian_dot_negative_accumulated_gradient_before_clip'],
                    'negative_clipped_gradient_projection': p['jacobian_dot_negative_accumulated_gradient_after_clip'],
                    'actual_update_linear_projection': p['classifier_fixed_feature_first_order_projection'],
                    'recorded_fixed_feature_logit_change': p['finite_held_feature_probe']['logit_change']}
                projections.append(row)
    assert selected['reference'] == selected['candidate']
    sign = lambda x: (x > 0) - (x < 0)
    raising = [p for p in projections if p['foreground_dloss_dlogit'] < 0]
    pairs = list(zip(projections[:9], projections[9:]))
    for x, y in pairs:
        assert (x['update'], x['image_id'], x['batch_target_row']) == (y['update'], y['image_id'], y['batch_target_row'])
    changes = {'observations': len(projections), 'foreground_requests_increase': len(raising),
        'foreground_requests_increase_but_actual_decrease': sum(p['recorded_fixed_feature_logit_change'] < 0 for p in raising),
        'ordinary_downward_actual_upward': sum(p['negative_accumulated_gradient_projection'] < 0 < p['recorded_fixed_feature_logit_change'] for p in projections),
        'ordinary_upward_actual_downward': sum(p['negative_accumulated_gradient_projection'] > 0 > p['recorded_fixed_feature_logit_change'] for p in projections),
        'actual_linear_finite_sign_agreement': sum(sign(p['actual_update_linear_projection']) == sign(p['recorded_fixed_feature_logit_change']) for p in projections),
        'candidate_lower_than_reference_finite_changes': sum(y['recorded_fixed_feature_logit_change'] < x['recorded_fixed_feature_logit_change'] for x, y in pairs),
        'candidate_higher_than_reference_finite_changes': sum(y['recorded_fixed_feature_logit_change'] > x['recorded_fixed_feature_logit_change'] for x, y in pairs)}
    compact = {'schema': 'optimizer-return-audit-r100-v1', 'status': 'passed', 'return_commit': '7cff91176c761a871b3221ce5bd8f9057505a14a',
        'source_commit': SOURCE, 'inventory_files_verified': len(inventory), 'source_files_verified': len(plan['source_files_sha256']),
        'source_commit_git_objects_verified': bound_source_objects, 'auditor_sha256': sha(Path(__file__)),
        'paired_consumed_batches_verified': 1080, 'paired_image_presentations_per_arm': 4260,
        'cpu_passivity_rechecked': True, 'resource_trial_status': trial['status'], 'independent_arithmetic_captures_passed': 6,
        'saved_output_rescoring_exact': True, 'one2one_top300_score_gate_coordinate_replay_exact': True,
        'paired_evaluation_images_verified': len(input_hashes),
        'measurement': {key: measurement[key] for key in ('references', 'paired_changes')}, 'protection_outcomes_replay_exact': True,
        'miss_stage_counts': {role: dict(Counter(c['reason'] for c in missed_stages if c['role'] == role)) for role in ROLES},
        'observer_direction_counts': changes, 'observer_selected_observations': projections,
        'complete_front_misses': {role: [c['reference_id'] for c in details['references']['r73'][role]['one2one']['cases'] if c['complete_reference'] and not c['detected']] for role in ROLES},
        'duplicate_owners': {role: details['references']['r73'][role]['one2one']['duplicate_owners'] for role in ROLES},
        'new_model_forwards': 0, 'new_autograd_calls': 0, 'new_training_updates': 0,
        'limits': ['Original native one-to-many NMS was not rerun; cached selected rows and all later output/matching stages were verified.',
            'Independent NumPy arithmetic does not rerun the classifier or prove exact CUDA kernel replay.',
            'Recorded finite probes hold classifier input features fixed; these are not full-model next-forward changes.',
            'The two trained arms have different states; cross-arm projections are not same-state causal interventions.',
            'Training target indices describe augmented batch rows, not guaranteed original-photo reference IDs.',
            'Same twenty development photographs; no independent capture or robot-performance validation.']}
    write(out / 'audit-summary.json', compact)
    write(out / 'observed-update-directions.json', {'counts': changes, 'observations': projections})
    write(out / 'missed-front-stages.json', {'reference': 'r73', 'counts': compact['miss_stage_counts'], 'cases': missed_stages})
    print(json.dumps({'status': compact['status'], 'inventory': len(inventory), 'sources': compact['source_files_verified'],
        'direction_counts': changes, 'complete_front_misses': compact['complete_front_misses'], 'duplicate_owners': compact['duplicate_owners']}, indent=2))


if __name__ == '__main__':
    main()
