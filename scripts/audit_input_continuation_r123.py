#!/usr/bin/env python3
"""Compare same-arm uninterrupted/restored input traces; never certify model state."""
from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

from audit_training_trace_pair_r122 import require, sha, validate_rows


def unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError('Nonfinite JSON constant: ' + value)


def read_trace(path, batches_per_epoch):
    carrier = path.read_bytes()
    payload = gzip.decompress(carrier) if path.suffix == '.gz' else carrier
    rows = [json.loads(line, object_pairs_hook=unique_object, parse_constant=invalid_constant)
            for line in payload.decode('utf-8').splitlines() if line.strip()]
    validate_rows(rows, batches_per_epoch)
    return rows, {'file_name': path.name, 'carrier_bytes': len(carrier),
                  'carrier_sha256': sha(carrier), 'trace_payload_bytes': len(payload),
                  'trace_payload_sha256': sha(payload), 'rows': len(rows)}


def compare_same_arm(continuous, resumed, batches_per_epoch, restart_after_epoch):
    require(type(batches_per_epoch) is int and batches_per_epoch > 0, 'Invalid batch budget')
    require(type(restart_after_epoch) is int and restart_after_epoch > 0, 'Invalid restart boundary')
    for rows in (continuous, resumed):
        validate_rows(rows, batches_per_epoch)
    require(len(continuous) == len(resumed), 'Trace lengths differ; no truncated comparison')
    boundary = restart_after_epoch * batches_per_epoch
    require(len(continuous) > boundary and len(continuous) % batches_per_epoch == 0,
            'Require complete epochs on both sides of the declared boundary')
    counts = {name: 0 for name in ('image_order', 'image_shape_or_dtype', 'image_bytes',
                                  'supervision', 'combined_tensor')}
    differences = []
    for a, b in zip(continuous, resumed):
        categories = []
        if a['image_ids'] != b['image_ids']:
            categories.append('image_order')
        x, y = a['image_tensor'], b['image_tensor']
        if (x['shape'], x['dtype']) != (y['shape'], y['dtype']):
            categories.append('image_shape_or_dtype')
        if x['sha256'] != y['sha256']:
            categories.append('image_bytes')
        if a['labels_by_image'] != b['labels_by_image']:
            categories.append('supervision')
        if a['consumed_tensor_sha256'] != b['consumed_tensor_sha256']:
            categories.append('combined_tensor')
        for category in categories:
            counts[category] += 1
        if categories:
            differences.append({'batch_index_zero_based': a['batch_index'],
                'epoch_one_based': a['epoch'], 'categories': categories,
                'region': 'before_boundary' if a['batch_index'] < boundary else 'after_boundary',
                'continuous_image_ids': a['image_ids'], 'resumed_image_ids': b['image_ids'],
                'changed_label_image_ids': sorted(k for k in set(a['labels_by_image']) |
                    set(b['labels_by_image']) if a['labels_by_image'].get(k) != b['labels_by_image'].get(k))})
    prefix_differences = sum(x['region'] == 'before_boundary' for x in differences)
    return {'schema': 'same-arm-input-continuation-r123-v1',
        'input_equality': 'failed' if differences else 'passed_for_supplied_descriptors',
        'comparison': 'same arm, same labels, uninterrupted versus restored',
        'allowed_label_change_images': [], 'batches_per_trace': len(continuous),
        'declared_restart_after_epoch': restart_after_epoch,
        'declared_first_batch_after_restart_zero_based': boundary,
        'pre_boundary_differing_batches': prefix_differences,
        'post_boundary_differing_batches': len(differences) - prefix_differences,
        'counts': counts, 'first_difference': differences[0] if differences else None,
        'all_differences': differences,
        'training_state_continuity_certified': False,
        'source_runtime_and_label_release_authenticated': False,
        'limits': ['Producer-recorded input descriptors only; no pixel arrays or model execution.',
                  'The restart boundary is supplied by the caller, not inferred from these traces.',
                  'All labels must agree, including new_000041 and new_000114.',
                  'A matching input trace does not prove model, optimizer, pending-gradient or RNG-state continuity.',
                  'A difference is not automatically caused by restoration; source, runtime and chronology need separate verification.']}


def self_test():
    d = {'dtype': 'torch.float32', 'shape': [1, 1], 'sha256': '0' * 64}
    row = {'batch_index': 0, 'epoch': 1, 'image_ids': ['new_000041'],
           'image_tensor': {**d, 'shape': [1, 3, 16, 16]},
           'labels_by_image': {'new_000041': {k: copy.deepcopy(d) for k in ('cls', 'bboxes', 'keypoints')}},
           'consumed_tensor_sha256': '0' * 64}
    rows = [copy.deepcopy(row), {**copy.deepcopy(row), 'batch_index': 1, 'epoch': 2}]
    cases = []
    result = compare_same_arm(rows, rows, 1, 1)
    require(result['input_equality'] == 'passed_for_supplied_descriptors' and
            not result['training_state_continuity_certified'], 'Matching input is not complete continuity')
    cases.append('matching input does not certify training state')
    changed = copy.deepcopy(rows)
    changed[1]['labels_by_image']['new_000041']['bboxes']['sha256'] = '1' * 64
    require(compare_same_arm(rows, changed, 1, 1)['counts']['supervision'] == 1,
            'Treatment-image exception must not leak into same-arm comparison')
    cases.append('previously amended image receives no supervision exception')
    changed = copy.deepcopy(rows)
    changed[1]['image_tensor']['sha256'] = '1' * 64
    require(compare_same_arm(rows, changed, 1, 1)['post_boundary_differing_batches'] == 1,
            'Post-boundary image difference not detected')
    cases.append('post-boundary image difference located')
    changed = copy.deepcopy(rows)
    changed[0]['consumed_tensor_sha256'] = '1' * 64
    require(compare_same_arm(rows, changed, 1, 1)['pre_boundary_differing_batches'] == 1,
            'Pre-boundary control mismatch must remain visible')
    cases.append('pre-boundary control difference retained')
    for label, operation in [
        ('unequal lengths rejected', lambda: compare_same_arm(rows, rows[:1], 1, 1)),
        ('missing post-boundary epoch rejected', lambda: compare_same_arm(rows[:1], rows[:1], 1, 1)),
        ('duplicate JSON keys rejected', lambda: json.loads('{"a":1,"a":2}', object_pairs_hook=unique_object)),
        ('nonfinite JSON rejected', lambda: json.loads('{"a":NaN}', parse_constant=invalid_constant)),
    ]:
        try:
            operation()
        except ValueError:
            cases.append(label)
        else:
            raise AssertionError(label)
    return {'status': 'passed', 'cases': cases, 'synthetic_only': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuous-trace', type=Path)
    parser.add_argument('--resumed-trace', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batches-per-epoch', type=int, default=36)
    parser.add_argument('--expected-epochs', type=int, default=2)
    parser.add_argument('--restart-after-epoch', type=int, default=1)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        if not args.continuous_trace and not args.resumed_trace:
            return
    require(args.continuous_trace and args.resumed_trace and args.output,
            'Both traces and a fresh output path are required')
    require(args.batches_per_epoch > 0 and args.expected_epochs > args.restart_after_epoch > 0,
            'Invalid declared epoch/batch budget')
    require(not args.output.exists(), 'Output exists; choose a fresh filename')
    inputs = {name: read_trace(path, args.batches_per_epoch) for name, path in
              (('continuous', args.continuous_trace), ('resumed', args.resumed_trace))}
    require(all(len(item[0]) == args.expected_epochs * args.batches_per_epoch for item in inputs.values()),
            'Trace length differs from the declared complete budget')
    report = compare_same_arm(inputs['continuous'][0], inputs['resumed'][0],
                              args.batches_per_epoch, args.restart_after_epoch)
    report['inputs'] = {name: item[1] for name, item in inputs.items()}
    report['source_sha256'] = {p.name: sha(p.read_bytes()) for p in
        (Path(__file__), Path(__file__).with_name('audit_training_trace_pair_r122.py'))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    print(json.dumps({'output': str(args.output), 'input_equality': report['input_equality'],
                      'training_state_continuity_certified': False, 'counts': report['counts']}))


if __name__ == '__main__':
    main()
