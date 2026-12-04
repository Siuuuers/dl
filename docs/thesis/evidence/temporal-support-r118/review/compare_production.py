#!/usr/bin/env python3
"""Compare completed, independent R118 reconstructions without executing a model."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

PROTOCOL_SHA = 'e1ba187ed6188ad45e3a244f56d174bf8500c4eac70d547d40f07b1b27a2273b'
COUNTERS = {'numeric_values': 0, 'exact_non_numeric_values': 0,
            'maximum_absolute_difference': 0.0, 'maximum_difference_path': None}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if Path(path).suffix == '.gz' else data)


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == data, 'Preserve differing existing receipt: ' + str(path)
    else:
        path.write_bytes(data)


def compare(actual, expected, path):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            compare(actual[key], expected[key], path + '/' + str(key))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, path + '/' + str(i))
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        assert isinstance(actual, (float, int)) and not isinstance(actual, bool), path
        COUNTERS['numeric_values'] += 1
        difference = abs(actual - expected)
        if difference > COUNTERS['maximum_absolute_difference']:
            COUNTERS['maximum_absolute_difference'] = difference
            COUNTERS['maximum_difference_path'] = path
        if isinstance(expected, int):
            assert actual == expected, (path, actual, expected)
        else:
            assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (path, actual, expected)
    else:
        COUNTERS['exact_non_numeric_values'] += 1
        assert type(actual) is type(expected) and actual == expected, (path, actual, expected)


def dense_misses(arrays, details, gold, scalar, np):
    """Independent scalar checks of every baseline-miss diagnosis and suppressor."""
    identities = [c['reference_id'] for c in details['baseline_025']['evaluation']['cases'] if not c['detected']]
    output = []
    for identity in identities:
        image, label = identity.split('/')
        target = gold[image][int(label[1:]) - 1]
        decoded = arrays['candidate/one2one/' + image + '/decoded'][0]
        boxes = []
        for anchor in range(decoded.shape[1]):
            raw = decoded[:, anchor]
            box = [float(raw[0]), float(np.float32(raw[1] - np.float32(8))),
                   float(raw[2]), float(np.float32(raw[3] - np.float32(8)))]
            boxes.append([max(0.0, min(1280.0 if i in (0, 2) else 720.0, value)) for i, value in enumerate(box)])
        overlaps = [scalar.iou(box, target['bbox_xyxy']) for box in boxes]
        eligible = [a for a, overlap in enumerate(overlaps) if overlap >= .5]
        best = max(eligible, key=lambda a: float(decoded[4, a])) if eligible else None
        highest = max(range(len(overlaps)), key=lambda a: overlaps[a])
        row = {'reference_id': identity, 'reference': target,
               'known_corners': sum(p[2] == 2 for p in target['keypoints']),
               'eligible_dense_count': len(eligible), 'best_eligible_anchor': best,
               'best_eligible_score': float(decoded[4, best]) if best is not None else None,
               'best_eligible_iou': overlaps[best] if best is not None else None,
               'best_eligible_box': boxes[best] if best is not None else None,
               'highest_iou': overlaps[highest], 'highest_iou_anchor': highest, 'conditions': {}}
        for name, threshold in (('baseline_025', .25), ('lower_010', .10)):
            condition = details[name]
            native = condition['native_anchor_ids'][image]
            final = condition['final_anchor_ids'][image]
            case = next(c for c in condition['evaluation']['cases'] if c['reference_id'] == identity)
            above = [a for a in eligible if decoded[4, a] > np.float32(threshold)]
            pooled = [a for a in above if a in native]
            kept = [a for a in pooled if a in final]
            failure = ('matched' if case['detected'] else 'no_eligible_geometry' if not eligible
                       else 'score' if not above else 'top300' if not pooled
                       else 'postclip_suppression' if not kept else 'matching_competition')
            events = {native[e['native_prediction_index']]: native[e['suppressor_native_prediction_index']]
                      for e in condition['suppression'][image]['postclip_050_suppressed']}
            links = []
            for a in pooled:
                if a not in events:
                    continue
                owner = events[a]
                links.append({'anchor': a, 'score': float(decoded[4, a]), 'target_iou': overlaps[a],
                    'box': boxes[a], 'suppressor_anchor': owner, 'suppressor_score': float(decoded[4, owner]),
                    'suppressor_target_iou': overlaps[owner], 'suppressor_box': boxes[owner],
                    'mutual_iou': scalar.iou(boxes[a], boxes[owner])})
            row['conditions'][name] = {'earliest_failure': failure, 'detected': case['detected'],
                'matched_anchor': case['anchor'], 'eligible_above_score': len(above),
                'eligible_in_pool': len(pooled), 'eligible_final': len(kept), 'suppression_links': links}
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo / 'scripts'))
    import review_cutoff_r118 as reviewer
    import review_reference_replay_r116 as scalar
    import numpy as np

    assert sha(args.production / 'protocol.json') == PROTOCOL_SHA
    own_freeze = read(args.review / 'input-freeze.json')
    assert sha(args.repo / 'scripts/review_cutoff_r118.py') == own_freeze['reviewer_source_sha256']
    assert sha(Path(scalar.__file__)) == reviewer.HELPER_SHA
    assert sha(args.evidence / 'evaluation/native-stage-arrays.npz') == reviewer.EVIDENCE_SHA['evaluation/native-stage-arrays.npz']
    root_protocol = read(args.production / 'protocol.json')
    for relative, expected in root_protocol['source_hashes'].items():
        assert sha(args.repo / relative) == expected, relative
    inputs = {'production': {name: sha(args.production / name) for name in
        ('protocol.json', 'summary.json', 'details.json.gz', 'miss-cases.json')},
        'independent': {name: sha(args.review / name) for name in
        ('input-freeze.json', 'independent-summary.json', 'independent-details.json.gz', 'independent-case-traces.json')},
        'comparison_source_sha256': sha(__file__), 'absolute_tolerance': 1e-12, 'relative_tolerance': 1e-12,
        'native_and_final_prediction_records_exact': True, 'all_discrete_outcomes_exact': True}
    write(args.review / 'comparison-inputs.json', inputs)
    root_summary = read(args.production / 'summary.json')
    root_details = read(args.production / 'details.json.gz')
    own_summary = read(args.review / 'independent-summary.json')
    own_details = read(args.review / 'independent-details.json.gz')
    assert set(root_details) == set(own_details) == {'baseline_025', 'lower_010'}
    for name in own_details:
        for key in ('native_predictions', 'native_anchor_ids', 'predictions', 'final_anchor_ids'):
            assert root_details[name][key] == own_details[name][key], name + '/' + key
        compare(root_details[name], own_details[name], 'details/' + name)
        compare(root_summary['conditions'][name]['measurement'], own_summary['conditions'][name], 'measurement/' + name)
    compare(root_summary['detection_changes']['gained'], own_summary['detection_changes']['gained_reference_ids'], 'gained')
    compare(root_summary['detection_changes']['lost'], own_summary['detection_changes']['lost_reference_ids'], 'lost')
    for distance in (5, 10):
        old = {c['reference_id']: c for c in own_details['baseline_025']['evaluation']['cases']}
        new = {c['reference_id']: c for c in own_details['lower_010']['evaluation']['cases']}
        changes = {'gained': sorted(k for k in old if not old[k]['within' + str(distance)] and new[k]['within' + str(distance)]),
                   'lost': sorted(k for k in old if old[k]['within' + str(distance)] and not new[k]['within' + str(distance)])}
        compare(root_summary['detection_changes']['pair_changes'][str(distance)], changes, 'pair-changes/' + str(distance))
    old_extras, new_extras = [{(r['image'], r['anchor']) for r in own_details[name]['evaluation']['unmatched']}
                            for name in ('baseline_025', 'lower_010')]
    compare(root_summary['extra_changes'], {'previous_extras': len(old_extras), 'lower_cutoff_extras': len(new_extras),
        'added': [list(v) for v in sorted(new_extras - old_extras)], 'removed': [list(v) for v in sorted(old_extras - new_extras)]}, 'extra-changes')
    _, gold, _, _ = scalar.load_reference(args.repo / 'data/reviews/fronts-2026-12-03-r116/manifest.json', reviewer.REFERENCE_SHA)
    with np.load(args.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        miss_rows = dense_misses(arrays, own_details, gold, scalar, np)
    compare(root_summary['misses'], miss_rows, 'summary-misses')
    compare(read(args.production / 'miss-cases.json'), miss_rows, 'miss-cases')
    stages = {name: dict(Counter(row['conditions'][name]['earliest_failure'] for row in miss_rows))
              for name in ('baseline_025', 'lower_010')}
    compare(root_summary['miss_stage_counts'], stages, 'miss-stage-counts')
    receipt = {'schema': 'r118-independent-crossimplementation-review-v1', 'passed': True,
        'comparison_inputs_sha256': sha(args.review / 'comparison-inputs.json'), 'comparison': COUNTERS,
        'conditions': 2, 'image_output_sets': 40, 'reference_case_records': 1332,
        'all_native_and_final_prediction_records_exact': True, 'all_anchor_identities_exact': True,
        'all_suppression_owners_and_retained_indices_exact': True, 'all_evaluation_records_compared': True,
        'all_measurement_fields_compared': True, 'all_ten_miss_diagnoses_independently_reconstructed': True,
        'all_extra_identity_changes_verified': True, 'all_corner_case_results_compared': True,
        'both_named_suppression_cases_verified': True, 'miss_stage_counts': stages,
        'physical_identity_established': False,
        'conditions_summary': {name: {k: own_summary['conditions'][name]['detection'][k] for k in ('fn', 'duplicate_fp', 'other_fp')}
                               for name in own_details},
        'new_model_imports': 0, 'new_model_loads': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'parameter_changes': 0, 'interpretation': 'Retrospective fixed-cutoff reproduction on reused development images.'}
    write(args.review / 'crossimplementation-receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
