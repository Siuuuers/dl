#!/usr/bin/env python3
"""Replay two frozen R127 score floors and describe label-free local size.

No weights, model inference, fitting, geometry gate or threshold search is used.
The complete R127 evidence is private input; outputs contain relative identities.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

from analyze_training_label_return_r114 import (
    changes, evaluate, ious, need, read, sha, stage_rows, write,
)
from evaluate_pose import parse_pose_labels
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression


PROTOCOL_SHA = '9642d9b78a66b12e4cf0bc6af8f2160fa5543236de23cb6fcf7fa88be74c8d2e'
REFERENCE_SHA = 'db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d'
SOURCES = (
    'scripts/analyze_weak_size_r129.py',
    'scripts/analyze_training_label_return_r114.py',
    'scripts/run_current_heads_r75.py',
    'scripts/run_one2one_background_r94.py',
    'scripts/run_corner_average_r58.py',
    'scripts/analyze_corner_suppression_r69.py',
    'scripts/evaluate_pose.py',
    'scripts/pose_scoring.py',
    'scripts/audit_reflection_return.py',
)


def fresh(path, value):
    """Reproduction may verify identical evidence, never replace a prior result."""
    if path.exists():
        need(read(path) == value, 'Existing evidence differs: ' + path.name)
    else:
        write(path, value)


def primary(raw, image, floor):
    prefix = 'candidate/one2one/' + image
    decoded, pool = raw[prefix + '/decoded'], raw[prefix + '/pool_anchor_ids']
    need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32
         and np.isfinite(decoded).all(), 'Decoded contract differs: ' + image)
    need(pool.shape == (300,) and len(set(pool.tolist())) == 300, 'Native pool differs')
    rows = stage_rows(decoded, pool)
    need(np.array_equal(rows[None], raw[prefix + '/stage_input']), 'Stage rows differ')
    need(float(decoded[0, 4, pool].min()) >= float(np.delete(decoded[0, 4], pool).max()),
         'Not the original top-300 pool')
    mask = rows[:, 4] > floor
    records, ids = mapped_records(rows[mask]), pool[mask].tolist()
    final, suppression = fixed_suppression(records, 'one2one')
    return {'native_predictions': records, 'native_anchor_ids': ids,
            'predictions': final,
            'final_anchor_ids': [ids[i] for i in suppression['retained_native_prediction_indices']],
            'suppression': suppression}


def dimensions(box):
    return [box[2] - box[0], box[3] - box[1]]


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def feature(image, anchor, query, donor_records, donor_anchors):
    box = query['bbox_xyxy']
    dims = dimensions(box)
    row = {'image': image, 'anchor': int(anchor), 'prediction': query,
           'query_dimensions_px': dims, 'selected_donors': [],
           'eligible_donor_count': 0, 'status': None,
           'donor_median_px': None, 'donor_normalized_mad': None,
           'query_to_median_ratios': None, 'absolute_log_errors': None}
    if not all(math.isfinite(v) for v in box) or min(dims) <= 0:
        row['status'] = 'nonpositive_or_nonfinite_query'
        return row
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    donors = []
    for da, donor in zip(donor_anchors, donor_records):
        db = donor['bbox_xyxy']
        dd = dimensions(db)
        values = [*db, donor['confidence'], *(v for p in donor['keypoints'] for v in p)]
        if (da == anchor or not all(math.isfinite(v) for v in values)
                or min(dd) <= 0 or donor['confidence'] < .75
                or any(p[2] < .50 for p in donor['keypoints']) or intersects(box, db)):
            continue
        dx, dy = (db[0] + db[2]) / 2 - cx, (db[1] + db[3]) / 2 - cy
        donors.append({'anchor': int(da), 'dimensions_px': dd,
                       'squared_center_distance_px2': dx * dx + dy * dy})
    donors.sort(key=lambda r: (r['squared_center_distance_px2'], r['anchor']))
    row['eligible_donor_count'] = len(donors)
    row['selected_donors'] = donors[:5]
    if len(row['selected_donors']) < 3:
        row['status'] = 'fewer_than_three_donors'
        return row
    values = np.asarray([d['dimensions_px'] for d in row['selected_donors']], dtype=float)
    med = np.median(values, axis=0)
    ratios = np.asarray(dims) / med
    row.update(status='available', donor_median_px=med.tolist(),
               donor_normalized_mad=(np.median(np.abs(values - med), axis=0) / med).tolist(),
               query_to_median_ratios=ratios.tolist(),
               absolute_log_errors=np.abs(np.log(ratios)).tolist())
    return row


def feature_fixture():
    def pred(box, score=.9, endpoint=.8):
        return {'bbox_xyxy': box, 'confidence': score,
                'keypoints': [[0, 0, endpoint], [0, 0, endpoint]], 'class_id': 0}
    query = pred([0, 0, 2, 4], .2)
    donors = [pred([10, 0, 14, 8]), pred([20, 0, 26, 10]), pred([30, 0, 38, 12]),
              pred([1, 1, 5, 9]), pred([40, 0, 50, 12], endpoint=.49)]
    value = feature('fixture', 0, query, donors, [1, 2, 3, 4, 5])
    need([r['anchor'] for r in value['selected_donors']] == [1, 2, 3],
         'Overlap/endpoint donor exclusion differs')
    need(value['donor_median_px'] == [6., 10.], 'Median fixture differs')
    need(np.allclose(value['donor_normalized_mad'], [1 / 3, .2], rtol=0, atol=1e-15),
         'Normalized MAD fixture differs')
    need(np.allclose(value['query_to_median_ratios'], [1 / 3, .4], rtol=0, atol=1e-15),
         'Dimension ratio fixture differs')
    need(feature('fixture', 0, query, donors[:2], [1, 2])['status'] == 'fewer_than_three_donors',
         'Sparse-donor abstention differs')
    need(feature('fixture', 0, pred([0, 0, 0, 4]), donors, [1, 2, 3, 4, 5])['status']
         == 'nonpositive_or_nonfinite_query', 'Zero-area abstention differs')


def distribution(values):
    if not values:
        return {'n': 0}
    a = np.asarray(values, dtype=float)
    return {'n': len(a), 'minimum': float(a.min()), 'q25': float(np.percentile(a, 25)),
            'median': float(np.median(a)), 'q75': float(np.percentile(a, 75)),
            'maximum': float(a.max())}


def feature_groups(rows):
    result = {}
    for category in ('recovery', 'matched', 'duplicate', 'other_extra'):
        group = [r for r in rows if r['evaluation_category'] == category]
        available = [r for r in group if r['status'] == 'available']
        result[category] = {'rows': len(group), 'status_counts': dict(Counter(r['status'] for r in group)),
            'features': {name: {axis: distribution([r[name][i] for r in available])
                               for i, axis in enumerate(('width', 'height'))}
                         for name in ('donor_normalized_mad', 'query_to_median_ratios', 'absolute_log_errors')}}
    return result


def load_gold(evidence, images):
    root = evidence / 'references/r116'
    need(sha(root / 'manifest.json') == REFERENCE_SHA, 'R116 manifest differs')
    manifest = read(root / 'manifest.json')
    need(sorted(manifest['files']) == images, 'Reference image inventory differs')
    gold = {}
    for image, info in sorted(manifest['files'].items()):
        path = root / info['path']
        need(path.resolve().is_relative_to(root.resolve()), 'Reference path escapes root')
        need(sha(path) == info['sha256'], 'R116 label differs: ' + image)
        gold[image] = parse_pose_labels(path.read_text(), 1280, 720, image)
    need(len(gold) == 20 and sum(map(len, gold.values())) == 666, 'Reference census differs')
    return gold


def miss_fates(raw, gold, results, old_misses):
    rows = []
    cases = {c['reference_id']: c for c in results['lower']['evaluation']['cases']}
    for identity in old_misses:
        image, label = identity.split('/')
        target = gold[image][int(label[1:]) - 1]
        decoded = raw[f'candidate/one2one/{image}/decoded'][0]
        boxes = decoded[:4].T.copy()
        boxes[:, [1, 3]] -= np.float32(8)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
        overlaps = ious(boxes, target['bbox_xyxy'])
        eligible = np.flatnonzero(overlaps >= .50)
        above = [int(a) for a in eligible if decoded[4, a] > .10]
        stage = results['lower']['images'][image]
        pooled = [a for a in above if a in stage['native_anchor_ids']]
        kept = [a for a in pooled if a in stage['final_anchor_ids']]
        best = int(eligible[np.argmax(decoded[4, eligible])]) if len(eligible) else None
        case = cases[identity]
        fate = ('recovered' if case['detected'] else 'no_eligible_geometry' if not len(eligible)
                else 'below_0.10' if not above else 'top300' if not pooled
                else 'suppression' if not kept else 'matching_competition')
        rows.append({'reference_id': identity, 'known_corners': sum(p[2] == 2 for p in target['keypoints']),
                     'fate_at_0.10': fate, 'matched_anchor': case['anchor'],
                     'eligible_dense_count': len(eligible), 'eligible_above_0.10': above,
                     'eligible_native_anchors': pooled, 'eligible_final_anchors': kept,
                     'best_eligible_anchor': best,
                     'best_eligible_score': float(decoded[4, best]) if best is not None else None})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.repo / 'docs/thesis/evidence/local-size-r129'
    protocol_path = args.repo / 'docs/thesis/evidence/local-size-r129/dev-protocol.json'
    need(sha(protocol_path) == PROTOCOL_SHA, 'Frozen DEV protocol differs')
    protocol = read(protocol_path)
    inputs = {}
    for filename, expected in protocol['source']['evaluation_payload_sha256'].items():
        path = args.evidence / 'evaluation' / filename
        need(sha(path) == expected, 'Authenticated payload differs: ' + filename)
        inputs[filename] = {'sha256': expected, 'bytes': path.stat().st_size}
    feature_fixture()
    native = read(args.evidence / 'evaluation/native-predictions.json.gz')
    traces = read(args.evidence / 'evaluation/traces.json')
    raw = np.load(args.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False)
    images = sorted(native['predictions']['candidate']['one2one'])
    need(len(images) == 20, 'Twenty-image prediction inventory differs')
    results = {name: {'images': {}} for name in ('baseline', 'lower')}
    for image in images:
        trace = next(t for t in traces if t['role'] == 'candidate' and t['head'] == 'one2one'
                     and t['image_id'] == image)
        decoded = raw[f'candidate/one2one/{image}/decoded']
        need(hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256'],
             'Decoded trace binding differs: ' + image)
        for name, floor in (('baseline', .25), ('lower', .10)):
            results[name]['images'][image] = primary(raw, image, floor)
        baseline, lower = (results[name]['images'][image] for name in ('baseline', 'lower'))
        need(baseline['native_predictions'] == native['predictions']['candidate']['one2one'][image],
             'Native baseline records differ: ' + image)
        need(baseline['native_anchor_ids'] == native['anchor_ids']['candidate']['one2one'][image],
             'Native baseline anchors differ: ' + image)
        n = len(baseline['predictions'])
        need(lower['predictions'][:n] == baseline['predictions']
             and lower['final_anchor_ids'][:n] == baseline['final_anchor_ids'],
             'Low-floor admission changed high-score outputs')
    features = []
    for image in images:
        baseline, lower = (results[name]['images'][image] for name in ('baseline', 'lower'))
        for anchor, query in zip(lower['final_anchor_ids'], lower['predictions']):
            if .10 < query['confidence'] <= .25:
                features.append(feature(image, anchor, query, baseline['predictions'], baseline['final_anchor_ids']))
    feature_path = output / 'dev-features.json'
    fresh(feature_path, {'schema': 'r129-label-free-weak-size-features-v1',
                         'protocol_sha256': PROTOCOL_SHA, 'reference_labels_used': False, 'rows': features})
    feature_seal = sha(feature_path)
    print(json.dumps({'label_free_features_sealed_sha256': feature_seal, 'rows': len(features)}), flush=True)

    # The first reference-content reads in this execution occur after that seal.
    gold = load_gold(args.evidence, images)
    archived_details = read(args.evidence / 'evaluation/details.json.gz')
    archived_summary = read(args.evidence / 'evaluation/summary.json')
    prior_path = args.repo / 'docs/thesis/evidence/rotation-return-r128/results.json'
    prior = read(prior_path)
    need(sha(args.evidence / 'evaluation/summary.json') == prior['source']['public_summary_sha256'],
         'Summary binding differs')
    for name in ('baseline', 'lower'):
        values = results[name]
        predictions = {image: row['predictions'] for image, row in values['images'].items()}
        anchors = {image: row['final_anchor_ids'] for image, row in values['images'].items()}
        values['measurement'], values['evaluation'] = evaluate(gold, predictions, anchors)
    baseline, lower = results['baseline'], results['lower']
    need(baseline['measurement'] == archived_summary['measurement']['references']['r116']['candidate']['one2one'],
         'Baseline summary exact replay failed')
    need(baseline['evaluation'] == archived_details['references']['r116']['candidate']['one2one'],
         'Baseline per-image/case detail exact replay failed')
    for image, value in baseline['images'].items():
        for key in ('predictions', 'final_anchor_ids', 'suppression'):
            need(value[key] == archived_details[key]['candidate']['one2one'][image],
                 'Baseline retained stage differs: ' + key + '/' + image)

    old_cases = {c['reference_id']: c for c in baseline['evaluation']['cases']}
    match_by_anchor = {(c['image'], c['anchor']): c for c in lower['evaluation']['cases'] if c['detected']}
    extra_by_anchor = {(e['image'], e['anchor']): e for e in lower['evaluation']['unmatched']}
    joined = []
    for f in features:
        key = (f['image'], f['anchor'])
        case = match_by_anchor.get(key)
        category = ('recovery' if not old_cases[case['reference_id']]['detected'] else 'matched') if case else (
            'duplicate' if extra_by_anchor[key]['category'] == 'duplicate' else 'other_extra')
        joined.append({**f, 'evaluation_category': category,
                       'matched_reference_id': case['reference_id'] if case else None})
    need(sha(feature_path) == feature_seal, 'Label-free feature seal changed')
    differences = changes(baseline['evaluation'], lower['evaluation'])
    old_misses = sorted(k for k, c in old_cases.items() if not c['detected'])
    need(old_misses == prior['paired_changes']['one2one']['remaining_candidate_miss_ids'],
         'Prior seven-miss identity binding differs')
    need(len(joined) == sum(len(v['predictions']) for v in lower['images'].values())
         - sum(len(v['predictions']) for v in baseline['images'].values()), 'Weak-row accounting differs')
    need(len(differences['lost']) == 0, 'Lower floor unexpectedly loses an existing match')
    groups = feature_groups(joined)
    per_image = []
    for image in images:
        row = {'image': image, 'reference_fronts': len(gold[image])}
        for name in ('baseline', 'lower'):
            measured = results[name]['evaluation']['per_image'][image]
            row[name] = {k: measured[k] for k in ('prediction_count', 'tp', 'fn', 'fp', 'duplicate_fp', 'other_fp',
                                                     'returned_endpoints', 'missing_endpoints')}
        per_image.append(row)
    output_summary = {
        'schema': 'r129-weak-size-development-results-v1',
        'protocol_sha256': PROTOCOL_SHA, 'label_free_features_sha256': feature_seal,
        'prior_r128_results_sha256': sha(prior_path), 'input_payloads': inputs,
        'source_sha256': {name: sha(args.repo / name) for name in SOURCES},
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
        'parity': {'native_predictions_and_anchor_ids_exact': True, 'baseline_summary_exact': True,
                   'baseline_per_image_cases_extras_exact': True, 'baseline_final_and_suppression_exact': True,
                   'unchanged_high_score_prefix_exact': True, 'label_free_seal_preserved': True,
                   'feature_arithmetic_and_abstention_fixture': True},
        'work': {'model_loads': 0, 'model_forwards': 0, 'training_updates': 0,
                 'fixed_floor_conditions': 2, 'image_scores': 40, 'decoded_arrays_authenticated': 20},
        'measurements': {name: result['measurement'] for name, result in results.items()},
        'changes': differences, 'weak_survivors': len(joined), 'feature_groups': groups,
        'original_seven_misses': miss_fates(raw, gold, results, old_misses), 'per_image': per_image,
        'limits': ['Reused DEV with source-video and initializer selection exposure.',
                   'No size gate or correction has been evaluated. Feature summaries do not establish separability.',
                   'Confident model donors are not verified same-depth, same-format, complete physical cassettes.',
                   'Visible fragments may legitimately differ from donor dimensions.',
                   'Fixed 0.10 floor, donor choices and original invalid-output accounting were not retuned.'],
        'automatic_promotion': False,
    }
    fresh(output / 'dev-feature-outcomes.json', {'sealed_features_sha256': feature_seal, 'rows': joined})
    fresh(output / 'dev-details.json.gz', results)
    fresh(output / 'dev-results.json', output_summary)
    print(json.dumps({'baseline': baseline['measurement'], 'lower': lower['measurement'],
                      'changes': differences, 'weak_status_counts': dict(Counter(r['status'] for r in joined)),
                      'weak_categories': dict(Counter(r['evaluation_category'] for r in joined))}), flush=True)


if __name__ == '__main__':
    main()
