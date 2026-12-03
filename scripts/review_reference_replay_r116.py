#!/usr/bin/env python3
"""Review R116 amended references against four frozen R113 output sets.

The baseline gate replays every frozen source and independently reconstructs
all 80 R111 suppression/matching/corner records before any amended scoring.
Scientific scalar functions are unchanged copies of the independent R114
reviewer (SHA256 ANCESTOR_SHA). No model imports, calls, score changes, threshold
search or native assignment calls are permitted. Execute amended scoring only
with the externally frozen manifest and its explicit SHA256.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
ROLES = ('reference', 'candidate')
HEADS = ('one2many', 'one2one')
ANCESTOR_SHA = '34665ebdac02b389bfc4ab4f3c0966b160db67cf254be978e2c88e86624f1326'
ANCESTOR_PATH = 'docs/thesis/evidence/training-label-return-r114/evaluation-review/verify_saved_evaluation.py'
BASE_REFERENCE_SHA = '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
BASE_INPUTS = {
 'staging.json': '4d1fb4b206838047eb4d8e15a43676a1d8035d477d563140b928ba14770c438a',
 'evaluation/native-predictions.json.gz': '0dac4f48d03801f655b09306d8d13f61f68d54ac53e7e3182ca126ded7c6457f',
 'evaluation/details.json.gz': '98534eff3b5939019ac4731b045321ea68f8b4eae4f9bfff650076917ac84f0a',
 'evaluation/summary.json': 'e3934b7f7e6481d4222032754fa1b49ffcf1c6b29ca88ce5f58e0c5508743476',
 'references/r111/manifest.json': BASE_REFERENCE_SHA,
}
CHECK = {'numeric_values_compared': 0, 'exact_non_numeric_values_compared': 0,
         'maximum_absolute_numeric_difference': 0., 'maximum_difference_path': None}

class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Model import prohibited in saved-output review: ' + fullname)
sys.meta_path.insert(0, NoModels())

def need(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()

def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)

def write(path, value):
    path = Path(path)
    need(not path.exists(), 'Existing artifact preserved: ' + str(path))
    data = encoded(value)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == '.gz' else data)

def iou(first, second):
    # Direct area/union expression independent of the scaled production formula.
    w = max(0., min(first[2], second[2]) - max(first[0], second[0]))
    h = max(0., min(first[3], second[3]) - max(first[1], second[1]))
    overlap = w * h
    if overlap == 0:
        return 0.
    area1 = (first[2] - first[0]) * (first[3] - first[1])
    area2 = (second[2] - second[0]) * (second[3] - second[1])
    return overlap / (area1 + area2 - overlap)

def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = q * (len(values) - 1)
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)

def describe(values):
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'p95': None, 'max': None}
    return {'n': len(values), 'mean': statistics.fmean(values),
            'median': statistics.median(values), 'p95': quantile(values, .95), 'max': max(values)}

def available(point):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in point) and \
        0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5

def compare(actual, expected, path='root'):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            compare(actual[key], expected[key], path + '/' + str(key))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, path + '/' + str(i))
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        delta = abs(actual - expected)
        CHECK['numeric_values_compared'] += 1
        if delta > CHECK['maximum_absolute_numeric_difference']:
            CHECK['maximum_absolute_numeric_difference'] = delta
            CHECK['maximum_difference_path'] = path
        if isinstance(expected, int):
            assert actual == expected, (path, actual, expected)
        else:
            assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (path, actual, expected)
    else:
        CHECK['exact_non_numeric_values_compared'] += 1
        assert actual == expected, (path, actual, expected)

def suppress(records, head):
    assert all(p['confidence'] > .25 for p in records)
    order = sorted(range(len(records)), key=lambda i: (-records[i]['confidence'], i))
    prepass = None
    eligible = order
    if head == 'one2many':
        kept, removed = [], []
        for index in order:
            owner = next((j for j in kept if records[index]['class_id'] == records[j]['class_id']
                          and iou(records[j]['bbox_xyxy'], records[index]['bbox_xyxy']) > .7), None)
            if owner is None:
                kept.append(index)
            else:
                removed.append({'primary_prediction_id': index + 1,
                    'suppressor_primary_prediction_id': owner + 1,
                    'postclip_prediction_iou': iou(records[owner]['bbox_xyxy'], records[index]['bbox_xyxy']),
                    'prediction': records[index]})
        eligible = kept
        prepass = {'iou_threshold': .7, 'primary_prediction_count': len(records),
                   'retained_primary_prediction_ids': [i + 1 for i in kept], 'suppressed_predictions': removed}
    kept, removed = [], []
    for index in eligible:
        owner = next((j for j in kept if iou(records[index]['bbox_xyxy'], records[j]['bbox_xyxy']) > .5), None)
        if owner is None:
            kept.append(index)
        else:
            removed.append({'native_prediction_index': index,
                            'suppressor_native_prediction_index': owner,
                            'iou': iou(records[index]['bbox_xyxy'], records[owner]['bbox_xyxy'])})
    return kept, {'retained_native_prediction_indices': kept, 'postclip_070_prepass': prepass,
                  'postclip_050_suppressed': removed, 'strict_iou': .5}

def metrics(gold_count, pred_count, matched, duplicates, visible, errors):
    return {'gold_count': gold_count, 'prediction_count': pred_count, 'tp': matched,
            'fn': gold_count - matched, 'fp': pred_count - matched, 'duplicate_fp': duplicates,
            'other_fp': pred_count - matched - duplicates, 'visible_endpoints': visible,
            'returned_endpoints': len(errors), 'missing_endpoints': visible - len(errors),
            'endpoint_coverage': len(errors) / visible if visible else None,
            'conditional_median_error_px': quantile(errors, .5),
            'conditional_p95_error_px': quantile(errors, .95), 'endpoint_errors_px': errors}

def score_image(gold, predictions):
    left = set(range(len(gold)))
    matches = []
    assigned_predictions = set()
    overlaps = [[iou(p['bbox_xyxy'], g['bbox_xyxy']) for g in gold] for p in predictions]
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i)):
        candidates = [gi for gi in left if gold[gi]['class_id'] == predictions[pi]['class_id'] and overlaps[pi][gi] >= .5]
        if candidates:
            gi = sorted(candidates, key=lambda j: (-overlaps[pi][j], j))[0]
            left.remove(gi)
            assigned_predictions.add(pi)
            matches.append({'gold_index': gi, 'prediction_index': pi, 'iou': overlaps[pi][gi]})
    unused = [pi for pi in range(len(predictions)) if pi not in assigned_predictions]
    assigned_gold = set(range(len(gold))) - left
    duplicates = [pi for pi in unused if any(gold[gi]['class_id'] == predictions[pi]['class_id'] and overlaps[pi][gi] >= .5
                                           for gi in assigned_gold)]
    errors = []
    for pair in matches:
        for target, pred in zip(gold[pair['gold_index']]['keypoints'], predictions[pair['prediction_index']]['keypoints']):
            if target[2] == 2 and available(pred):
                errors.append(math.hypot(pred[0] - target[0], pred[1] - target[1]))
    result = metrics(len(gold), len(predictions), len(matches), len(duplicates),
                     sum(k[2] == 2 for g in gold for k in g['keypoints']), errors)
    result.update(matches=matches, unmatched_gold_indices=sorted(left), unmatched_prediction_indices=unused,
                  duplicate_prediction_indices=duplicates, other_fp_prediction_indices=[i for i in unused if i not in duplicates])
    return result

def case_row(image, gi, target, pi, prediction, anchor):
    complete = all(k[2] == 2 for k in target['keypoints'])
    outcomes = []
    if prediction is not None:
        for slot, point in enumerate(target['keypoints']):
            if point[2] == 2:
                pred = prediction['keypoints'][slot]
                valid = available(pred)
                error = math.hypot(pred[0] - point[0], pred[1] - point[1]) if valid else None
                outcomes.append({'slot': slot, 'available': valid, 'error_px': error,
                                 'within5': valid and error <= 5, 'within10': valid and error <= 10})
    pair_error = max(x['error_px'] for x in outcomes) if complete and len(outcomes) == 2 and all(x['available'] for x in outcomes) else None
    return {'image': image, 'reference_index': gi, 'prediction_index': pi,
            'complete_reference': complete, 'detected': prediction is not None,
            'maximum_corner_error_px': pair_error, 'within5': pair_error is not None and pair_error <= 5,
            'within10': pair_error is not None and pair_error <= 10, 'reference_id': f'{image}/R{gi + 1:03}',
            'anchor': anchor, 'known_corner_outcomes': outcomes}

def independent(native, anchors, gold):
    details = {'native_predictions': native, 'native_anchor_ids': anchors, 'predictions': {},
               'final_anchor_ids': {}, 'suppression': {}, 'references': {'r111': {}}}
    measurement = {'references': {'r111': {}}, 'paired_changes': {'r111': {}}}
    for role in ROLES:
        for key in ('predictions', 'final_anchor_ids', 'suppression'):
            details[key][role] = {head: {} for head in HEADS}
        details['references']['r111'][role] = {}
        measurement['references']['r111'][role] = {}
        for head in HEADS:
            images, cases, owners, extras = {}, [], [], []
            for image in sorted(gold):
                kept, audit = suppress(native[role][head][image], head)
                preds = [native[role][head][image][i] for i in kept]
                final_anchors = [anchors[role][head][image][i] for i in kept]
                details['predictions'][role][head][image] = preds
                details['final_anchor_ids'][role][head][image] = final_anchors
                details['suppression'][role][head][image] = audit
                assert all(p['bbox_xyxy'][2] > p['bbox_xyxy'][0] and p['bbox_xyxy'][3] > p['bbox_xyxy'][1] for p in preds)
                result = score_image(gold[image], preds)
                images[image] = result
                matched = {p['gold_index']: p['prediction_index'] for p in result['matches']}
                for gi, target in enumerate(gold[image]):
                    pi = matched.get(gi)
                    cases.append(case_row(image, gi, target, pi, preds[pi] if pi is not None else None,
                                          final_anchors[pi] if pi is not None else None))
                for pi in result['duplicate_prediction_indices']:
                    eligible = [gi for gi in matched if iou(preds[pi]['bbox_xyxy'], gold[image][gi]['bbox_xyxy']) >= .5]
                    owners.append({'image': image, 'prediction_index': pi, 'anchor': final_anchors[pi],
                                   'matched_reference_owners': [f'{image}/R{gi + 1:03}' for gi in eligible]})
                for pi in result['unmatched_prediction_indices']:
                    extras.append({'image': image, 'prediction_index': pi, 'anchor': final_anchors[pi],
                                   'category': 'duplicate' if pi in result['duplicate_prediction_indices'] else 'other',
                                   'prediction': preds[pi]})
            scores = list(images.values())
            det = metrics(sum(s['gold_count'] for s in scores), sum(s['prediction_count'] for s in scores),
                          sum(s['tp'] for s in scores), sum(s['duplicate_fp'] for s in scores),
                          sum(s['visible_endpoints'] for s in scores), [e for s in scores for e in s['endpoint_errors_px']])
            det.pop('endpoint_errors_px')
            det['image_count'] = len(scores)
            complete = [c for c in cases if c['complete_reference']]
            pairs = {'eligible': len(complete), 'missed_box': sum(not c['detected'] for c in complete),
                     'returned_pairs': sum(c['maximum_corner_error_px'] is not None for c in complete),
                     'matched_pair_unavailable': sum(c['detected'] and c['maximum_corner_error_px'] is None for c in complete),
                     'within5': sum(c['within5'] for c in complete), 'within10': sum(c['within10'] for c in complete)}
            pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
            groups = {str(n): {'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
                              'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)} for n in (0, 1, 2)}
            measurement['references']['r111'][role][head] = {'detection': det, 'pairs': pairs, 'invalid_outputs': 0,
                'empty_image_outputs': sum(len(details['predictions'][role][head][i]) for i, rows in gold.items() if not rows), 'known_corner_groups': groups}
            details['references']['r111'][role][head] = {'per_image': images, 'cases': cases, 'duplicate_owners': owners, 'unmatched': extras}
    for head in HEADS:
        old, new = [{c['reference_id']: c for c in details['references']['r111'][role][head]['cases']} for role in ROLES]
        measurement['paired_changes']['r111'][head] = {
            'gained_reference_ids': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
            'lost_reference_ids': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
            'complete_pair_changes': {str(n): {'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
                                               'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])} for n in (5, 10)}}
    return measurement, details

def common_endpoints(details, gold):
    reports, all_rows = {}, {}
    for head in HEADS:
        indexed = {role: {c['reference_id']: c for c in details['references']['r111'][role][head]['cases']} for role in ROLES}
        rows = []
        for image in sorted(gold):
            for gi, target in enumerate(gold[image]):
                identity = f'{image}/R{gi + 1:03}'
                for slot, point in enumerate(target['keypoints']):
                    if point[2] != 2:
                        continue
                    row = {'image': image, 'reference_id': identity, 'slot': slot,
                           'complete_reference': all(p[2] == 2 for p in target['keypoints'])}
                    for role in ROLES:
                        case = indexed[role][identity]
                        outcome = next((v for v in case['known_corner_outcomes'] if v['slot'] == slot), None)
                        row[role] = {'detected': case['detected'], 'anchor': case['anchor'],
                                     'available': outcome is not None and outcome['available'],
                                     'error_px': outcome['error_px'] if outcome else None,
                                     'within5': outcome is not None and outcome['within5'],
                                     'within10': outcome is not None and outcome['within10']}
                    rows.append(row)
        common = [r for r in rows if all(r[role]['available'] for role in ROLES)]
        deltas = [r['candidate']['error_px'] - r['reference']['error_px'] for r in common]
        per_image = []
        for image in sorted(gold):
            subset = [r for r in common if r['image'] == image]
            ds = [r['candidate']['error_px'] - r['reference']['error_px'] for r in subset]
            per_image.append({'image': image, 'common_endpoints': len(subset), 'delta': describe(ds),
                              **{role: describe([r[role]['error_px'] for r in subset]) for role in ROLES}})
        images_nonempty = [i for i in per_image if i['common_endpoints']]
        transitions = {str(th): {'all_known': {
            'reference_within': sum(r['reference']['within' + str(th)] for r in rows),
            'candidate_within': sum(r['candidate']['within' + str(th)] for r in rows),
            'gained': sum(not r['reference']['within' + str(th)] and r['candidate']['within' + str(th)] for r in rows),
            'lost': sum(r['reference']['within' + str(th)] and not r['candidate']['within' + str(th)] for r in rows)},
            'common_available': {
            'reference_within': sum(r['reference']['within' + str(th)] for r in common),
            'candidate_within': sum(r['candidate']['within' + str(th)] for r in common),
            'gained': sum(not r['reference']['within' + str(th)] and r['candidate']['within' + str(th)] for r in common),
            'lost': sum(r['reference']['within' + str(th)] and not r['candidate']['within' + str(th)] for r in common)}} for th in (5, 10)}
        both_matched = [k for k in indexed['reference'] if all(indexed[role][k]['detected'] for role in ROLES)]
        reports[head] = {'definition': 'Same R111 image/front/semantic-slot, visibility 2, matched output and finite in-frame endpoint confidence >=0.5 in both arms',
            'known_endpoints': len(rows), 'common_available': len(common),
            'reference_only_available': sum(r['reference']['available'] and not r['candidate']['available'] for r in rows),
            'candidate_only_available': sum(not r['reference']['available'] and r['candidate']['available'] for r in rows),
            'neither_available': sum(not r['reference']['available'] and not r['candidate']['available'] for r in rows),
            'common_error_distributions': {role: describe([r[role]['error_px'] for r in common]) for role in ROLES},
            'paired_delta_candidate_minus_reference': describe(deltas),
            'endpoints_smaller_error': sum(v < 0 for v in deltas), 'endpoints_larger_error': sum(v > 0 for v in deltas),
            'endpoints_identical_error': sum(v == 0 for v in deltas),
            'same_anchor_common_endpoints': sum(r['reference']['anchor'] == r['candidate']['anchor'] for r in common),
            'both_matched_fronts': len(both_matched),
            'same_anchor_both_matched_fronts': sum(indexed['reference'][k]['anchor'] == indexed['candidate'][k]['anchor'] for k in both_matched),
            'threshold_transitions': transitions, 'per_image': per_image,
            'images_lower_mean_error': sum(i['delta']['mean'] < 0 for i in images_nonempty),
            'images_higher_mean_error': sum(i['delta']['mean'] > 0 for i in images_nonempty),
            'nonempty_images': len(images_nonempty),
            'limitations': ['Descriptive development comparison; endpoints are not independent samples.',
                'Common-available is conditioned on both arms; all-known missing/threshold outcomes are reported alongside it.',
                'Same reference identity can be matched to a different neural anchor or output in the two arms.',
                'These values compare final outputs and do not identify whether training changed ranking, localization, or normalization causally.']}
        all_rows[head] = rows
    return reports, all_rows

def load_reference(manifest_path, expected_sha):
    need(sha(manifest_path) == expected_sha, 'Reference manifest hash differs')
    manifest = read(manifest_path)
    gold, lines, receipts = {}, {}, {}
    for image, info in sorted(manifest['files'].items()):
        path = manifest_path.parent / info['path']
        need(path.resolve().is_relative_to(manifest_path.parent.resolve()), 'Reference path escapes its root')
        need(path.is_file() and not path.is_symlink(), 'Reference file must be regular')
        need(sha(path) == info['sha256'], 'Reference label hash differs: ' + image)
        rows = [s for s in path.read_text().splitlines() if s.strip()]
        if 'rows' in info:
            need(len(rows) == info['rows'], 'Reference row count differs: ' + image)
        gold[image], lines[image] = [], rows
        receipts[image] = {'path': info['path'], 'sha256': sha(path), 'rows': len(rows)}
        for i, line in enumerate(rows):
            row = list(map(float, line.split()))
            need(len(row) == 11 and all(math.isfinite(v) for v in row), f'Invalid row: {image}/{i+1}')
            need(row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2), 'Class/visibility contract differs')
            _, x, y, w, h, lx, ly, lv, rx, ry, rv = row
            need(w > 0 and h > 0, 'Nonpositive reference area')
            bbox = [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720]
            # Original R111 normalized decimals reach 5.76e-6 px beyond a frame edge.
            # Validate with 1e-5 tolerance without clipping or changing parsed geometry.
            need(-1e-5 <= bbox[0] < bbox[2] <= 1280+1e-5 and -1e-5 <= bbox[1] < bbox[3] <= 720+1e-5,
                 f'Reference box outside frame: {image}/{i+1}')
            points = [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]
            for px, py, visibility in points:
                need((visibility == 0 and px == py == 0) or
                     (visibility == 2 and 0 <= px <= 1280+1e-6 and 0 <= py <= 720+1e-6),
                     f'Invalid endpoint state: {image}/{i+1}')
            gold[image].append({'class_id': 0, 'bbox_xyxy': bbox, 'keypoints': points})
    actual = reference_counts(gold)
    for key in ('images', 'fronts', 'complete_pairs', 'known_corners', 'known_corner_groups'):
        if key in manifest.get('expected_counts', {}):
            need(actual[key] == manifest['expected_counts'][key], 'Reference count differs: ' + key)
    return manifest, gold, lines, receipts


def reference_counts(gold):
    groups = {str(n): sum(sum(p[2] == 2 for p in r['keypoints']) == n for rows in gold.values() for r in rows) for n in (0, 1, 2)}
    return {'images': len(gold), 'fronts': sum(map(len, gold.values())), 'complete_pairs': groups['2'],
            'known_corner_groups': groups, 'known_corners': groups['1'] + 2*groups['2']}


def baseline_gate(args):
    for relative, expected in BASE_INPUTS.items():
        need(sha(args.return_dir / relative) == expected, 'Pinned baseline input differs: ' + relative)
    need(sha(args.repo / ANCESTOR_PATH) == ANCESTOR_SHA, 'Independent ancestor bytes differ')
    staging = read(args.return_dir / 'staging.json')
    source_hashes = {}
    for relative, expected in staging['source_files_sha256'].items():
        need(sha(args.repo / relative) == expected == sha(args.return_dir / 'source' / relative),
             'Frozen scorer source differs: ' + relative)
        source_hashes[relative] = expected
    manifest, gold, lines, labels = load_reference(args.return_dir / 'references/r111/manifest.json', BASE_REFERENCE_SHA)
    need(manifest['reference'] == 'r111' and len(gold) == 20 and sum(map(len, gold.values())) == 666,
         'Baseline cohort differs')
    native = read(args.return_dir / 'evaluation/native-predictions.json.gz')
    saved_summary = read(args.return_dir / 'evaluation/summary.json')
    saved_details = read(args.return_dir / 'evaluation/details.json.gz')
    sys.path.insert(0, str(args.repo / 'scripts'))
    import run_training_labels_r113 as frozen
    need(frozen.read_refs(args.repo)['r111'] == gold, 'Frozen and independent reference parsers differ')
    frozen_summary, frozen_details = frozen.score_outputs(args.repo, native['predictions'], native['anchor_ids'])
    need(frozen_summary == saved_summary['measurement'], 'Exact original aggregate gate failed')
    need(frozen_details == saved_details, 'Exact original full-details gate failed')
    scalar_summary, scalar_details = independent(native['predictions'], native['anchor_ids'], gold)
    compare(scalar_summary, saved_summary['measurement'], 'baseline/measurement')
    compare(scalar_details, saved_details, 'baseline/details')
    receipt = {'schema': 'r116-original-r111-baseline-gate-v1', 'passed': True,
        'original_measurement_exact': True, 'original_details_exact': True,
        'independent_full_measurement_and_details': True, 'scalar_comparison': deepcopy(CHECK),
        'numeric_relative_tolerance': 1e-12, 'numeric_absolute_tolerance': 1e-12,
        'baseline_reference_counts': reference_counts(gold), 'image_output_sets': 80,
        'reference_case_records': 4*sum(map(len, gold.values())), 'input_hashes': BASE_INPUTS,
        'source_hashes': source_hashes, 'reference_files': labels,
        'independent_ancestor_sha256': ANCESTOR_SHA, 'review_script_sha256': sha(__file__)}
    return receipt, manifest, gold, lines, native, scalar_summary, scalar_details


def compare_reference_labels(old_manifest, old_gold, old_lines, new_manifest, new_gold, new_lines):
    need(set(old_gold) == set(new_gold), 'Amended reference must retain exact 20-image cohort')
    changes, additions, byte_only = [], [], []
    for image in sorted(old_gold):
        need(new_manifest['files'][image].get('image_sha256') == old_manifest['files'][image].get('image_sha256'),
             'Photograph identity differs: ' + image)
        need(len(new_gold[image]) >= len(old_gold[image]), 'Reference deletion or ID shifting is unsupported')
        for index, (before, after) in enumerate(zip(old_gold[image], new_gold[image])):
            identity = f'{image}/R{index+1:03}'
            if before != after:
                changes.append({'reference_id': identity, 'image': image, 'reference_index': index,
                    'before': before, 'after': after,
                    'bbox_changed': before['bbox_xyxy'] != after['bbox_xyxy'],
                    'corner_changed_slots': [i for i in (0, 1) if before['keypoints'][i] != after['keypoints'][i]]})
            elif old_lines[image][index] != new_lines[image][index]:
                byte_only.append(identity)
        for index in range(len(old_gold[image]), len(new_gold[image])):
            additions.append({'reference_id': f'{image}/R{index+1:03}', 'image': image,
                              'reference_index': index, 'after': new_gold[image][index]})
    need(not byte_only, 'Unchanged semantic reference row bytes must be preserved: ' + repr(byte_only))
    return {'existing_amendments': changes, 'appended_references': additions,
            'changed_images': sorted({r['image'] for r in changes+additions}),
            'before_counts': reference_counts(old_gold), 'after_counts': reference_counts(new_gold),
            'stable_id_policy': 'Existing positions preserved; new rows append. Label ownership is the externally frozen author decision.'}


def renamed_results(measurement, details, name):
    measurement = deepcopy(measurement)
    details = deepcopy(details)
    for key in ('references', 'paired_changes'):
        measurement[key][name] = measurement[key].pop('r111')
    details['references'][name] = details['references'].pop('r111')
    return measurement, details


def output_status(part, gold, image, count):
    record = part['per_image'][image]
    matched = {r['prediction_index']: r['gold_index'] for r in record['matches']}
    duplicate = set(record['duplicate_prediction_indices'])
    return [{'status': 'matched' if pi in matched else ('duplicate' if pi in duplicate else 'other'),
             'reference_id': f'{image}/R{matched[pi]+1:03}' if pi in matched else None,
             'duplicate_owners': next((r['matched_reference_owners'] for r in part['duplicate_owners']
                                       if r['image'] == image and r['prediction_index'] == pi), [])}
            for pi in range(count)]


def amended_changes(old_gold, new_gold, old_measurement, new_measurement, old_details, new_details):
    report = {}
    for role in ROLES:
        report[role] = {}
        for head in HEADS:
            before = old_details['references']['r111'][role][head]
            after = new_details['references']['r111'][role][head]
            indexed = [{c['reference_id']: c for c in part['cases']} for part in (before, after)]
            old, new = indexed
            shared, added = sorted(set(old)&set(new)), sorted(set(new)-set(old))
            need(not set(old)-set(new), 'Existing reference identity removed')
            changed_fronts = []
            for identity in shared:
                if old[identity] != new[identity]:
                    c = new[identity]
                    image, index = c['image'], c['reference_index']
                    changed_fronts.append({'reference_id': identity,
                        'reference_geometry_changed': old_gold[image][index] != new_gold[image][index],
                        'before': old[identity], 'after': new[identity]})
            output_changes = []
            for image in sorted(new_gold):
                predictions = old_details['predictions'][role][head][image]
                statuses = [output_status(part, gold, image, len(predictions))
                            for part, gold in ((before, old_gold), (after, new_gold))]
                for pi, (first, second) in enumerate(zip(*statuses)):
                    if first != second:
                        output_changes.append({'image': image, 'prediction_index': pi,
                            'anchor': old_details['final_anchor_ids'][role][head][image][pi],
                            'confidence': predictions[pi]['confidence'], 'before': first, 'after': second})
            endpoint_changes, common_unchanged, before_only, after_only = [], [], [], []
            for identity in sorted(new):
                case = new[identity]
                image, index = case['image'], case['reference_index']
                old_record = old_gold[image][index] if identity in old else None
                new_record = new_gold[image][index]
                for slot in (0, 1):
                    first = old_record['keypoints'][slot] if old_record else None
                    second = new_record['keypoints'][slot]
                    was_known, is_known = first is not None and first[2] == 2, second[2] == 2
                    if not (was_known or is_known):
                        continue
                    states = []
                    for cases in (old, new):
                        c = cases.get(identity)
                        point = next((p for p in c['known_corner_outcomes'] if p['slot'] == slot), None) if c else None
                        states.append({'known': point is not None, 'available': point['available'] if point else False,
                            'error_px': point['error_px'] if point else None,
                            'within5': point['within5'] if point else False, 'within10': point['within10'] if point else False,
                            'anchor': c['anchor'] if c else None})
                    row = {'reference_id': identity, 'slot': slot, 'before': states[0], 'after': states[1],
                           'target_unchanged': was_known and is_known and first == second,
                           'before_target': first, 'after_target': second}
                    if was_known and not is_known:
                        before_only.append(row)
                    elif is_known and not was_known:
                        after_only.append(row)
                    if row['target_unchanged']:
                        common_unchanged.append(row)
                    if first != second or states[0] != states[1]:
                        endpoint_changes.append(row)
            common_available = [r for r in common_unchanged if r['before']['available'] and r['after']['available']]
            metrics_before = old_measurement['references']['r111'][role][head]
            metrics_after = new_measurement['references']['r111'][role][head]
            report[role][head] = {
                'before': metrics_before, 'after': metrics_after,
                'existing_reference_detection_gains': [k for k in shared if not old[k]['detected'] and new[k]['detected']],
                'existing_reference_detection_losses': [k for k in shared if old[k]['detected'] and not new[k]['detected']],
                'added_references_detected': [k for k in added if new[k]['detected']],
                'added_references_missed': [k for k in added if not new[k]['detected']],
                'representative_anchor_changes': [k for k in shared if old[k]['detected'] and new[k]['detected'] and old[k]['anchor'] != new[k]['anchor']],
                'changed_front_records': changed_fronts,
                'added_front_records': [new[k] for k in added],
                'output_status_transitions': output_changes,
                'output_transition_counts': dict(Counter(r['before']['status']+'->'+r['after']['status'] for r in output_changes)),
                'complete_pair_changes': {str(t): {
                    'comparable_existing_gains': [k for k in shared if old[k]['complete_reference'] and new[k]['complete_reference'] and not old[k]['within'+str(t)] and new[k]['within'+str(t)]],
                    'comparable_existing_losses': [k for k in shared if old[k]['complete_reference'] and new[k]['complete_reference'] and old[k]['within'+str(t)] and not new[k]['within'+str(t)]],
                    'newly_eligible': [k for k in new if new[k]['complete_reference'] and (k not in old or not old[k]['complete_reference'])],
                    'no_longer_eligible': [k for k in shared if old[k]['complete_reference'] and not new[k]['complete_reference']]}
                    for t in (5, 10)},
                'known_endpoint_changes': endpoint_changes,
                'removed_known_endpoint_slots': before_only, 'added_known_endpoint_slots': after_only,
                'same_target_endpoint_comparison': {'eligible': len(common_unchanged),
                    'both_available': len(common_available),
                    'availability_gained': sum(not r['before']['available'] and r['after']['available'] for r in common_unchanged),
                    'availability_lost': sum(r['before']['available'] and not r['after']['available'] for r in common_unchanged),
                    'paired_error_delta_after_minus_before': describe([r['after']['error_px']-r['before']['error_px'] for r in common_available]),
                    'threshold_changes': {str(t): {
                        'gained': sum(not r['before']['within'+str(t)] and r['after']['within'+str(t)] for r in common_unchanged),
                        'lost': sum(r['before']['within'+str(t)] and not r['after']['within'+str(t)] for r in common_unchanged)} for t in (5, 10)}}}
    return report


def summary_from_existing_details(details, gold):
    """Aggregate already scored records; never performs another image match."""
    measurement = {'references': {'r111': {}}, 'paired_changes': {'r111': {}}}
    for role in ROLES:
        measurement['references']['r111'][role] = {}
        for head in HEADS:
            part = details['references']['r111'][role][head]
            cases, images = part['cases'], part['per_image']
            scores = [images[k] for k in sorted(images)]
            det = metrics(sum(s['gold_count'] for s in scores), sum(s['prediction_count'] for s in scores),
                          sum(s['tp'] for s in scores), sum(s['duplicate_fp'] for s in scores),
                          sum(s['visible_endpoints'] for s in scores), [e for s in scores for e in s['endpoint_errors_px']])
            det.pop('endpoint_errors_px')
            det['image_count'] = len(scores)
            complete = [c for c in cases if c['complete_reference']]
            pairs = {'eligible': len(complete), 'missed_box': sum(not c['detected'] for c in complete),
                     'returned_pairs': sum(c['maximum_corner_error_px'] is not None for c in complete),
                     'matched_pair_unavailable': sum(c['detected'] and c['maximum_corner_error_px'] is None for c in complete),
                     'within5': sum(c['within5'] for c in complete), 'within10': sum(c['within10'] for c in complete)}
            pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
            groups = {str(n): {'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
                              'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)} for n in (0, 1, 2)}
            measurement['references']['r111'][role][head] = {'detection': det, 'pairs': pairs, 'invalid_outputs': 0,
                'empty_image_outputs': sum(len(details['predictions'][role][head][i]) for i, rows in gold.items() if not rows), 'known_corner_groups': groups}
    for head in HEADS:
        old, new = [{c['reference_id']: c for c in details['references']['r111'][role][head]['cases']} for role in ROLES]
        measurement['paired_changes']['r111'][head] = {
            'gained_reference_ids': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
            'lost_reference_ids': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
            'complete_pair_changes': {str(n): {'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
                                               'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])} for n in (5, 10)}}
    return measurement


def sensitivity_inputs(args, new_gold, label_changes):
    need(args.reference_freeze is not None and args.reference_freeze_sha256,
         'Replay requires an externally frozen reference/sensitivity receipt and explicit SHA256')
    need(sha(args.reference_freeze) == args.reference_freeze_sha256, 'Reference freeze receipt hash differs')
    frozen = read(args.reference_freeze)
    need(frozen['manifest_sha256'] == args.amended_manifest_sha256, 'Frozen manifest binding differs')
    need(frozen['new_reference_scoring_calls_before_freeze'] == 0, 'Reference not frozen before scoring')
    plan = frozen['sensitivity']
    need(plan['rule'] == 'Each adopted edge separately at nominal minus 1 and plus 1 native pixel', 'Sensitivity rule differs')
    need(set(plan['roles']) == set(ROLES) and set(plan['heads']) == set(HEADS), 'Sensitivity output-set cohort differs')
    need(plan['full_competition'] is True and plan['selection_by_metric'] is False, 'Sensitivity selection/competition contract differs')
    edges = plan['edges']
    need(len(edges) == 4 and plan['variant_count'] == 2*len(edges) == 8, 'Fixed four-edge/eight-variant scope differs')
    unique = {(r['image'], r['reference_id'], r['edge_index']) for r in edges}
    need(len(unique) == len(edges), 'Repeated adopted edge')
    images = sorted({r['image'] for r in edges})
    need(images == label_changes['changed_images'] == ['new_000053', 'new_000088'], 'Sensitivity image scope differs')
    need(not label_changes['appended_references'], 'Frozen R116 has no appended rows')
    adopted = {(r['image'], r['reference_id']) for r in edges}
    changed = {(r['image'], r['reference_id'].split('/')[-1]) for r in label_changes['existing_amendments']}
    need(adopted == changed, 'Sensitivity adopted row membership differs')
    for row in edges:
        index = int(row['reference_id'][1:])-1
        need(row['edge_index'] in (0, 1, 2, 3), 'Invalid bbox edge')
        need(abs(new_gold[row['image']][index]['bbox_xyxy'][row['edge_index']]-row['nominal']) < 1e-8,
             'Frozen nominal edge and label serialization differ')
    return frozen, plan, images


def sensitivity_replay(native, gold, nominal_summary, nominal_details, plan, images):
    """Eight one-bound variants, each exactly two complete image/GT cohorts."""
    reconstructed = summary_from_existing_details(nominal_details, gold)
    need(reconstructed == nominal_summary, 'Nominal aggregate reconstruction differs')
    subset_native = {role: {head: {im: native['predictions'][role][head][im] for im in images} for head in HEADS} for role in ROLES}
    subset_anchors = {role: {head: {im: native['anchor_ids'][role][head][im] for im in images} for head in HEADS} for role in ROLES}
    full_results, compact = [], []
    edge_names = ('xmin', 'ymin', 'xmax', 'ymax')
    for edge in plan['edges']:
        image, identity, j = edge['image'], edge['reference_id'], edge['edge_index']
        gi = int(identity[1:])-1
        for delta in (-1., 1.):
            variant_gold = deepcopy(gold)
            nominal_serialized_edge = gold[image][gi]['bbox_xyxy'][j]
            # Exactly +/-1 pixel around the parsed, frozen nominal coordinate;
            # all other floating values, points and visibility states are copied.
            variant_gold[image][gi]['bbox_xyxy'][j] = nominal_serialized_edge + delta
            box = variant_gold[image][gi]['bbox_xyxy']
            need(-1e-5 <= box[0] < box[2] <= 1280+1e-5 and -1e-5 <= box[1] < box[3] <= 720+1e-5,
                 'Frozen sensitivity variant has invalid box geometry')
            corner_flags = []
            for slot, point in enumerate(variant_gold[image][gi]['keypoints']):
                x, y, visible = point
                if visible == 2 and not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                    corner_flags.append({'slot': slot, 'point': point, 'bbox_xyxy': box,
                        'maximum_exclusion_px': max(box[0]-x, x-box[2], box[1]-y, y-box[3], 0.)})
            variant_id = f'{image}_{identity}_{edge_names[j]}_' + ('minus1' if delta < 0 else 'plus1')
            subset_gold = {im: variant_gold[im] for im in images}
            _, subset_details = independent(subset_native, subset_anchors, subset_gold)
            full_details = deepcopy(nominal_details)
            for role in ROLES:
                for head in HEADS:
                    sub = subset_details['references']['r111'][role][head]
                    target = full_details['references']['r111'][role][head]
                    target['per_image'].update(sub['per_image'])
                    for key in ('cases', 'duplicate_owners', 'unmatched'):
                        per_im = {im: [row for row in (sub[key] if im in images else target[key]) if row['image'] == im]
                                  for im in sorted(gold)}
                        target[key] = [row for im in sorted(gold) for row in per_im[im]]
                    for im in images:
                        for key in ('predictions', 'final_anchor_ids', 'suppression'):
                            need(subset_details[key][role][head][im] == nominal_details[key][role][head][im],
                                 'Sensitivity changed output or suppression membership')
            summary = summary_from_existing_details(full_details, variant_gold)
            changes = amended_changes(gold, variant_gold, nominal_summary, summary, nominal_details, full_details)
            metadata = {'variant_id': variant_id, 'image': image, 'reference_id': image+'/'+identity,
                'edge_index': j, 'edge': edge_names[j], 'delta_native_pixels': delta,
                'nominal_requested_edge': edge['nominal'], 'nominal_serialized_edge': nominal_serialized_edge,
                'perturbed_edge': box[j], 'known_corners_outside_box': corner_flags,
                'fixed_known_corner_containment_valid': not corner_flags, 'selected_as_annotation': False,
                'interpretation': 'Fixed box-only numerical sensitivity; no new annotation is selected.',
                'fresh_image_scores': len(images)*len(ROLES)*len(HEADS),
                'unchanged_image_score_records_reused': (len(gold)-len(images))*len(ROLES)*len(HEADS)}
            full_results.append({**metadata, 'full20_measurement': summary,
                'changes_from_nominal': changes, 'affected_image_details': subset_details['references']['r111']})
            compact.append({**metadata, 'outputs': {role: {head: {
                'detection': summary['references']['r111'][role][head]['detection'],
                'pairs': summary['references']['r111'][role][head]['pairs'],
                **{key: changes[role][head][key] for key in ('existing_reference_detection_gains',
                    'existing_reference_detection_losses', 'representative_anchor_changes', 'output_transition_counts',
                    'complete_pair_changes', 'same_target_endpoint_comparison')}} for head in HEADS} for role in ROLES}})
    need(len(full_results) == plan['variant_count'] == 8, 'Sensitivity variant count differs')
    ranges = {}
    for role in ROLES:
        ranges[role] = {}
        for head in HEADS:
            records = [r['full20_measurement']['references']['r111'][role][head] for r in full_results]
            ranges[role][head] = {'detection': {k: {'nominal': nominal_summary['references']['r111'][role][head]['detection'][k],
                'variant_min': min(r['detection'][k] for r in records), 'variant_max': max(r['detection'][k] for r in records)}
                for k in ('tp', 'fn', 'duplicate_fp', 'other_fp', 'returned_endpoints', 'missing_endpoints')},
                'pairs': {k: {'nominal': nominal_summary['references']['r111'][role][head]['pairs'][k],
                'variant_min': min(r['pairs'][k] for r in records), 'variant_max': max(r['pairs'][k] for r in records)}
                for k in ('within5', 'within10', 'missed_box', 'matched_pair_unavailable')}}
    return {'schema': 'r116-fixed-boundary-sensitivity-full-v1', 'variants': full_results}, {
        'schema': 'r116-fixed-boundary-sensitivity-summary-v1', 'variant_count': 8,
        'fresh_image_scores': 64, 'full_competition_images': images, 'ranges': ranges, 'variants': compact,
        'selection_by_metric': False,
        'limits': ['One edge varies at a time; edge interactions and a Cartesian grid are not tested.',
                   'All eight signed variants are retained, including variants excluding fixed known corners.',
                   'Ranges are descriptive robustness checks, not confidence intervals or preferred labels.',
                   'Fixed predictions do not establish a better detector.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'replay'))
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--return-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--amended-manifest', type=Path)
    parser.add_argument('--amended-manifest-sha256')
    parser.add_argument('--reference-freeze', type=Path)
    parser.add_argument('--reference-freeze-sha256')
    args = parser.parse_args()
    if sys.flags.optimize:
        raise SystemExit('Run without -O: scientific assertion checks must remain enabled')
    for name in ('repo', 'return_dir', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    need(not args.output.exists(), 'Use a new output directory; existing results are preserved')
    if args.mode == 'replay':
        need(args.amended_manifest is not None and args.amended_manifest_sha256,
             'Replay requires an externally frozen manifest and explicit SHA256')
        args.amended_manifest = args.amended_manifest.expanduser().resolve()
    # Gate before loading or calculating any amended outcome.
    gate, old_manifest, old_gold, old_lines, native, old_summary, old_details = baseline_gate(args)
    args.output.mkdir(parents=True)
    write(args.output / 'baseline-gate.json', gate)
    write(args.output / 'baseline-measurements.json', old_summary)
    if args.mode == 'baseline':
        print(json.dumps({'passed': True, 'mode': 'baseline', 'image_output_sets': 80,
                          'fronts': 666, 'amended_outcomes_calculated': 0, 'output': str(args.output)}))
        return
    new_manifest, new_gold, new_lines, new_labels = load_reference(args.amended_manifest, args.amended_manifest_sha256)
    new_name = new_manifest['reference']
    need(new_name != 'r111', 'Amended reference must have a new release identity')
    label_changes = compare_reference_labels(old_manifest, old_gold, old_lines, new_manifest, new_gold, new_lines)
    frozen_reference, sensitivity_plan, sensitivity_images = sensitivity_inputs(args, new_gold, label_changes)
    protocol = {'schema': 'r116-independent-reference-replay-v1',
        'frozen_utc': datetime.now(timezone.utc).isoformat(), 'status': 'frozen_before_amended_outcome_scoring',
        'review_script_sha256': sha(__file__), 'amended_manifest_sha256': args.amended_manifest_sha256,
        'new_reference_name': new_name, 'baseline_gate_sha256': sha(args.output / 'baseline-gate.json'),
        'reference_freeze_sha256': args.reference_freeze_sha256,
        'fixed_sensitivity': sensitivity_plan, 'sensitivity_fresh_image_scores': 64,
        'input_hashes': BASE_INPUTS, 'new_reference_files': new_labels,
        'new_reference_counts': reference_counts(new_gold), 'roles': list(ROLES), 'heads': list(HEADS),
        'whole_image_output_sets': 80, 'prediction_membership_or_scores_changed': False,
        'score_strictly_greater_than': .25, 'matching_iou_at_least': .5, 'endpoint_confidence_at_least': .5,
        'amended_outcomes_before_freeze': 0, 'model_imports': 0, 'model_forwards': 0,
        'native_assignment_calls': 0, 'optimizer_updates': 0,
        'limits': ['Development-reference amendments alter measurement, not the detector.',
                   'User marks were prompted by inspected model errors; this is not an independent test set.',
                   'All favorable/adverse changed and appended reference outcomes are reported.',
                   'Label ownership and coordinates are accepted from the external frozen annotation decision.']}
    write(args.output / 'protocol.json', protocol)
    write(args.output / 'label-changes.json', label_changes)
    # Exactly one amended scalar replay; no score or suppression setting changes.
    new_summary, new_details = independent(native['predictions'], native['anchor_ids'], new_gold)
    for key in ('native_predictions', 'native_anchor_ids', 'predictions', 'final_anchor_ids', 'suppression'):
        need(new_details[key] == old_details[key], 'Predictions or suppression changed: ' + key)
    for role in ROLES:
        for head in HEADS:
            for image in set(old_gold)-set(label_changes['changed_images']):
                need(new_details['references']['r111'][role][head]['per_image'][image] ==
                     old_details['references']['r111'][role][head]['per_image'][image],
                     'Unchanged-image evaluation changed')
    changes = amended_changes(old_gold, new_gold, old_summary, new_summary, old_details, new_details)
    print(json.dumps({'event': 'nominal_completed', 'measurement': {r: {h: {k: new_summary['references']['r111'][r][h]['detection'][k] for k in ('fn', 'duplicate_fp', 'other_fp')} for h in HEADS} for r in ROLES}}), flush=True)
    endpoint_report, endpoint_rows = common_endpoints(new_details, new_gold)
    for record in endpoint_report.values():
        record['definition'] = record['definition'].replace('R111', new_name.upper())
    final_summary, final_details = renamed_results(new_summary, new_details, new_name)
    write(args.output / 'amended-measurements.json', final_summary)
    write(args.output / 'amended-details.json.gz', final_details)
    write(args.output / 'reference-change-outcomes.json', changes)
    write(args.output / 'common-endpoint-analysis.json', endpoint_report)
    write(args.output / 'endpoint-pairs.json.gz', endpoint_rows)
    sensitivity_full, sensitivity_summary = sensitivity_replay(native, new_gold, new_summary, new_details, sensitivity_plan, sensitivity_images)
    write(args.output / 'sensitivity-details.json.gz', sensitivity_full)
    write(args.output / 'sensitivity-summary.json', sensitivity_summary)
    imported_models = sorted(k for k in sys.modules if k.split('.')[0] in {'torch', 'torchvision', 'ultralytics'})
    need(not imported_models, 'Unexpected model module import')
    receipt = {'schema': 'r116-independent-reference-replay-receipt-v1', 'passed': True,
        'protocol_sha256': sha(args.output / 'protocol.json'), 'review_script_sha256': sha(__file__),
        'amended_manifest_sha256': args.amended_manifest_sha256, 'baseline_gate_passed': True,
        'all_80_unchanged_prediction_and_suppression_sets': True, 'all_20_images_evaluated_per_role_head': True,
        'sensitivity_variant_count': 8, 'sensitivity_fresh_image_scores': 64,
        'nominal_fresh_image_scores': 80, 'baseline_frozen_image_scores': 80, 'baseline_scalar_image_scores': 80,
        'before_counts': reference_counts(old_gold), 'after_counts': reference_counts(new_gold),
        'model_modules_imported': imported_models, 'model_forwards': 0, 'native_assignment_calls': 0,
        'optimizer_updates': 0, 'automatic_promotion': False,
        'artifacts': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    write(args.output / 'receipt.json', receipt)
    print(json.dumps({'passed': True, 'mode': 'replay', 'reference': new_name, 'counts': reference_counts(new_gold),
        'measurement': {r: {h: {k: final_summary['references'][new_name][r][h]['detection'][k]
                              for k in ('fn', 'duplicate_fp', 'other_fp')} for h in HEADS} for r in ROLES},
        'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
