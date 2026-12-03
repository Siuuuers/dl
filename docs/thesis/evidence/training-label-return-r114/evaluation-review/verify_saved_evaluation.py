#!/usr/bin/env python3
"""Independent R114 saved-output arithmetic audit. No model imports or calls.

First replay the hash-verified frozen scorer. Then reconstruct all final
suppression, matching, counts, corner outcomes and paired changes with separate
standard-library scalar code. Common-available endpoint comparisons retain
reference image/front/semantic-slot identity, not neural anchor identity.

Set R114_REPO, R114_EVIDENCE and R114_REVIEW_OUTPUT to explicit directories.
The output directory is separate from the location of these review programs.
"""
from __future__ import annotations
import gzip
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True


def environment_path(name):
    value = os.environ.get(name)
    if not value or not value.strip():
        raise SystemExit(f'Set {name} to its directory before running the R114 review; see review.md.')
    return Path(value).expanduser().resolve()


REPO = environment_path('R114_REPO')
RETURN = environment_path('R114_EVIDENCE')
OUT = environment_path('R114_REVIEW_OUTPUT')
ROLES = ('reference', 'candidate')
HEADS = ('one2many', 'one2one')


class NoModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Model import prohibited in saved-output audit: ' + fullname)


sys.meta_path.insert(0, NoModelImports())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def save(name, value):
    (OUT / name).write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))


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


CHECK = {'numeric_values_compared': 0, 'exact_non_numeric_values_compared': 0,
         'maximum_absolute_numeric_difference': 0., 'maximum_difference_path': None}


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    staging = read(RETURN / 'staging.json')
    summary = read(RETURN / 'evaluation/summary.json')
    saved = read(RETURN / 'evaluation/native-predictions.json.gz')
    expected_details = read(RETURN / 'evaluation/details.json.gz')
    source_receipts = {}
    for relative, expected in staging['source_files_sha256'].items():
        actual, archived = sha(REPO / relative), sha(RETURN / 'source' / relative)
        assert actual == expected == archived, relative
        source_receipts[relative] = actual
    ref_dir = RETURN / 'references/r111'
    manifest = read(ref_dir / 'manifest.json')
    assert sha(ref_dir / 'manifest.json') == '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
    gold = {}
    reference_receipts = {}
    for image, record in sorted(manifest['files'].items()):
        path = ref_dir / record['path']
        assert sha(path) == record['sha256']
        reference_receipts[image] = record['sha256']
        gold[image] = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = list(map(float, line.split()))
            assert len(row) == 11 and row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2)
            _, x, y, w, h, lx, ly, lv, rx, ry, rv = row
            gold[image].append({'class_id': 0, 'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
                                'keypoints': [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]})
    sys.path.insert(0, str(REPO / 'scripts'))
    import run_training_labels_r113 as frozen
    assert frozen.read_refs(REPO)['r111'] == gold
    replay_measurement, replay_details = frozen.score_outputs(REPO, saved['predictions'], saved['anchor_ids'])
    assert replay_measurement == summary['measurement'] and replay_details == expected_details
    independent_measurement, independent_details = independent(saved['predictions'], saved['anchor_ids'], gold)
    compare(independent_measurement, summary['measurement'], 'measurement')
    compare(independent_details, expected_details, 'details')
    endpoints, rows = common_endpoints(independent_details, gold)
    save('common-endpoint-analysis.json', endpoints)
    save('endpoint-pairs.json', rows)
    endpoint_bytes = (OUT / 'endpoint-pairs.json').read_bytes()
    (OUT / 'endpoint-pairs.json.gz').write_bytes(gzip.compress(endpoint_bytes, mtime=0))
    changed_fronts = {}
    for head in HEADS:
        indexed = {role: {c['reference_id']: c for c in independent_details['references']['r111'][role][head]['cases']} for role in ROLES}
        identities = set(independent_measurement['paired_changes']['r111'][head]['gained_reference_ids']) | set(independent_measurement['paired_changes']['r111'][head]['lost_reference_ids'])
        changed_fronts[head] = {identity: {role: indexed[role][identity] for role in ROLES} for identity in sorted(identities)}
    save('changed-fronts.json', changed_fronts)
    save('measurements.json', independent_measurement)
    save('source-hashes.json', source_receipts)
    imported_model_modules = sorted(k for k in sys.modules if k.split('.')[0] in {'torch', 'torchvision', 'ultralytics'})
    assert not imported_model_modules
    receipt = {'schema': 'r114-independent-saved-evaluation-review-v1', 'passed': True,
        'source': summary['source'], 'return_head': 'b8afadf45667d936866471ad812a8bdc502f7b69',
        'exact_frozen_measurement_replay': True, 'exact_frozen_details_replay': True,
        'independent_scalar_full_measurement_and_details_check': True,
        'independent_iou_formula': 'direct intersection / (area1 + area2 - intersection)',
        'float_comparison_relative_tolerance': 1e-12, 'float_comparison_absolute_tolerance': 1e-12,
        **CHECK, 'source_files_verified': len(source_receipts), 'reference_files_verified': len(reference_receipts),
        'reference_hashes': reference_receipts, 'images_per_arm_head': len(gold),
        'fronts_per_arm_head': sum(map(len, gold.values())), 'arms': list(ROLES), 'heads': list(HEADS),
        'model_modules_imported': imported_model_modules, 'model_forward_calls': 0, 'optimizer_updates': 0,
        'input_hashes': {name: sha(RETURN / 'evaluation' / name) for name in ('summary.json', 'details.json.gz', 'native-predictions.json.gz')},
        'review_script_sha256': sha(Path(__file__)),
        'scope': 'All 80 final image-output sets; full suppression audits, matches, duplicate owners, unmatched outputs, cases, numeric summaries and paired lists. Dense native stages are audited separately.',
        'artifacts': {name: sha(OUT / name) for name in ('common-endpoint-analysis.json', 'endpoint-pairs.json', 'endpoint-pairs.json.gz', 'changed-fronts.json', 'measurements.json', 'source-hashes.json')},
        'endpoint_pairs_delivery': {'file': 'endpoint-pairs.json.gz', 'compression': 'gzip',
            'bytes': (OUT / 'endpoint-pairs.json.gz').stat().st_size, 'sha256': sha(OUT / 'endpoint-pairs.json.gz'),
            'uncompressed_name': 'endpoint-pairs.json', 'uncompressed_bytes': len(endpoint_bytes),
            'uncompressed_sha256': hashlib.sha256(endpoint_bytes).hexdigest(),
            'verification': 'Verify compressed SHA256, decompress without JSON reserialization, then verify uncompressed SHA256.'}}
    save('receipt.json', receipt)
    print(json.dumps({'passed': True, 'receipt': str(OUT / 'receipt.json'), 'comparisons': CHECK,
                      'common_endpoints': {h: {k: v for k, v in endpoints[h].items() if k != 'per_image'} for h in HEADS}}, indent=2))


if __name__ == '__main__':
    main()
