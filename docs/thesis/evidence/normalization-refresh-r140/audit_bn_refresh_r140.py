"""Audit the fixed R140 BN refresh from sealed evidence; no Torch/model import.

Independently pools copied per-batch BN moments using central-moment merging,
reconstructs clean tensors using OpenCV/NumPy, and recomputes suppression,
matching and corner outcomes from native arrays and authenticated references.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

import cv2
import numpy as np

SOURCE = '88ff5f2c3df5a8a236be558d48700dcacebc3c60'
CORE_SHA = '452b70fc68fb668efd888a2f160819113b677d02d0e737d4073ea639f8c1914c'
PROTOCOL_SHA = '5c9a7ffe17423803fe8172df392456529d708a77136c779ab92f28bf1d7e163d'
STAGING_SHA = 'cf426fddc85e7f37763602f60b04f08beeda69efa39663cb4fd89ccb129547d5'
REFERENCE_SHA = 'db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d'
WEIGHT_SHA = 'd229d6fc8fca7e2686d7783132e46481f300628087a67230b171d5592e81ed01'
PARITY_ARRAYS_SHA = 'a5794523bb2d4b34314b2c5bd2f2b236a0f9c1702fee39c2a7e68872f322cf0d'
PARITY_TRACES_SHA = 'ea1d519c5af3572c5ec6171eecfc11d4fefea76efc2a424f2743626f6a34c41c'

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--execution', type=Path, required=True)
p.add_argument('--evidence', type=Path, required=True)
p.add_argument('--images', type=Path, required=True, help='Directory containing train and val source image folders')
p.add_argument('--weights', type=Path, required=True, help='Original authenticated R127 checkpoint; hashed only, never loaded')
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
checks = Counter()


def need(value, category, detail=''):
    if not value:
        raise AssertionError(category + (': ' + detail if detail else ''))
    checks[category] += 1


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def close(actual, expected, category, rtol=1e-12, atol=1e-12):
    need(np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False), category)


def tensor_hash(array):
    need(array.dtype == np.float32, 'tensor_digest_float32')
    h = hashlib.sha256(str(('torch.float32', tuple(array.shape))).encode())
    h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def image_tensor(entry, split):
    path = a.images / split / Path(entry['image']).name
    need(sha(path) == entry['image_sha256'], 'original_image_bytes', entry['id'])
    bgr = cv2.imread(str(path))
    need(bgr is not None and bgr.shape == (720, 1280, 3) and bgr.dtype == np.uint8, 'original_raster_shape_dtype')
    # Fixed original dimensions imply scale one and exactly eight rows of
    # 114-valued padding above/below under the locked stride-32 letterbox.
    padded = cv2.copyMakeBorder(bgr, 8, 8, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32) / 255
    need(x.shape == (3, 736, 1280), 'independent_input_shape')
    return x


receipt = read(a.execution / 'receipt.json')
need(receipt['status'] == 'completed' and receipt['failure'] is None, 'completed_execution_required')
for name, expected in receipt['output_sha256'].items():
    need(PurePosixPath(name).name == name and sha(a.execution / name) == expected, 'receipt_artifact_hash', name)
plan = read(a.execution / 'plan.json')
protocol = plan['protocol']
seal = read(a.execution / 'candidate-seal.json')
calibration = read(a.execution / 'calibration.json.gz')
results = read(a.execution / 'results.json')
details = read(a.execution / 'details.json.gz')
common_rows = read(a.execution / 'common-corners.json.gz')
need(plan['parent_commit'] == SOURCE and plan['source_sha256']['scripts/refresh_bn_r140.py'] == CORE_SHA,
     'published_execution_source')
need(plan['protocol_sha256'] == PROTOCOL_SHA == sha(a.repo / 'docs/thesis/evidence/normalization-refresh-r140/protocol.json') and
     read(a.repo / 'docs/thesis/evidence/normalization-refresh-r140/protocol.json') == protocol, 'fixed_protocol')
need(protocol['variant_count'] == 1 and protocol['checkpoint_sha256'] == WEIGHT_SHA and
     protocol['staging_sha256'] == STAGING_SHA, 'single_fixed_candidate_identity')
need(sha(a.weights) == WEIGHT_SHA, 'original_checkpoint_bytes_no_model_load')
need(sha(a.evidence / 'evaluation/native-stage-arrays.npz') == PARITY_ARRAYS_SHA and
     sha(a.evidence / 'evaluation/traces.json') == PARITY_TRACES_SHA, 'authenticated_historical_native_evidence')
for path, expected in plan['source_sha256'].items():
    need(not PurePosixPath(path).is_absolute() and '..' not in PurePosixPath(path).parts and
         sha(a.repo / path) == expected, 'source_closure_bytes', path)
need(seal['source_sha256'] == plan['source_sha256'] and seal['plan_sha256'] == sha(a.execution / 'plan.json') and
     seal['statistics_sha256'] == sha(a.execution / 'candidate-bn-statistics.npz') and
     seal['calibration_sha256'] == sha(a.execution / 'calibration.json.gz'), 'candidate_seal_artifact_bindings')
need(seal['candidate_dev_forwards_so_far'] == 0 and seal['reference_labels_read_by_runner'] is False and
     results['candidate_seal_sha256'] == sha(a.execution / 'candidate-seal.json'), 'pre_development_seal_record')
need(datetime.fromisoformat(plan['created_at_utc']) <= datetime.fromisoformat(seal['created_at_utc']), 'plan_precedes_seal')
need(receipt['runtime'] == plan['runtime'] and receipt['optimizer_updates'] == receipt['backward_calls'] == 0,
     'recorded_runtime_and_no_optimization')
calls = ([{'phase': 'baseline', 'shape': [1, 3, 736, 1280]}] * 20 +
         [{'phase': 'calibration', 'shape': [4, 3, 736, 1280]}] * 35 +
         [{'phase': 'calibration', 'shape': [2, 3, 736, 1280]}] +
         [{'phase': 'candidate', 'shape': [1, 3, 736, 1280]}] * 20)
need(receipt['forward_calls'] == calls and receipt['actual_forward_calls'] == protocol['planned_forward_calls'] == 76,
     'complete_forward_ledger')
need(sha(a.evidence / 'staging.json') == STAGING_SHA, 'authenticated_r127_staging')
staging = read(a.evidence / 'staging.json')
entries = staging['roles']['candidate']
train = sorted((x for x in entries if x['split'] == 'train'), key=lambda x: x['id'])
dev = sorted((x for x in entries if x['split'] == 'val'), key=lambda x: x['id'])
need(len(train) == 142 and len(dev) == 20 and not ({x['id'] for x in train} & {x['id'] for x in dev}) and
     'frame_0127' not in {x['id'] for x in train}, 'fixed_train_only_cohort')
for split, selected in (('train', train), ('dev', dev)):
    need(plan[split] == [{'id': x['id'], 'image_sha256': x['image_sha256']} for x in selected], 'plan_cohort_hashes')
need(calibration['train_order'] == [x['id'] for x in train] and calibration['images'] == 142 and
     calibration['status'] == 'complete' and calibration['source_split'] == 'train' and
     calibration['batch_sizes'] == [4] * 35 + [2] and calibration['batches'] == 36 and
     calibration['bn_layers'] == 126 and calibration['dev_images_read'] == 0 and
     calibration['labels_read'] is False and calibration['optimizer_updates'] == calibration['parameter_updates'] == 0,
     'calibration_scope_and_coverage')
need(results['reference'] == 'r116' and results['images'] == 20 and results['fronts'] == 666 and
     results['application_promotion'] is False and results['reused_development_only'] is True, 'development_only_result_scope')
need(calibration['non_running_state_unchanged'] and calibration['module_flags_momentum_counters_restored'] and
     calibration['non_running_state_sha256_before'] == calibration['non_running_state_sha256_after'],
     'recorded_allowlisted_state_change_guard')
for index, row in enumerate(calibration['batches_ledger']):
    expected = train[index * 4:index * 4 + 4]
    need(row['index'] == index and row['image_ids'] == [x['id'] for x in expected], 'exact_calibration_batch_membership')
    x = np.stack([image_tensor(entry, 'train') for entry in expected])
    need(row['input_shape'] == list(x.shape) and tensor_hash(x) == row['input_sha256'], 'independent_train_input_tensor_hash')
    del x

pooling_rows = []
with np.load(a.execution / 'original-bn-statistics.npz', allow_pickle=False) as original, \
     np.load(a.execution / 'candidate-bn-statistics.npz', allow_pickle=False) as candidate_stats:
    expected_keys = {row['name'] + suffix for row in calibration['layers'] for suffix in ('.running_mean', '.running_var')}
    need(len(calibration['layers']) == 126 and len(expected_keys) == 252 and
         set(original.files) == set(candidate_stats.files) == expected_keys, 'exact_bn_statistics_inventory')
    for layer in calibration['layers']:
        name, channels = layer['name'], layer['channels']
        batches = layer['batch_moments']
        need(len(batches) == layer['calls'] == len(layer['input_shapes']) == len(layer['batch_elements']) == 36,
             'every_bn_visited_once_per_batch')
        total, mean, m2 = 0, np.zeros(channels, dtype=np.float64), np.zeros(channels, dtype=np.float64)
        origin = np.asarray(batches[0]['mean'], dtype=np.float64)
        shifted_first, shifted_second = np.zeros(channels, dtype=np.float64), np.zeros(channels, dtype=np.float64)
        for index, batch in enumerate(batches):
            n = batch['elements_per_channel']
            shape = layer['input_shapes'][index]
            mu = np.asarray(batch['mean'], dtype=np.float64)
            unbiased = np.asarray(batch['native_unbiased_variance'], dtype=np.float64)
            need(shape[0] == (4 if index < 35 else 2) and shape[1] == channels and
                 n == math.prod(shape) // channels == layer['batch_elements'][index] and n > 1,
                 'native_per_layer_scalar_count')
            need(mu.shape == unbiased.shape == (channels,) and np.isfinite(mu).all() and
                 np.isfinite(unbiased).all() and (unbiased >= 0).all(), 'native_moment_finiteness')
            # Independent weighted central-moment merge; no call to estimator code.
            delta = mu - mean
            combined = total + n
            m2 = m2 + (n - 1) * unbiased + delta * delta * (total * n / combined)
            mean = mean + delta * (n / combined)
            total = combined
            # Secondary reproduction of the declared shifted representation for
            # raw-min/clamp diagnostics, independently in NumPy.
            shifted = mu - origin
            shifted_first += shifted * n
            shifted_second += (unbiased * ((n - 1) / n) + shifted * shifted) * n
        variance = m2 / total
        need(total == layer['elements_per_channel'] and layer['batch_elements'][-1] * 2 == layer['batch_elements'][0] and
             all(n == layer['batch_elements'][0] for n in layer['batch_elements'][:-1]), 'exact_final_half_batch_weight')
        close(mean, layer['pooled_mean_float64'], 'independent_central_merge_mean')
        close(variance, layer['pooled_population_variance_float64'], 'independent_central_merge_variance')
        shift, second = shifted_first / total, shifted_second / total
        raw_variance = second - shift * shift
        tolerance = 64 * np.finfo(np.float64).eps * (np.abs(second) + shift * shift + 1)
        close(raw_variance.min(), layer['raw_pooled_variance_min'], 'raw_pooled_variance_min_replay')
        close(tolerance.max(), layer['roundoff_tolerance_max'], 'roundoff_guard_replay', atol=0)
        need(int((raw_variance < 0).sum()) == layer['clamped_negative_channels'] and
             np.all(raw_variance >= -tolerance), 'clamp_count_and_predeclared_tolerance')
        selected_mean = (origin + shift).astype(np.float32)
        selected_variance = np.maximum(raw_variance, 0).astype(np.float32)
        need(np.array_equal(selected_mean, candidate_stats[name + '.running_mean']) and
             np.array_equal(selected_variance, candidate_stats[name + '.running_var']),
             'selected_shifted_estimator_fp32_buffers_bit_exact', name)
        exact_mean = np.array_equal(mean.astype(np.float32), candidate_stats[name + '.running_mean'])
        exact_variance = np.array_equal(variance.astype(np.float32), candidate_stats[name + '.running_var'])
        need(exact_variance, 'independent_central_merge_fp32_variance_bit_exact', name)
        # A mathematically exact FP32 midpoint can be approached from opposite
        # sides by two FP64 summation orders. Prove every mean discrepancy is
        # such a tie using exact rational arithmetic, rather than widening an
        # arbitrary floating-point tolerance or calling the casts identical.
        midpoint_ties = []
        central_mean32 = mean.astype(np.float32)
        for channel in np.flatnonzero(central_mean32 != selected_mean):
            exact = sum(Fraction.from_float(batch['mean'][channel]) * batch['elements_per_channel']
                        for batch in batches) / total
            left, right = sorted((float(central_mean32[channel]), float(selected_mean[channel])))
            midpoint = (Fraction.from_float(left) + Fraction.from_float(right)) / 2
            need(exact == midpoint and float(np.nextafter(np.float32(left), np.float32(right))) == right,
                 'central_mean_cast_discrepancy_is_exact_rational_fp32_midpoint', name)
            midpoint_ties.append({'channel': int(channel), 'central_merge_fp32': float(central_mean32[channel]),
                                  'selected_shifted_fp32': float(selected_mean[channel]),
                                  'exact_weighted_mean': float(exact), 'adjacent_float32_midpoint': True})
        changed_buffers = 0
        for suffix, field in (('.running_mean', 'mean'), ('.running_var', 'variance')):
            old, new = original[name + suffix], candidate_stats[name + suffix]
            need(old.shape == new.shape == (channels,) and old.dtype == new.dtype == np.float32 and
                 tensor_hash(old) == layer[field + '_before_sha256'] and
                 tensor_hash(new) == layer[field + '_after_sha256'], 'numeric_bn_array_hash_binding')
            changed_buffers += not np.array_equal(old, new)
        pooling_rows.append({'name': name, 'channels': channels, 'scalar_values_per_channel': total,
            'first_batch_values': layer['batch_elements'][0], 'last_batch_values': layer['batch_elements'][-1],
            'changed_buffers': int(changed_buffers), 'selected_shifted_fp32_exact': True,
            'central_merge_fp32_exact': exact_mean and exact_variance,
            'central_merge_mean_midpoint_ties': midpoint_ties,
            'central_merge_mean_max_abs_difference': float(np.max(np.abs(mean - layer['pooled_mean_float64']))),
            'central_merge_variance_max_abs_difference': float(np.max(np.abs(variance - layer['pooled_population_variance_float64']))),
            'raw_pooled_variance_min': layer['raw_pooled_variance_min'],
            'clamped_negative_channels': layer['clamped_negative_channels']})


def iou(first, second):
    overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1]))
    if overlap == 0:
        return 0.0
    area1, area2 = (first[2] - first[0]) * (first[3] - first[1]), (second[2] - second[0]) * (second[3] - second[1])
    # Same mathematical IoU with direct union, independently of the producer's
    # scaled-division implementation. There are no ambiguous threshold ties.
    return overlap / (area1 + area2 - overlap)


def predictions_from_arrays(arrays, identity, floor=.25):
    prefix = 'candidate/one2one/' + identity
    decoded, pool, stage = (arrays[prefix + '/' + key] for key in ('decoded', 'pool_anchor_ids', 'stage_input'))
    need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(), 'native_decoded_shape_finite')
    need(pool.shape == (300,) and len(set(pool.tolist())) == 300 and
         decoded[0, 4, pool].min() >= np.delete(decoded[0, 4], pool).max(), 'valid_native_top300')
    rows = np.concatenate((decoded[0, :4, pool], decoded[0, 4, pool, None],
                           np.zeros((300, 1), dtype=np.float32), decoded[0, 5:, pool]), axis=1)
    need(stage.shape == (1, 300, 12) and np.array_equal(rows, stage[0]), 'native_stage_reconstruction')
    mask = rows[:, 4] > floor
    native_ids = pool[mask].tolist()
    mapped = rows[mask].copy()
    mapped[:, [1, 3, 7, 10]] -= np.float32(8)
    mapped[:, [0, 2, 6, 9]] = mapped[:, [0, 2, 6, 9]].clip(0, 1280)
    mapped[:, [1, 3, 7, 10]] = mapped[:, [1, 3, 7, 10]].clip(0, 720)
    records = [{'class_id': int(row[5]), 'bbox_xyxy': row[:4].tolist(), 'confidence': float(row[4]),
                'keypoints': row[6:].reshape(2, 3).tolist()} for row in mapped]
    keep, suppressed = [], []
    for index in sorted(range(len(records)), key=lambda j: (-records[j]['confidence'], j)):
        owner = next((j for j in keep if iou(records[index]['bbox_xyxy'], records[j]['bbox_xyxy']) > .5), None)
        if owner is None:
            keep.append(index)
        else:
            suppressed.append((index, owner))
    return {'native_predictions': records, 'native_anchor_ids': native_ids,
            'predictions': [records[j] for j in keep], 'final_anchor_ids': [native_ids[j] for j in keep],
            'keep': keep, 'suppressed': suppressed}


gold = {}
reference_root = a.evidence / 'references/r116'
need(sha(reference_root / 'manifest.json') == REFERENCE_SHA, 'reference_manifest_hash')
manifest = read(reference_root / 'manifest.json')
need(sorted(manifest['files']) == [x['id'] for x in dev], 'reference_image_membership')
for identity, entry in sorted(manifest['files'].items()):
    path = reference_root / entry['path']
    need(path.resolve().is_relative_to(reference_root.resolve()) and sha(path) == entry['sha256'], 'reference_label_bytes')
    need(entry['image_sha256'] == next(x['image_sha256'] for x in dev if x['id'] == identity), 'reference_original_image_binding')
    objects = []
    for line in path.read_text().splitlines():
        row = [float(x) for x in line.split()]
        need(len(row) == 11 and row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2), 'reference_row_contract')
        cx, cy, w, h = row[1:5]
        objects.append({'box': [(cx - w / 2) * 1280, (cy - h / 2) * 720, (cx + w / 2) * 1280, (cy + h / 2) * 720],
                        'points': [[row[5] * 1280, row[6] * 720, row[7]], [row[8] * 1280, row[9] * 720, row[10]]]})
    gold[identity] = objects
need(sum(map(len, gold.values())) == 666 and sum(p[2] == 2 for rows in gold.values() for row in rows for p in row['points']) == 1226,
     'fixed_reference_front_and_endpoint_denominators')


def valid_point(point):
    return all(math.isfinite(x) for x in point) and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5


def score(role, reconstructed):
    totals, pairs, groups = Counter(), Counter(), {str(n): Counter(fronts=0, matched=0) for n in (0, 1, 2)}
    cases, endpoints, per_image, extra_ids = {}, {}, {}, []
    for identity, targets in gold.items():
        values = reconstructed[identity]['predictions']
        anchors = reconstructed[identity]['final_anchor_ids']
        available = set(range(len(targets)))
        matches = []
        for pi in sorted(range(len(values)), key=lambda j: (-values[j]['confidence'], j)):
            box = values[pi]['bbox_xyxy']
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            eligible = [(iou(box, targets[gi]['box']), gi) for gi in available if iou(box, targets[gi]['box']) >= .5]
            if eligible:
                overlap, gi = min(eligible, key=lambda item: (-item[0], item[1]))
                available.remove(gi)
                matches.append({'gold_index': gi, 'prediction_index': pi, 'iou': overlap})
        owners = {match['gold_index']: match['prediction_index'] for match in matches}
        matched_predictions = set(owners.values())
        unmatched = [j for j in range(len(values)) if j not in matched_predictions]
        duplicate = [pi for pi in unmatched if any(iou(values[pi]['bbox_xyxy'], targets[gi]['box']) >= .5 for gi in owners)]
        expected = details[role]['per_image'][identity]
        need([(m['gold_index'], m['prediction_index']) for m in matches] ==
             [(m['gold_index'], m['prediction_index']) for m in expected['matches']] and
             sorted(available) == expected['unmatched_gold_indices'] and unmatched == expected['unmatched_prediction_indices'] and
             duplicate == expected['duplicate_prediction_indices'], 'independent_matching_and_duplicate_identity')
        image_count = {'gold_count': len(targets), 'prediction_count': len(values), 'tp': len(matches),
                       'fn': len(available), 'fp': len(unmatched), 'duplicate_fp': len(duplicate), 'other_fp': len(unmatched) - len(duplicate)}
        for key, number in image_count.items():
            need(expected[key] == number, 'independent_per_image_count')
            totals[key] += number
        totals['empty_image_outputs'] += len(values) if not targets else 0
        totals['invalid_outputs'] += sum(p['bbox_xyxy'][2] <= p['bbox_xyxy'][0] or p['bbox_xyxy'][3] <= p['bbox_xyxy'][1] for p in values)
        for pi in unmatched:
            extra_ids.append({'image': identity, 'anchor': anchors[pi], 'category': 'duplicate' if pi in duplicate else 'other'})
        for gi, target in enumerate(targets):
            reference_id = identity + '/R' + str(gi + 1).zfill(3)
            pi = owners.get(gi)
            prediction = values[pi] if pi is not None else None
            known = sum(point[2] == 2 for point in target['points'])
            groups[str(known)]['fronts'] += 1
            groups[str(known)]['matched'] += prediction is not None
            outcomes = []
            for slot, point in enumerate(target['points']):
                if point[2] != 2:
                    continue
                current = prediction['keypoints'][slot] if prediction is not None else None
                ok = current is not None and valid_point(current)
                error = math.hypot(current[0] - point[0], current[1] - point[1]) if ok else None
                if ok:
                    endpoints[reference_id + '/K' + str(slot)] = error
                outcomes.append({'slot': slot, 'available': ok, 'error_px': error, 'within5': ok and error <= 5, 'within10': ok and error <= 10})
            complete = known == 2
            usable = prediction is not None and all(valid_point(point) for point in prediction['keypoints'])
            maximum = max(math.hypot(point[0] - pred[0], point[1] - pred[1]) for point, pred in zip(target['points'], prediction['keypoints'])) if complete and usable else None
            state = {'detected': prediction is not None, 'complete_reference': complete,
                     'maximum_corner_error_px': maximum, 'within5': maximum is not None and maximum <= 5,
                     'within10': maximum is not None and maximum <= 10, 'anchor': anchors[pi] if pi is not None else None,
                     'known_corner_outcomes': outcomes if pi is not None else []}
            cases[reference_id] = state
            if complete:
                pairs['eligible'] += 1
                pairs['missed_box'] += prediction is None
                pairs['returned_pairs'] += maximum is not None
                pairs['matched_pair_unavailable'] += prediction is not None and maximum is None
                pairs['within5'] += state['within5']
                pairs['within10'] += state['within10']
        per_image[identity] = image_count
    pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
    reported = results['measurements'][role]
    for key in ('gold_count', 'prediction_count', 'tp', 'fn', 'fp', 'duplicate_fp', 'other_fp'):
        need(totals[key] == reported['detection'][key], 'independent_total_count')
    need(dict(pairs) == reported['pairs'] and {k: dict(v) for k, v in groups.items()} == reported['known_corner_groups'],
         'independent_corner_pairs_and_visibility_groups')
    need(totals['empty_image_outputs'] == reported['empty_image_outputs'] and
         totals['invalid_outputs'] == reported['invalid_outputs'] and len(endpoints) == reported['detection']['returned_endpoints'] and
         1226 - len(endpoints) == reported['detection']['missing_endpoints'], 'independent_endpoint_and_empty_counts')
    errors = np.asarray(list(endpoints.values()), dtype=np.float64)
    if len(errors):
        close(np.median(errors), reported['detection']['conditional_median_error_px'], 'independent_conditional_median')
        close(np.percentile(errors, 95), reported['detection']['conditional_p95_error_px'], 'independent_conditional_p95')
    else:
        need(reported['detection']['conditional_median_error_px'] is None and
             reported['detection']['conditional_p95_error_px'] is None, 'empty_conditional_quantiles')
    for case in details[role]['cases']:
        independent = cases[case['reference_id']]
        for field, value in independent.items():
            if field == 'known_corner_outcomes':
                need(value == case[field], 'independent_known_corner_outcome')
            elif field == 'maximum_corner_error_px' and value is not None:
                close(value, case[field], 'independent_pair_error')
            else:
                need(value == case[field], 'independent_reference_case')
    return {'totals': dict(totals), 'pairs': dict(pairs), 'groups': {k: dict(v) for k, v in groups.items()},
            'cases': cases, 'endpoints': endpoints, 'per_image': per_image, 'extras': extra_ids}


observations = {}
parity = read(a.execution / 'baseline-parity.json')
need(parity['passed'] and len(parity['images']) == 20, 'all_twenty_baseline_parities')
saved_traces = read(a.evidence / 'evaluation/traces.json')
native_parity = []
with np.load(a.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as historical:
    reconstructed_historical = {}
    for role in ('baseline', 'candidate'):
        exported = read(a.execution / (role + '-predictions.json.gz'))
        traces = read(a.execution / (role + '-traces.json'))
        need([x['image'] for x in traces] == [x['id'] for x in dev], 'development_trace_membership')
        reconstructed = {}
        with np.load(a.execution / (role + '-arrays.npz'), allow_pickle=False) as arrays:
            need(len(arrays.files) == 60, 'complete_native_array_inventory')
            for entry, trace in zip(dev, traces, strict=True):
                identity = entry['id']
                x = image_tensor(entry, 'val')[None]
                input_sha = hashlib.sha256(x.tobytes()).hexdigest()
                original_trace = next(t for t in saved_traces if t['role'] == 'candidate' and t['head'] == 'one2one' and t['image_id'] == identity)
                need(input_sha == trace['input_tensor_sha256'] == original_trace['input_tensor_sha256'], 'independent_dev_input_tensor_hash')
                row = reconstructed[identity] = predictions_from_arrays(arrays, identity)
                for key in ('predictions', 'native_predictions', 'final_anchor_ids', 'native_anchor_ids'):
                    need(row[key] == exported[identity][key], 'independent_postprocessing_exact')
                suppression = exported[identity]['suppression']
                need(row['keep'] == suppression['retained_native_prediction_indices'] and
                     row['suppressed'] == [(r['native_prediction_index'], r['suppressor_native_prediction_index']) for r in suppression['postclip_050_suppressed']],
                     'independent_suppression_identity')
                decoded = arrays['candidate/one2one/' + identity + '/decoded']
                need(hashlib.sha256(decoded.tobytes()).hexdigest() == trace['decoded_sha256'], 'export_array_trace_hash')
                if role == 'baseline':
                    saved = historical['candidate/one2one/' + identity + '/decoded']
                    need(hashlib.sha256(saved.tobytes()).hexdigest() == original_trace['full_decoded_sha256'], 'historical_decoded_trace_hash')
                    coordinate = float(np.abs(decoded[:, [0, 1, 2, 3, 5, 6, 8, 9]] - saved[:, [0, 1, 2, 3, 5, 6, 8, 9]]).max())
                    probability = float(np.abs(decoded[:, [4, 7, 10]] - saved[:, [4, 7, 10]]).max())
                    need(coordinate <= .05 and probability <= 1e-4, 'unchanged_baseline_numerical_bounds')
                    for floor in (.25, .10):
                        now, old = predictions_from_arrays(arrays, identity, floor), predictions_from_arrays(historical, identity, floor)
                        need(np.array_equal(decoded[:, 4] > floor, saved[:, 4] > floor) and
                             now['native_anchor_ids'] == old['native_anchor_ids'] and now['final_anchor_ids'] == old['final_anchor_ids'],
                             'baseline_admission_and_anchor_order_exact')
                    reconstructed_historical[identity] = predictions_from_arrays(historical, identity)
                    native_parity.append({'image': identity, 'coordinate_max_abs_px': coordinate, 'probability_max_abs': probability})
        observations[role] = score(role, reconstructed)

before, after = observations['baseline'], observations['candidate']
need(sha(a.evidence / 'evaluation/summary.json') == protocol['qualification']['archived_summary_sha256'] and
     sha(a.evidence / 'evaluation/details.json.gz') == protocol['qualification']['archived_details_sha256'],
     'authenticated_historical_measured_outcomes')
old_details = read(a.evidence / 'evaluation/details.json.gz')['references']['r116']['candidate']['one2one']
need([(row['reference_id'], row['detected'], row['anchor']) for row in old_details['cases']] ==
     [(row['reference_id'], row['detected'], row['anchor']) for row in details['baseline']['cases']],
     'historical_baseline_matched_identities_and_anchors')
gained = sorted(k for k in before['cases'] if not before['cases'][k]['detected'] and after['cases'][k]['detected'])
lost = sorted(k for k in before['cases'] if before['cases'][k]['detected'] and not after['cases'][k]['detected'])
need(gained == results['changes']['gained'] and lost == results['changes']['lost'], 'independent_gained_lost_fronts')
pair_changes = {str(n): {'gained': sorted(k for k in before['cases'] if not before['cases'][k]['within' + str(n)] and after['cases'][k]['within' + str(n)]),
                       'lost': sorted(k for k in before['cases'] if before['cases'][k]['within' + str(n)] and not after['cases'][k]['within' + str(n)])}
                for n in (5, 10)}
need(pair_changes == results['changes']['pair_changes'], 'independent_pair_gains_losses')
old_endpoints, new_endpoints = before['endpoints'], after['endpoints']
shared = sorted(old_endpoints.keys() & new_endpoints.keys())
need([row['endpoint_id'] for row in common_rows] == shared, 'independent_common_endpoint_membership')
for row in common_rows:
    key = row['endpoint_id']
    close(row['baseline_error_px'], old_endpoints[key], 'common_endpoint_baseline_error')
    close(row['candidate_error_px'], new_endpoints[key], 'common_endpoint_candidate_error')
    close(row['difference_px'], new_endpoints[key] - old_endpoints[key], 'common_endpoint_paired_difference')
need(results['common_corners']['availability_gained'] == sorted(new_endpoints.keys() - old_endpoints.keys()) and
     results['common_corners']['availability_lost'] == sorted(old_endpoints.keys() - new_endpoints.keys()), 'endpoint_availability_change')
for role, endpoint_errors in (('baseline', old_endpoints), ('candidate', new_endpoints)):
    errors = np.asarray([endpoint_errors[key] for key in shared], dtype=np.float64)
    reported = results['common_corners'][role + '_common']
    need(reported['count'] == len(shared), 'common_corner_summary_count')
    for key, function in (('median_px', np.median), ('mean_px', np.mean), ('p95_px', lambda values: np.percentile(values, 95))):
        if len(errors):
            close(function(errors), reported[key], 'independent_common_corner_summary')
        else:
            need(reported[key] is None, 'empty_common_corner_summary')
need(before['totals']['tp'] == 659 and before['totals']['fn'] == 7 and before['totals']['fp'] == 19, 'historical_baseline_count')
need('torch' not in sys.modules and 'ultralytics' not in sys.modules, 'no_torch_ultralytics_model_import')

report = {'schema': 'r140-independent-bn-refresh-execution-audit-v1', 'status': 'pass', 'executed_source': SOURCE,
    'protocol_sha256': PROTOCOL_SHA, 'execution_receipt_sha256': sha(a.execution / 'receipt.json'),
    'candidate_seal_sha256': sha(a.execution / 'candidate-seal.json'),
    'audit_script_sha256': sha(Path(__file__)), 'checks_passed': sum(checks.values()), 'check_categories': dict(sorted(checks.items())),
    'audit_runtime': {'numpy': np.__version__, 'cv2': cv2.__version__},
    'scope': {'model_imports': 0, 'model_forwards': 0, 'optimizer_updates': 0,
              'original_pixels_decoded_for_tensor_hash_replay': True, 'full_checkpoint_state_independently_loaded': False,
              'non_running_state_equality_checked_as_producer_guard_record': True,
              'recorded_forward_calls': 76, 'recognition_scope': 'reused development only'},
    'bn_moment_replay': {'layers': pooling_rows, 'selected_estimator_all_fp32_buffers_bit_exact': True,
        'independent_central_merge_all_fp32_variances_bit_exact': True,
        'central_merge_mean_float32_midpoint_ties': sum(len(row['central_merge_mean_midpoint_ties']) for row in pooling_rows),
        'changed_statistics_buffers': sum(row['changed_buffers'] for row in pooling_rows),
        'total_channels': sum(row['channels'] for row in pooling_rows),
        'minimum_raw_pooled_variance': min(row['raw_pooled_variance_min'] for row in pooling_rows),
        'clamped_channels': sum(row['clamped_negative_channels'] for row in pooling_rows),
        'independent_estimator': 'FP64 weighted central-moment merge; final population denominator; native batch Bessel correction removed',
        'fp64_comparison_tolerance': {'relative': 1e-12, 'absolute': 1e-12}},
    'baseline_parity': native_parity,
    'independent_measurements': {role: {k: value for k, value in obs.items() if k not in ('cases', 'endpoints')}
                                 for role, obs in observations.items()},
    'changes': {'gained': gained, 'lost': lost, 'pair_changes': pair_changes,
                'common_endpoints': len(shared), 'endpoint_availability_gained': sorted(new_endpoints.keys() - old_endpoints.keys()),
                'endpoint_availability_lost': sorted(old_endpoints.keys() - new_endpoints.keys())},
    'decision': {'predeclared_detection_success': after['totals']['fn'] <= before['totals']['fn'] and
                 after['totals']['fp'] <= before['totals']['fp'] and
                 (after['totals']['fn'] < before['totals']['fn'] or after['totals']['fp'] < before['totals']['fp']),
                 'automatic_promotion': False},
}
a.output.parent.mkdir(parents=True, exist_ok=True)
encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n'
if a.output.exists():
    need(a.output.read_text() == encoded, 'existing_identical_audit_preserved')
else:
    a.output.write_text(encoded)
print(json.dumps({'status': report['status'], 'checks_passed': report['checks_passed'],
                  'measurements': {role: obs['totals'] for role, obs in observations.items()},
                  'gained': gained, 'lost': lost, 'output': str(a.output)}, indent=2))
