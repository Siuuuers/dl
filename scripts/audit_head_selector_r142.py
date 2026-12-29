"""Independently replay the R142 selector evidence without detector or helper fits."""
from __future__ import annotations

import math
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import json
from pathlib import Path
import sys


class NoModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics', 'sklearn'}:
            raise RuntimeError('Model execution prohibited in this independent audit: ' + fullname)


sys.meta_path.insert(0, NoModel())
sys.dont_write_bytecode = True
import numpy as np

CHECKS = Counter()
MAXIMA = Counter()


def require(condition, message, group='integrity'):
    if not condition:
        raise AssertionError(message)
    CHECKS[group] += 1


def close(value, expected, message, tolerance=1e-12, group='numerical'):
    error = abs(float(value) - float(expected))
    require(math.isfinite(error) and error <= tolerance, message + f' (absolute difference {error})', group)
    MAXIMA[group] = max(MAXIMA[group], error)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def checked(path, digest):
    require(Path(path).is_file() and sha(path) == digest, 'Hash binding differs: ' + Path(path).name)
    return Path(path)


def parse_labels(path):
    result = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = [float(x) for x in line.split()]
        require(len(row) == 11 and all(math.isfinite(v) for v in row)
                and row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2), 'Invalid reference row', 'labels')
        require(row[3] > 0 and row[4] > 0, 'Invalid reference geometry', 'labels')
        result.append({'class_id': 0,
            'bbox_xyxy': [(row[1] - row[3] / 2) * 1280, (row[2] - row[4] / 2) * 720,
                          (row[1] + row[3] / 2) * 1280, (row[2] + row[4] / 2) * 720],
            'keypoints': [[row[5] * 1280, row[6] * 720, int(row[7])],
                          [row[8] * 1280, row[9] * 720, int(row[10])]]})
    return result


def inverse_rows(rows):
    result = []
    for row in rows:
        value = list(row)
        for index in (1, 3, 7, 10):
            value[index] = np.float32(value[index] - np.float32(8))
        for index in (0, 2, 6, 9):
            value[index] = max(0., min(1280., float(value[index])))
        for index in (1, 3, 7, 10):
            value[index] = max(0., min(720., float(value[index])))
        result.append({'class_id': int(value[5]), 'confidence': float(value[4]),
            'bbox_xyxy': [float(x) for x in value[:4]],
            'keypoints': [[float(x) for x in value[6:9]], [float(x) for x in value[9:12]]]})
    return result


def valid_box(record):
    box = record['bbox_xyxy']
    return (len(box) == 4 and all(math.isfinite(v) for v in box)
            and box[2] > box[0] and box[3] > box[1])


def overlap(a, b):
    area = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if not area:
        return 0.0
    denominator = ((a[2] - a[0]) * (a[3] - a[1])
                   + (b[2] - b[0]) * (b[3] - b[1]) - area)
    return area / denominator


def clipped_logit(value):
    probability = min(1 - 1e-6, max(1e-6, float(value)))
    return math.log(probability) - math.log1p(-probability)


def features(alternate, pool, primary, width=1280, height=720):
    matrix, support_indices = [], []
    for proposal in alternate:
        box = proposal['bbox_xyxy']
        agreements = [(float(p['confidence']) * overlap(box, p['bbox_xyxy']), i)
                      for i, p in enumerate(pool)]
        best = max(agreements, key=lambda row: (row[0], -row[1])) if agreements else (0.0, None)
        if best[0] == 0:
            score, iou, ratio_w, ratio_h, index = 0.0, 0.0, 0.0, 0.0, None
        else:
            index = best[1]
            support = pool[index]
            other = support['bbox_xyxy']
            score = float(support['confidence'])
            iou = overlap(box, other)
            ratio_w = math.log(max(box[2] - box[0], 1e-6) / max(other[2] - other[0], 1e-6))
            ratio_h = math.log(max(box[3] - box[1], 1e-6) / max(other[3] - other[1], 1e-6))
        edge = min(box[0] / width, box[1] / height,
                   (width - box[2]) / width, (height - box[3]) / height)
        accepted_overlap = max((overlap(box, p['bbox_xyxy']) for p in primary), default=0.0)
        matrix.append([clipped_logit(proposal['confidence']), clipped_logit(score),
                       iou, best[0], ratio_w, ratio_h, edge, accepted_overlap])
        support_indices.append(index)
    return matrix, support_indices


def targets(alternate, references, anchors):
    rows = []
    by_reference = {}
    for index, proposal in enumerate(alternate):
        if not valid_box(proposal):
            rows.append({'index': index, 'eligible': [], 'maximum_iou': None,
                         'label': None, 'category': 'invalid_geometry'})
            continue
        ious = [overlap(proposal['bbox_xyxy'], r['bbox_xyxy'])
                if proposal['class_id'] == r['class_id'] else 0.0 for r in references]
        eligible = [i for i, value in enumerate(ious) if value >= .5]
        greatest = max(ious, default=0.0)
        row = {'index': index, 'eligible': eligible, 'maximum_iou': greatest,
               'label': None, 'category': None}
        if not eligible:
            row.update(label=0, category='zero_overlap' if greatest == 0 else 'partial_overlap')
        elif len(eligible) > 1:
            row['category'] = 'ambiguous_ownership'
        else:
            by_reference.setdefault(eligible[0], []).append(index)
        rows.append(row)
    for indices in by_reference.values():
        best = min(indices, key=lambda index: (-rows[index]['maximum_iou'],
                     -float(alternate[index]['confidence']), int(anchors[index])))
        for index in indices:
            rows[index].update(label=1 if index == best else None,
                category='adequate' if index == best else 'duplicate')
    return rows


def admit(primary, primary_ids, alternate, alternate_ids, margins, threshold):
    output = list(primary)
    identities = [('one2one', int(anchor)) for anchor in primary_ids]
    accepted, blocked = [], []
    if threshold is None:
        return output, identities, accepted, blocked
    for index in sorted([i for i, row in enumerate(alternate) if valid_box(row) and margins[i] is not None], key=lambda i: (
            -float(margins[i]), -float(alternate[i]['confidence']), int(alternate_ids[i]))):
        if margins[index] < threshold:
            continue
        proposal = alternate[index]
        conflicts = [j for j, prior in enumerate(output)
                     if overlap(proposal['bbox_xyxy'], prior['bbox_xyxy']) > .5]
        if conflicts:
            blocked.append({'index': index, 'conflicts': conflicts})
        else:
            accepted.append(index)
            output.append(proposal)
            identities.append(('one2many', int(alternate_ids[index])))
    return output, identities, accepted, blocked


def match(references, predictions, width=1280, height=720):
    unmatched = set(range(len(references)))
    pairs = []
    for index in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i)):
        eligible = [(overlap(predictions[index]['bbox_xyxy'], references[gi]['bbox_xyxy']), gi)
                    for gi in unmatched if predictions[index]['class_id'] == references[gi]['class_id']]
        eligible = [row for row in eligible if row[0] >= .5]
        if eligible:
            iou, gi = min(eligible, key=lambda row: (-row[0], row[1]))
            pairs.append({'gold_index': gi, 'prediction_index': index, 'iou': iou})
            unmatched.remove(gi)
    found = {p['gold_index'] for p in pairs}
    used = {p['prediction_index'] for p in pairs}
    extras = [i for i in range(len(predictions)) if i not in used]
    duplicates = [i for i in extras if any(predictions[i]['class_id'] == references[g]['class_id']
                  and overlap(predictions[i]['bbox_xyxy'], references[g]['bbox_xyxy']) >= .5 for g in found)]
    endpoint_errors = {}
    pair_counts = {'5': 0, '10': 0}
    available_pairs = 0
    for pair in pairs:
        gi, pi = pair['gold_index'], pair['prediction_index']
        errors = []
        for k, (given, predicted) in enumerate(zip(references[gi]['keypoints'], predictions[pi]['keypoints'])):
            if given[2] != 2 or predicted[2] < .5 or any(v is None for v in predicted[:2]):
                continue
            if not all(math.isfinite(v) for v in predicted[:2]):
                continue
            if not (0 <= predicted[0] < width and 0 <= predicted[1] < height):
                continue
            distance = math.hypot(given[0] - predicted[0], given[1] - predicted[1])
            endpoint_errors[(gi, k)] = distance
            errors.append(distance)
        if len(errors) == 2:
            available_pairs += 1
            pair_counts['5'] += max(errors) <= 5
            pair_counts['10'] += max(errors) <= 10
    return {'tp': len(pairs), 'fn': len(unmatched), 'fp': len(extras),
            'duplicates': len(duplicates), 'other': len(extras) - len(duplicates),
            'matches': pairs, 'missed_indices': sorted(unmatched),
            'extra_indices': extras, 'duplicate_indices': duplicates,
            'endpoint_errors': endpoint_errors, 'returned_endpoints': len(endpoint_errors),
            'complete_pairs_available': available_pairs, 'pair_counts': pair_counts}


def as_head(frames, name):
    return {image: {'predictions': frame[name]['predictions'],
                   'final_prediction_ids': [f'{name}/A{a}' for a in frame[name]['final_anchor_ids']]}
            for image, frame in sorted(frames.items())}


def measure(gold, outputs):
    records, total, detected, extra_ids, endpoint_errors, pair_ids, owners = {}, Counter(), set(), set(), {}, {'5': set(), '10': set()}, {}
    for image in sorted(gold):
        result = match(gold[image], outputs[image]['predictions'])
        records[image] = result
        for name in ('tp', 'fn', 'fp', 'duplicates', 'other', 'returned_endpoints', 'complete_pairs_available'):
            total[name] += result[name]
        total['gold_count'] += len(gold[image])
        total['prediction_count'] += len(outputs[image]['predictions'])
        total['known_endpoints'] += sum(p[2] == 2 for r in gold[image] for p in r['keypoints'])
        total['complete_references'] += sum(all(p[2] == 2 for p in r['keypoints']) for r in gold[image])
        by_gold = {p['gold_index']: p['prediction_index'] for p in result['matches']}
        for gi, pi in by_gold.items():
            ref_id = f'{image}/R{gi + 1:03}'
            detected.add(ref_id)
            owners[ref_id] = outputs[image]['final_prediction_ids'][pi]
            errors = [result['endpoint_errors'][(gi, slot)] for slot in (0, 1) if (gi, slot) in result['endpoint_errors']]
            if len(errors) == 2:
                for distance in ('5', '10'):
                    if max(errors) <= int(distance):
                        pair_ids[distance].add(ref_id)
        for gi, target in enumerate(gold[image]):
            if all(p[2] == 2 for p in target['keypoints']) and gi not in by_gold:
                total['complete_missed'] += 1
        for key, value in result['endpoint_errors'].items():
            gi, slot = key
            endpoint_errors[f'{image}/R{gi + 1:03}/K{slot}'] = value
        extra_ids.update((image, outputs[image]['final_prediction_ids'][pi]) for pi in result['extra_indices'])
    return {'per_image': records, 'totals': total, 'detected': detected, 'extra_ids': extra_ids,
            'endpoint_errors': endpoint_errors, 'pair_ids': pair_ids, 'owners': owners}


def check_measurement(actual, expected, context):
    total, detection, pairs = actual['totals'], expected['detection'], expected['pairs']
    mapping = {'tp': 'tp', 'fn': 'fn', 'fp': 'fp', 'duplicates': 'duplicate_fp', 'other': 'other_fp',
               'returned_endpoints': 'returned_endpoints', 'known_endpoints': 'visible_endpoints',
               'gold_count': 'gold_count', 'prediction_count': 'prediction_count'}
    for ours, theirs in mapping.items():
        require(total[ours] == detection[theirs], context + ': ' + theirs, 'measurements')
    require(total['complete_references'] == pairs['eligible'], context + ': pair denominator', 'measurements')
    require(total['complete_pairs_available'] == pairs['returned_pairs'], context + ': pair availability', 'measurements')
    require(total['complete_missed'] == pairs['missed_box'], context + ': missed complete boxes', 'measurements')
    for distance in ('5', '10'):
        require(len(actual['pair_ids'][distance]) == pairs['within' + distance], context + ': pair ' + distance, 'measurements')


def check_details(actual, expected, outputs, context):
    for image, result in actual['per_image'].items():
        recorded = expected['per_image'][image]
        mapping = {'tp': 'tp', 'fn': 'fn', 'fp': 'fp', 'duplicates': 'duplicate_fp',
                   'other': 'other_fp', 'returned_endpoints': 'returned_endpoints',
                   'missed_indices': 'unmatched_gold_indices', 'extra_indices': 'unmatched_prediction_indices',
                   'duplicate_indices': 'duplicate_prediction_indices'}
        for ours, theirs in mapping.items():
            require(result[ours] == recorded[theirs], context + '/' + image + ': ' + theirs, 'matching')
        require([(p['gold_index'], p['prediction_index']) for p in result['matches']]
                == [(p['gold_index'], p['prediction_index']) for p in recorded['matches']], context + ': matched identities', 'matching')
        for left, right in zip(result['matches'], recorded['matches']):
            close(left['iou'], right['iou'], context + ': matching IoU', group='matching_iou')
    require({r['reference_id'] for r in expected['cases'] if r['detected']} == actual['detected'],
            context + ': complete detected identity set', 'matching')
    for row in expected['cases']:
        ref = row['reference_id']
        if row['detected']:
            require(row['anchor'] == actual['owners'][ref], context + ': matched prediction owner', 'matching')
        for point in row['known_corner_outcomes']:
            key = ref + '/K' + str(point['slot'])
            require(point['available'] == (key in actual['endpoint_errors']), context + ': endpoint availability', 'corners')
            if point['available']:
                close(point['error_px'], actual['endpoint_errors'][key], context + ': endpoint distance', group='corner_error')


def check_changes(before, after, expected, context):
    gained = sorted(after['detected'] - before['detected'])
    lost = sorted(before['detected'] - after['detected'])
    require(gained == expected['gained'] and lost == expected['lost'], context + ': gain/loss identities', 'changes')
    for distance in ('5', '10'):
        old, new = before['pair_ids'][distance], after['pair_ids'][distance]
        require(sorted(new - old) == expected['pair_changes'][distance]['gained']
                and sorted(old - new) == expected['pair_changes'][distance]['lost'], context + ': corner pair changes', 'changes')
    require([list(v) for v in sorted(after['extra_ids'] - before['extra_ids'])] == expected['new_extra_prediction_ids'],
            context + ': new extras', 'changes')
    require([list(v) for v in sorted(before['extra_ids'] - after['extra_ids'])] == expected['removed_extra_prediction_ids'],
            context + ': old extra changes', 'changes')
    reassigned = [{'reference_id': identity, 'before_prediction_id': before['owners'][identity],
                  'after_prediction_id': after['owners'][identity]}
                 for identity in sorted(before['detected'] & after['detected'])
                 if before['owners'][identity] != after['owners'][identity]]
    require(reassigned == expected['matching_reassignments'], context + ': matched-owner changes', 'changes')
    a, b, common = before['endpoint_errors'], after['endpoint_errors'], expected['common_endpoints']
    keys = sorted(set(a) & set(b))
    require(len(keys) == common['common_available'], context + ': common endpoint denominator', 'changes')
    require(sorted(set(b) - set(a)) == common['availability_gained']
            and sorted(set(a) - set(b)) == common['availability_lost'], context + ': endpoint availability changes', 'changes')
    require(sum(a[k] == b[k] for k in keys) == common['unchanged_errors'], context + ': unchanged endpoint errors', 'changes')
    if keys:
        close(math.fsum(a[k] for k in keys) / len(keys), common['mean_before_px'], context + ': mean before', group='corner_error')
        close(math.fsum(b[k] for k in keys) / len(keys), common['mean_after_px'], context + ': mean after', group='corner_error')
        close(max(abs(a[k] - b[k]) for k in keys), common['maximum_absolute_difference_px'], context + ': endpoint maximum change', group='corner_error')
    return gained, lost


def margin(model, feature):
    return math.fsum((value - mean) / scale * coefficient
                    for value, mean, scale, coefficient in zip(feature, model['mean'], model['scale'], model['coef'])) + model['intercept']


def frame_features(frame):
    alternate = frame['one2many']['predictions']
    valid = [i for i, p in enumerate(alternate) if valid_box(p)]
    values, support = features([alternate[i] for i in valid], frame['primary_pool_predictions'],
                               [p for p in frame['one2one']['predictions'] if valid_box(p)])
    full, anchors = [None] * len(alternate), [None] * len(alternate)
    for index, value, chosen in zip(valid, values, support):
        full[index] = value
        anchors[index] = frame['primary_pool_anchor_ids'][chosen] if chosen is not None else None
    return full, anchors


def check_score_rows(frames, rows, model, group):
    by_image = {}
    for row in rows:
        by_image.setdefault(row['image'], []).append(row)
    result = {}
    require(set(by_image).issubset(frames), group + ': unexpected image', 'scores')
    for image, frame in sorted(frames.items()):
        values, anchors = frame_features(frame)
        current = sorted(by_image.get(image, []), key=lambda r: r['alternate_index'])
        require(len(current) == len(values), group + ': score row count', 'scores')
        result[image] = []
        for index, (value, support, row) in enumerate(zip(values, anchors, current)):
            require(row['alternate_index'] == index and row['anchor'] == frame['one2many']['final_anchor_ids'][index]
                    and row['support_anchor'] == support, group + ': feature ownership', 'features')
            if value is None:
                require(row['features'] is None and row['margin'] is None and row['status'] == 'invalid_geometry',
                        group + ': invalid candidate exclusion', 'features')
                result[image].append(None)
                continue
            for left, right in zip(value, row['features']):
                close(left, right, group + ': feature value', group='feature_error')
            # Policy replay uses authenticated recorded margins after numeric validation.
            # This avoids turning a last-bit summation difference into a new equality rule.
            close(margin(model, row['features']), row['margin'], group + ': serialized-model margin', group='margin_error')
            result[image].append(row['margin'])
    return result


def policy_outputs(frames, scores, threshold):
    output = {}
    for image, frame in sorted(frames.items()):
        primary, alternate = frame['one2one'], frame['one2many']
        predictions, ids, added, blocked = admit(primary['predictions'], primary['final_anchor_ids'],
            alternate['predictions'], alternate['final_anchor_ids'], scores[image], threshold)
        require(predictions[:len(primary['predictions'])] == primary['predictions'], 'Protected prefix changed', 'policy')
        output[image] = {'predictions': predictions, 'final_prediction_ids': [f'{head}/A{anchor}' for head, anchor in ids],
                         'added_indices': added, 'blocked_conflicts': blocked}
    return output


def check_output_records(actual, expected, context):
    require(set(actual) == set(expected), context + ': image membership', 'policy')
    for image, value in actual.items():
        recorded = expected[image]
        require(value['predictions'] == recorded['predictions'], context + ': exact output records', 'policy')
        require(value['final_prediction_ids'] == recorded['final_prediction_ids'], context + ': output identity order', 'policy')
        require(value['added_indices'] == [r['alternate_index'] for r in recorded['added']], context + ': additions', 'policy')
        require(recorded['primary_prefix_preserved'] and len(value['predictions']) <= 600, context + ': prefix and cap', 'policy')


def check_opportunities(frames, gold, baseline, expected, context):
    def maximum_match(targets, proposals):
        by_target = [[pi for pi, proposal in enumerate(proposals) if valid_box(proposal)
                      and overlap(target['bbox_xyxy'], proposal['bbox_xyxy']) >= .5]
                     for target in targets]
        owners = {}
        def visit(gi, seen):
            for pi in by_target[gi]:
                if pi in seen:
                    continue
                seen.add(pi)
                if pi not in owners or visit(owners[pi], seen):
                    owners[pi] = gi
                    return True
            return False
        for gi in range(len(targets)):
            visit(gi, set())
        return len(owners)
    rows, union_count, pruned_count = [], 0, 0
    for image, frame in sorted(frames.items()):
        primary, alternate = frame['one2one']['predictions'], frame['one2many']['predictions']
        free = [i for i, p in enumerate(alternate) if valid_box(p)
                and not any(valid_box(q) and overlap(p['bbox_xyxy'], q['bbox_xyxy']) > .5 for q in primary)]
        union_count += maximum_match(gold[image], primary + alternate)
        pruned_count += maximum_match(gold[image], primary + [alternate[i] for i in free])
        for gi, target in enumerate(gold[image]):
            identity = f'{image}/R{gi + 1:03}'
            if identity in baseline['detected']:
                continue
            adequate = [i for i, p in enumerate(alternate) if valid_box(p)
                        and overlap(p['bbox_xyxy'], target['bbox_xyxy']) >= .5]
            unblocked = [i for i in adequate if i in free]
            rows.append({'reference_id': identity,
                'adequate_alternate_prediction_ids': [f"one2many/A{frame['one2many']['final_anchor_ids'][i]}" for i in adequate],
                'primary_conflict_free_prediction_ids': [f"one2many/A{frame['one2many']['final_anchor_ids'][i]}" for i in unblocked],
                'status': 'available_before_addition_conflicts' if unblocked else
                          'all_adequate_alternates_conflict_with_primary' if adequate else 'no_adequate_accepted_alternate'})
    require(rows == expected['rows'], context + ': per-reference alternate opportunities', 'opportunity')
    require(dict(Counter(r['status'] for r in rows)) == expected['counts'], context + ': opportunity census', 'opportunity')
    require(union_count == expected['unconstrained_union_maximum_matching']
            and pruned_count == expected['primary_conflict_pruned_maximum_matching'], context + ': maximum matching bounds', 'opportunity')
    return {'unconstrained_union_maximum_matching': union_count,
            'primary_conflict_pruned_maximum_matching': pruned_count, 'counts': expected['counts']}


def audit_fit(args, protocol):
    implementation = read(args.implementation)
    require(implementation['protocol_sha256'] == sha(args.protocol), 'Pre-fit protocol binding')
    for relative, digest in implementation['source_sha256'].items():
        checked(args.repo / relative, digest)
    seal = read(args.fitted / 'sealed-fit.json')
    require(seal['actual_helper_fit_calls'] == 1 and not seal['development_helper_evaluation_started'], 'One fit before DEV')
    require(seal['implementation_sha256'] == sha(args.implementation)
            and seal['protocol_sha256'] == sha(args.protocol), 'Fit source/protocol binding')
    require(seal['source_sha256'] == implementation['source_sha256'], 'Sealed source closure')
    for name, digest in seal['files'].items():
        checked(args.fitted / name, digest)
    receipt = read(args.train_export / 'receipt.json')
    require(receipt['status'] == 'complete' and receipt['actual_forward_calls'] == 143
            and receipt['completed_images'] == 143 and receipt['model_state_unchanged']
            and receipt['optimizer_updates'] == 0 and receipt['failure'] is None, 'Completed frozen TRAIN export')
    for name, digest in receipt['output_sha256'].items():
        checked(args.train_export / name, digest)
    export_plan = read(args.train_export / 'plan.json')
    require(export_plan['model_sha256'] == protocol['inputs']['candidate_checkpoint_sha256']
            and export_plan['protocol_sha256'] == sha(args.protocol)
            and export_plan['manifest_sha256'] == protocol['inputs']['train_manifest_sha256']
            and export_plan['source_split'] == 'train' and not export_plan['labels_read'], 'Frozen TRAIN export input plan')
    require(all(implementation['source_sha256'].get(k) == v for k, v in export_plan['source_sha256'].items()),
            'Export implementation/source binding')
    require(seal['train_export_receipt_sha256'] == sha(args.train_export / 'receipt.json'), 'Fit/export binding')
    manifest = read(checked(args.train_data / 'train-manifest.json', protocol['inputs']['train_manifest_sha256']))
    entries = {r['id']: r for r in manifest['images']}
    frames = read(args.train_export / 'proposals.json.gz')['images']
    split = read(args.fitted / 'split.json')
    original_split = read(checked(args.original_split, protocol['inputs']['original_split_sha256']))
    require(split['fit'] == sorted(original_split['fit'] + ['frame_0127'])
            and split['calibration'] == original_split['calibration'], 'Original whole-photo split retained', 'split')
    require(len(split['fit']) == 113 and len(split['calibration']) == 30
            and not set(split['fit']) & set(split['calibration'])
            and set(split['fit']) | set(split['calibration']) == set(entries) == set(frames), '113/30 disjoint membership', 'split')
    require(all(r['split'] == 'train' for r in entries.values()), 'No DEV fit/calibration membership', 'split')
    gold = {image: parse_labels(checked(args.train_data / 'labels' / row['label_file'], row['label_sha256']))
            for image, row in sorted(entries.items())}
    examples = read(args.fitted / 'fit-examples.json.gz')
    recorded_ledgers = {row['image']: row for row in examples['selection_audit']}
    expected_examples, status_counts = [], Counter()
    status_map = {'adequate': 'positive', 'partial_overlap': 'inadequate_overlap',
                  'zero_overlap': 'zero_intersection', 'duplicate': 'duplicate_adequate_proposal',
                  'ambiguous_ownership': 'multiple_eligible_references', 'invalid_geometry': 'invalid_geometry'}
    for image in split['fit']:
        frame = frames[image]
        own = targets(frame['one2many']['predictions'], gold[image], frame['one2many']['final_anchor_ids'])
        ledger = recorded_ledgers[image]['ledger']
        require(len(own) == len(ledger), image + ': target ledger length', 'targets')
        values, support = frame_features(frame)
        for row, recorded in zip(own, ledger):
            require(row['index'] == recorded['proposal_index'] and row['label'] == recorded['label']
                    and status_map[row['category']] == recorded['status'], image + ': target categories', 'targets')
            if row['maximum_iou'] is not None:
                close(row['maximum_iou'], recorded['maximum_iou'], image + ': target IoU', group='target_iou')
                require(row['eligible'] == recorded['eligible_reference_indices'], image + ': target ownership', 'targets')
            status_counts[recorded['status']] += 1
        for row in sorted([r for r in own if r['label'] is not None], key=lambda r: frame['one2many']['final_anchor_ids'][r['index']]):
            index = row['index']
            expected_examples.append({'image': image, 'anchor': frame['one2many']['final_anchor_ids'][index],
                'label': row['label'], 'features': values[index], 'support_anchor': support[index], 'proposal_index': index})
    require(len(expected_examples) == len(examples['examples']), 'Selected fit example count', 'targets')
    for expected, actual in zip(expected_examples, examples['examples']):
        for key in ('image', 'anchor', 'label', 'support_anchor', 'proposal_index'):
            require(expected[key] == actual[key], 'Fit ordering/ownership: ' + key, 'targets')
        for left, right in zip(expected['features'], actual['features']):
            close(left, right, 'Fit feature value', group='feature_error')
    model = read(args.fitted / 'model.json')
    matrix = np.asarray([r['features'] for r in examples['examples']], dtype='<f8')
    labels = np.asarray([r['label'] for r in examples['examples']], dtype=np.int8)
    require(hashlib.sha256(matrix.tobytes()).hexdigest() == model['feature_array_sha256_f64_le'], 'Exact fitted feature bytes')
    require(hashlib.sha256(labels.tobytes()).hexdigest() == model['label_array_sha256_i8'], 'Exact fitted label bytes')
    counts = dict(Counter(str(int(label)) for label in labels))
    require(model['fit_rows'] == len(matrix) and model['class_counts'] == counts, 'Fitted class counts', 'model')
    require(model['schema'] == 'head-selector-r142-v1' and model['classes'] == [0, 1]
            and model['converged'] and max(model['iterations']) < 2000, 'Fitted model contract', 'model')
    for name, value in protocol['fit']['parameters'].items():
        require(model['fit_spec'][name] == value, 'Declared fit parameter: ' + name, 'model')
    for axis in range(8):
        column = matrix[:, axis].tolist()
        mean = math.fsum(column) / len(column)
        deviation = math.sqrt(math.fsum((v - mean) ** 2 for v in column) / len(column))
        close(mean, model['mean'][axis], 'Fit-only normalization mean', group='normalizer_error')
        close(deviation if deviation else 1., model['scale'][axis], 'Fit-only normalization scale', group='normalizer_error')
    fit_summary = read(args.fitted / 'fit-summary.json')
    require(dict(status_counts) == fit_summary['selection_counts'] and counts == fit_summary['class_counts'],
            'Fit summary example census', 'targets')
    fit_admission = Counter()
    for row in examples['examples']:
        group = 'conflict_with_primary' if row['features'][7] > .5 else 'free_of_primary_conflict'
        fit_admission[(group, row['label'], row['status'], row.get('known_corners'))] += 1
    calibration_frames = {i: frames[i] for i in split['calibration']}
    calibration_gold = {i: gold[i] for i in split['calibration']}
    scores = check_score_rows(calibration_frames, read(args.fitted / 'calibration-scores.json.gz')['rows'], model, 'Calibration')
    calibration = read(args.fitted / 'calibration.json.gz')
    baseline_output, alternate_output = as_head(calibration_frames, 'one2one'), as_head(calibration_frames, 'one2many')
    baseline, alternate = measure(calibration_gold, baseline_output), measure(calibration_gold, alternate_output)
    for name, actual, output in (('baseline', baseline, baseline_output), ('alternate', alternate, alternate_output)):
        check_measurement(actual, calibration[name]['measurement'], 'Calibration ' + name)
        check_details(actual, calibration[name]['evaluation'], output, 'Calibration ' + name)
    candidates = set()
    for image, frame in calibration_frames.items():
        for pi, proposal in enumerate(frame['one2many']['predictions']):
            if valid_box(proposal) and scores[image][pi] is not None and not any(valid_box(p)
                    and overlap(proposal['bbox_xyxy'], p['bbox_xyxy']) > .5 for p in frame['one2one']['predictions']):
                candidates.add(scores[image][pi])
    require(sorted(candidates, reverse=True) == [r['threshold_logit'] for r in calibration['trials']],
            'Complete declared threshold grid', 'calibration')
    require(len(candidates) == calibration['candidate_thresholds'], 'Threshold count', 'calibration')
    best, best_key, trial_rows = None, None, []
    for trial in calibration['trials']:
        threshold = trial['threshold_logit']
        outputs = policy_outputs(calibration_frames, scores, threshold)
        outcome = measure(calibration_gold, outputs)
        check_measurement(outcome, trial['measurement'], 'Calibration threshold')
        gained, lost = check_changes(baseline, outcome, trial['changes'], 'Calibration threshold')
        extras = outcome['totals']['fp']
        feasible = bool(gained) and not lost and extras <= baseline['totals']['fp']
        require(feasible == trial['eligible'], 'Calibration admissibility', 'calibration')
        additions = sum(len(r['added_indices']) for r in outputs.values())
        require(additions == trial['added_outputs'], 'Calibration added record count', 'calibration')
        key = (len(gained), -extras, threshold)
        if feasible and (best_key is None or key > best_key):
            best, best_key = threshold, key
        trial_rows.append({'threshold_logit': threshold, 'tp': outcome['totals']['tp'],
            'fn': outcome['totals']['fn'], 'fp': extras, 'gained': gained, 'lost': lost, 'eligible': feasible})
    policy = read(args.fitted / 'policy.json')
    require(best == policy['threshold_logit'] == calibration['threshold_logit'], 'Fixed threshold and tie-break', 'calibration')
    require(policy['status'] == ('selected' if best is not None else 'abstain_keep_primary'), 'Threshold/abstention status', 'calibration')
    checked(args.fitted / 'model.json', policy['model_sha256'])
    checked(args.fitted / 'calibration.json.gz', policy['calibration_sha256'])
    selected_output = policy_outputs(calibration_frames, scores, best)
    check_output_records(selected_output, calibration['selected_outputs'], 'Selected calibration policy')
    selected = measure(calibration_gold, selected_output)
    check_measurement(selected, calibration['selected']['measurement'], 'Selected calibration policy')
    check_details(selected, calibration['selected']['evaluation'], selected_output, 'Selected calibration policy')
    check_changes(baseline, selected, calibration['changes'], 'Selected calibration policy')
    opportunities = check_opportunities(calibration_frames, calibration_gold, baseline,
                                        calibration['opportunity_audit'], 'Calibration')
    return model, policy, {'fitting_photographs': len(split['fit']), 'calibration_photographs': len(split['calibration']),
        'fit_examples': len(examples['examples']), 'class_counts': counts, 'selection_counts': dict(status_counts),
        'threshold_count': len(trial_rows), 'selected_threshold_logit': best,
        'calibration_trials': trial_rows, 'model_refitted': False,
        'calibration_opportunities': opportunities,
        'fit_admission_census': [{'primary_conflict': key[0] == 'conflict_with_primary', 'label': key[1],
            'status': key[2], 'known_corners': key[3], 'examples': count}
            for key, count in sorted(fit_admission.items(), key=lambda item: str(item[0]))],
        'fit_admission_census_scope': 'Post-fit descriptive cross-tabulation of the originally selected fitting examples; not used for model selection or refitting.'}


def audit_development(args, protocol, model, policy):
    result = read(args.development / 'results.json')
    require(result['sealed_fit_sha256'] == sha(args.fitted / 'sealed-fit.json')
            and result['policy_sha256'] == sha(args.fitted / 'policy.json')
            and result['model_sha256'] == sha(args.fitted / 'model.json'), 'DEV fixed fit/model/policy binding')
    for name, digest in result['output_sha256'].items():
        checked(args.development / name, digest)
    start = read(args.development / 'evaluation-start.json')
    seal = read(args.fitted / 'sealed-fit.json')
    require(datetime.fromisoformat(start['started_at_utc']) > datetime.fromisoformat(seal['sealed_at_utc']),
            'Model and threshold sealed before DEV', 'chronology')
    staging = read(checked(args.native / 'staging.json', protocol['inputs']['native_staging_sha256']))
    recorded = read(checked(args.native / 'evaluation/details.json.gz', protocol['inputs']['development_details_sha256']))
    raw_path = checked(args.native / 'evaluation/native-stage-arrays.npz', protocol['inputs']['development_arrays_sha256'])
    frames = {}
    with np.load(raw_path, allow_pickle=False) as raw:
        for image in sorted(recorded['predictions']['candidate']['one2one']):
            frame = {head: {'predictions': recorded['predictions']['candidate'][head][image],
                            'final_anchor_ids': recorded['final_anchor_ids']['candidate'][head][image]}
                     for head in ('one2one', 'one2many')}
            prefix = 'candidate/one2one/' + image
            pool = inverse_rows(raw[prefix + '/stage_input'][0])
            ids = raw[prefix + '/pool_anchor_ids'].tolist()
            valid = [i for i, row in enumerate(pool) if valid_box(row)]
            frame['primary_pool_predictions'] = [pool[i] for i in valid]
            frame['primary_pool_anchor_ids'] = [ids[i] for i in valid]
            frames[image] = frame
    require(len(frames) == 20, '20-image DEV membership', 'split')
    scores = check_score_rows(frames, read(args.development / 'scores.json.gz')['rows'], model, 'DEV')
    selected_output = policy_outputs(frames, scores, policy['threshold_logit'])
    outputs = read(args.development / 'predictions.json.gz')['images']
    check_output_records(selected_output, outputs, 'DEV selected policy')
    details = read(args.development / 'details.json.gz')
    primary_output, alternate_output = as_head(frames, 'one2one'), as_head(frames, 'one2many')
    summary, diagnostics = {}, None
    for reference in ('r116', 'r111'):
        spec = staging['references'][reference]
        checked(args.native / 'source' / spec['manifest_path'], spec['manifest_sha256'])
        gold = {image: parse_labels(checked(args.native / 'source' / row['path'], row['sha256']))
                for image, row in sorted(spec['labels'].items())}
        require(set(gold) == set(frames) and sum(len(v) for v in gold.values()) == 666, '666-front reference membership', 'split')
        measured = {}
        for name, output in (('one2one', primary_output), ('one2many', alternate_output), ('selector', selected_output)):
            measured[name] = measure(gold, output)
            check_measurement(measured[name], details[reference][name]['measurement'], reference + '/' + name)
            check_measurement(measured[name], result['measurements'][reference][name], reference + '/' + name + '/summary')
            check_details(measured[name], details[reference][name]['evaluation'], output, reference + '/' + name)
        check_changes(measured['one2one'], measured['selector'], result['changes'][reference], reference + '/changes')
        summary[reference] = {name: dict(value['totals']) for name, value in measured.items()}
        if reference == 'r116':
            opportunities = check_opportunities(frames, gold, measured['one2one'], result['opportunity_audit'], 'DEV')
            diagnostics = development_diagnostics(frames, gold, selected_output, scores, policy,
                                                   measured['one2one'], measured['selector'])
            diagnostics['opportunity_bounds'] = opportunities
    require(result['added_outputs'] == sum(len(v['added_indices']) for v in selected_output.values()), 'DEV addition count', 'policy')
    require(result['work']['detector_forwards'] == 0 and result['work']['helper_fit_calls'] == 0,
            'DEV no new detector or helper fit', 'work')
    return {'reference_results': summary, 'added_outputs': result['added_outputs'],
            'all_output_records_reproduced': True, 'all_primary_prefixes_preserved': True,
            'post_evaluation_diagnostics': diagnostics}


def development_diagnostics(frames, gold, outputs, scores, policy, baseline, selected):
    added_rows, unselected_opportunities, new_extra_rows = [], [], []
    for image, frame in sorted(frames.items()):
        alternate = frame['one2many']['predictions']
        alternate_ids = frame['one2many']['final_anchor_ids']
        _, support_anchors = frame_features(frame)
        selected_pairs = selected['per_image'][image]['matches']
        matched_by_prediction = {p['prediction_index']: p['gold_index'] for p in selected_pairs}
        added_indices = outputs[image]['added_indices']
        for index in added_indices:
            identity = f'one2many/A{alternate_ids[index]}'
            final_index = outputs[image]['final_prediction_ids'].index(identity)
            owner = matched_by_prediction.get(final_index)
            owner_id = f'{image}/R{owner + 1:03}' if owner is not None else None
            maximum_iou = max((overlap(alternate[index]['bbox_xyxy'], target['bbox_xyxy']) for target in gold[image]), default=0.)
            if owner is None:
                outcome = 'unmatched'
            else:
                outcome = 'previously_detected_reference_reassigned' if owner_id in baseline['detected'] else 'new_reference_recovered'
            added_rows.append({'image': image, 'prediction_id': identity,
                'detector_confidence': alternate[index]['confidence'], 'margin': scores[image][index],
                'support_anchor': support_anchors[index], 'maximum_reference_iou': maximum_iou,
                'outcome': outcome, 'matched_reference_id': owner_id,
                'previous_prediction_id': baseline['owners'].get(owner_id),
                'formal_duplicate': final_index in selected['per_image'][image]['duplicate_indices']})
        for gi, target in enumerate(gold[image]):
            ref_id = f'{image}/R{gi + 1:03}'
            if ref_id in selected['detected']:
                continue
            adequate = [i for i, proposal in enumerate(alternate)
                        if valid_box(proposal) and overlap(proposal['bbox_xyxy'], target['bbox_xyxy']) >= .5]
            free = [i for i in adequate if not any(valid_box(p)
                    and overlap(alternate[i]['bbox_xyxy'], p['bbox_xyxy']) > .5 for p in frame['one2one']['predictions'])]
            if not free:
                continue
            rows = []
            for index in adequate:
                identity = f'one2many/A{alternate_ids[index]}'
                conflicts = next((r for r in outputs[image]['blocked_conflicts'] if r['index'] == index), None)
                if index in added_indices:
                    reason = 'admitted_but_not_matched_to_this_reference'
                elif policy['threshold_logit'] is None:
                    reason = 'abstention'
                elif scores[image][index] < policy['threshold_logit']:
                    reason = 'below_threshold'
                elif conflicts is not None:
                    first = conflicts['conflicts'][0]
                    reason = 'primary_conflict' if first < len(frame['one2one']['predictions']) else 'added_conflict'
                else:
                    raise AssertionError('Unexplained adequate alternate exclusion')
                rows.append({'prediction_id': identity, 'detector_confidence': alternate[index]['confidence'],
                    'margin': scores[image][index], 'support_anchor': support_anchors[index],
                    'reference_iou': overlap(alternate[index]['bbox_xyxy'], target['bbox_xyxy']),
                    'primary_conflict_free': index in free, 'reason': reason})
            unselected_opportunities.append({'reference_id': ref_id, 'adequate_alternate_proposals': rows})
    for image, prediction_id in sorted(selected['extra_ids'] - baseline['extra_ids']):
        index = outputs[image]['final_prediction_ids'].index(prediction_id)
        old_owner = next((identity for identity, prediction in baseline['owners'].items()
                          if identity.startswith(image + '/') and prediction == prediction_id), None)
        new_extra_rows.append({'image': image, 'prediction_id': prediction_id,
            'from_protected_primary': prediction_id.startswith('one2one/'),
            'previously_matched_reference_id': old_owner,
            'current_owner_of_previous_reference': selected['owners'].get(old_owner),
            'formal_duplicate': index in selected['per_image'][image]['duplicate_indices']})
    return {'reference_aware': True, 'used_for_selection_or_refitting': False,
            'added_output_outcomes': added_rows, 'new_extra_outcomes': new_extra_rows,
            'remaining_primary_conflict_free_recovery_opportunities': unselected_opportunities,
            'counts': {'new_references': sum(r['outcome'] == 'new_reference_recovered' for r in added_rows),
                       'previous_reference_reassignments': sum(r['outcome'] == 'previously_detected_reference_reassigned' for r in added_rows),
                       'unmatched_additions': sum(r['outcome'] == 'unmatched' for r in added_rows),
                       'new_extra_outputs': len(new_extra_rows),
                       'remaining_primary_conflict_free_references': len(unselected_opportunities)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--implementation', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--train-export', type=Path, required=True)
    parser.add_argument('--original-split', type=Path, required=True)
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--development', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.protocol is None:
        args.protocol = args.repo / 'docs/thesis/evidence/head-selector-r142/protocol.json'
    require(not args.output.exists(), 'Existing audit preserved; use a fresh output path')
    require(args.development is None or args.native is not None, 'DEV audit needs authenticated native data')
    protocol = read(args.protocol)
    model, policy, fitted = audit_fit(args, protocol)
    development = audit_development(args, protocol, model, policy) if args.development is not None else None
    report = {'schema': 'r142-independent-numerical-audit-v1', 'status': 'passed',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'audit_source_sha256': sha(Path(__file__)), 'protocol_sha256': sha(args.protocol),
        'implementation_sha256': sha(args.implementation), 'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'),
        'actual_detector_forwards': 0, 'actual_helper_fit_calls': 0,
        'method': 'Independent scalar features, target ownership, coefficient replay, protected admission, greedy matching and corners; no import of selector/scorer algorithms.',
        'checks': dict(sorted(CHECKS.items())), 'total_assertions': sum(CHECKS.values()),
        'maximum_absolute_numeric_differences': dict(sorted(MAXIMA.items())),
        'fit_and_calibration': fitted, 'development': development,
        'limits': ['Checks numerical and serialization consistency, not original label physical truth.',
                   'Does not rerun or independently fit the detector or classifier.',
                   'A matching audit does not establish unseen-recording generalization.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'total_assertions': report['total_assertions'],
                      'fit_examples': fitted['fit_examples'], 'development': development}, indent=2))


if __name__ == '__main__':
    main()
