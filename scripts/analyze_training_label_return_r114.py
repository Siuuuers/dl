#!/usr/bin/env python3
"""Audit R113 saved outputs and run the frozen R114 score/geometry swaps.

No model is imported, loaded or executed. Supply the recovered evidence root.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import run_training_labels_r113 as original
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression
from run_corner_average_r58 import report, clipped_prediction_indices
from analyze_corner_suppression_r69 import known_corners
from pose_scoring import _box_iou


PROTOCOL_SHA = '57024f898a46ddc8bbe98996771f0087904fb1e622fcb0ceae235ab5d5e14073'
ROLES = ('reference', 'candidate')


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == '.gz' else raw)


def stage_rows(decoded, pool, scores=None):
    """Same one-class end-to-end row layout as the archived native stage."""
    values = decoded[0]
    scores = values[4] if scores is None else scores
    return np.concatenate((values[:4, pool].T, scores[pool, None],
        np.zeros((len(pool), 1), dtype=np.float32), values[5:, pool].T), axis=1)


def evaluate(gold, predictions, anchors):
    summary, images, cases = report(gold, predictions)
    summary['detection'].pop('endpoint_errors_px', None)
    summary['invalid_outputs'] = sum(len(clipped_prediction_indices(p)) for p in predictions.values())
    summary['empty_image_outputs'] = sum(len(predictions[i]) for i, rows in gold.items() if not rows)
    summary['known_corner_groups'] = {str(n): {
        'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
        'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)
    } for n in (0, 1, 2)}
    owners, extras = [], []
    for identity, result in images.items():
        matched = {p['gold_index']: p['prediction_index'] for p in result['matches']}
        for pi in result['duplicate_prediction_indices']:
            eligible = [gi for gi in matched if _box_iou(predictions[identity][pi]['bbox_xyxy'], gold[identity][gi]['bbox_xyxy']) >= .5]
            owners.append({'image': identity, 'prediction_index': pi, 'anchor': anchors[identity][pi],
                'matched_reference_owners': [f'{identity}/R{gi + 1:03}' for gi in eligible]})
        for pi in result['unmatched_prediction_indices']:
            extras.append({'image': identity, 'prediction_index': pi, 'anchor': anchors[identity][pi],
                'category': 'duplicate' if pi in result['duplicate_prediction_indices'] else 'other',
                'prediction': predictions[identity][pi]})
    for c in cases:
        identity, gi, pi = c['image'], c['reference_index'], c['prediction_index']
        c['reference_id'] = f'{identity}/R{gi + 1:03}'
        c['anchor'] = anchors[identity][pi] if pi is not None else None
        c['known_corner_outcomes'] = known_corners(gold[identity][gi], predictions[identity][pi]) if pi is not None else []
    return summary, {'per_image': images, 'cases': cases, 'duplicate_owners': owners, 'unmatched': extras}


def ious(boxes, target):
    """Vectorized float64 form of the frozen scalar IoU, including zero area."""
    boxes = boxes.astype(np.float64)
    g = np.asarray(target, dtype=np.float64)
    inter = np.maximum(0., np.minimum(boxes[:, 2:], g[2:]) - np.maximum(boxes[:, :2], g[:2])).prod(axis=1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    ga = float((g[2] - g[0]) * (g[3] - g[1]))
    scale = np.maximum(area, ga)
    out = np.zeros(len(boxes), dtype=np.float64)
    mask = inter > 0
    out[mask] = (inter[mask] / scale[mask]) / (area[mask] / scale[mask] + ga / scale[mask] - inter[mask] / scale[mask])
    return out


def stage_audit(raw, details, gold, role):
    rows = []
    cases = {c['reference_id']: c for c in details['references']['r111'][role]['one2one']['cases']}
    for image, targets in sorted(gold.items()):
        prefix = f'{role}/one2one/{image}'
        decoded = raw[prefix + '/decoded'][0]
        boxes = decoded[:4].T.copy()
        boxes[:, [1, 3]] -= np.float32(8)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
        pool = set(raw[prefix + '/pool_anchor_ids'].tolist())
        native_ids = details['native_anchor_ids'][role]['one2one'][image]
        final_ids = details['final_anchor_ids'][role]['one2one'][image]
        final = set(final_ids)
        suppressed = {native_ids[s['native_prediction_index']]: native_ids[s['suppressor_native_prediction_index']]
            for s in details['suppression'][role]['one2one'][image]['postclip_050_suppressed']}
        for gi, target in enumerate(targets):
            identity = f'{image}/R{gi + 1:03}'
            overlaps = ious(boxes, target['bbox_xyxy'])
            eligible = np.flatnonzero(overlaps >= .5)
            above = [int(a) for a in eligible if decoded[4, a] > .25]
            pooled = [a for a in above if a in pool]
            kept = [a for a in pooled if a in final]
            case = cases[identity]
            gate = ('matched' if case['detected'] else 'no_eligible_geometry' if not len(eligible)
                else 'score' if not above else 'top300' if not pooled
                else 'postclip_suppression' if not kept else 'matching_competition')
            best = int(eligible[np.argmax(decoded[4, eligible])]) if len(eligible) else None
            best_iou = int(np.argmax(overlaps))
            if best is not None:
                need(abs(_box_iou(boxes[best].astype(float).tolist(), target['bbox_xyxy']) - overlaps[best]) < 1e-12,
                    'Vectorized/scalar IoU mismatch')
            links = []
            if not case['detected']:
                for anchor in pooled:
                    if anchor in suppressed:
                        other = suppressed[anchor]
                        links.append({'anchor': anchor, 'score': float(decoded[4, anchor]), 'target_iou': float(overlaps[anchor]),
                            'suppressor_anchor': other, 'suppressor_score': float(decoded[4, other]),
                            'suppressor_target_iou': float(overlaps[other]),
                            'mutual_iou': _box_iou(boxes[anchor].tolist(), boxes[other].tolist())})
            rows.append({'role': role, 'image': image, 'reference_id': identity,
                'known_corners': sum(p[2] == 2 for p in target['keypoints']), 'reference_box': target['bbox_xyxy'],
                'detected': case['detected'], 'matched_anchor': case['anchor'], 'earliest_failure': gate,
                'eligible_dense_count': len(eligible), 'eligible_above_score_count': len(above),
                'eligible_top300_count': len(pooled), 'eligible_final_count': len(kept),
                'best_eligible_anchor': best, 'best_eligible_score': float(decoded[4, best]) if best is not None else None,
                'best_eligible_iou': float(overlaps[best]) if best is not None else None,
                'best_eligible_box': boxes[best].tolist() if best is not None else None,
                'highest_iou_anchor': best_iou, 'highest_iou': float(overlaps[best_iou]),
                'highest_iou_score': float(decoded[4, best_iou]),
                'eligible_final_anchors': kept, 'suppression_links': links})
    return rows


def changes(before, after):
    old = {c['reference_id']: c for c in before['cases']}
    new = {c['reference_id']: c for c in after['cases']}
    return {'gained': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
        'lost': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
        'pair_changes': {str(n): {'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
            'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])} for n in (5, 10)}}


def common_corners(details, gold):
    known = {f'{image}/R{gi + 1:03}/K{slot}' for image, targets in gold.items()
        for gi, target in enumerate(targets) for slot, p in enumerate(target['keypoints']) if p[2] == 2}
    available = {}
    for role in ROLES:
        available[role] = {f"{c['reference_id']}/K{p['slot']}": p['error_px']
            for c in details['references']['r111'][role]['one2one']['cases']
            for p in c['known_corner_outcomes'] if p['available']}
    both = sorted(set(available['reference']) & set(available['candidate']))
    rows = [{'endpoint_id': k, 'reference_error_px': available['reference'][k], 'candidate_error_px': available['candidate'][k],
        'difference_px': available['candidate'][k] - available['reference'][k]} for k in both]
    result = {'known': len(known), 'common_available': len(both),
        'availability_gained': sorted(set(available['candidate']) - set(available['reference'])),
        'availability_lost': sorted(set(available['reference']) - set(available['candidate'])),
        'unavailable_both': sorted(known - set(available['reference']) - set(available['candidate'])), 'arms': {}}
    for role in ROLES:
        values = np.asarray([available[role][k] for k in both])
        result['arms'][role] = {'median_px': float(np.median(values)), 'p95_px': float(np.percentile(values, 95)),
            'mean_px': float(np.mean(values)), 'sum_px': float(np.sum(values))}
    deltas = np.asarray([r['difference_px'] for r in rows])
    result['paired'] = {'improved': int((deltas < 0).sum()), 'worsened': int((deltas > 0).sum()),
        'equal': int((deltas == 0).sum()), 'median_difference_px': float(np.median(deltas)),
        'mean_difference_px': float(np.mean(deltas))}
    return result, rows


def duplicate_fates(raw, details, gold):
    """Trace the same dense anchors, without asserting cross-model ownership."""
    output = []
    current = details['references']['r111']['candidate']['one2one']
    cases = {c['reference_id']: c for c in current['cases']}
    for old in details['references']['r111']['reference']['one2one']['duplicate_owners']:
        image, anchor = old['image'], old['anchor']
        prefix = f'candidate/one2one/{image}'
        decoded = raw[prefix + '/decoded']
        prediction = mapped_records(stage_rows(decoded, np.asarray([anchor])))[0]
        pool = raw[prefix + '/pool_anchor_ids'].tolist()
        native = details['native_anchor_ids']['candidate']['one2one'][image]
        final = details['final_anchor_ids']['candidate']['one2one'][image]
        outcome = 'below_score' if prediction['confidence'] <= .25 else 'outside_top300' if anchor not in pool else 'suppressed' if anchor not in final else 'retained'
        link = None
        if outcome == 'suppressed':
            index = native.index(anchor)
            s = next(s for s in details['suppression']['candidate']['one2one'][image]['postclip_050_suppressed'] if s['native_prediction_index'] == index)
            other = native[s['suppressor_native_prediction_index']]
            link = {'suppressor_anchor': other, 'mutual_iou': s['iou']}
        if outcome == 'retained':
            pi = final.index(anchor)
            matched = [c['reference_id'] for c in current['cases'] if c['image'] == image and c['prediction_index'] == pi]
            outcome = 'matched' if matched else next(x['category'] for x in current['unmatched'] if x['image'] == image and x['prediction_index'] == pi)
        output.append({'reference_duplicate': old, 'candidate_same_anchor_prediction': prediction,
            'candidate_same_anchor_outcome': outcome, 'candidate_suppression': link,
            'candidate_original_owners': [{'reference_id': owner, 'detected': cases[owner]['detected'],
                'matched_anchor': cases[owner]['anchor'],
                'same_anchor_box_iou': _box_iou(prediction['bbox_xyxy'], gold[image][cases[owner]['reference_index']]['bbox_xyxy'])}
                for owner in old['matched_reference_owners']]})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol_path = args.repo / 'docs/thesis/evidence/training-label-return-r114/protocol.json'
    need(sha(protocol_path) == PROTOCOL_SHA, 'Frozen protocol changed')
    protocol = read(protocol_path)
    for name, expected in protocol['inputs'].items():
        need(sha(args.evidence / name) == expected, f'Input hash changed: {name}')
    summary = read(args.evidence / 'evaluation/summary.json')
    details = read(args.evidence / 'evaluation/details.json.gz')
    native = read(args.evidence / 'evaluation/native-predictions.json.gz')
    traces = read(args.evidence / 'evaluation/traces.json')
    raw = np.load(args.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False)
    measurement, replay = original.score_outputs(args.repo, native['predictions'], native['anchor_ids'])
    need(measurement == summary['measurement'], 'Returned measurement replay differs')
    need(replay == details, 'Returned details replay differs')
    gold = original.read_refs(args.repo)['r111']
    for t in traces:
        d = raw[t['array_prefix'] + '/decoded']
        need(d.shape == (1, 11, 19320) and d.dtype == np.float32 and np.isfinite(d).all(), 'Decoded contract differs')
        need(hashlib.sha256(d.tobytes()).hexdigest() == t['full_decoded_sha256'], 'Decoded hash differs')
    input_hashes = {(t['role'], t['head'], t['image_id']): (t['image_sha256'], t['input_tensor_sha256']) for t in traces}
    for image in gold:
        need(len({input_hashes[(r, h, image)] for r in ROLES for h in ('one2one', 'one2many')}) == 1,
            'Paired inference pixels differ')
        for role in ROLES:
            prefix = f'{role}/one2one/{image}'
            d, pool = raw[prefix + '/decoded'], raw[prefix + '/pool_anchor_ids']
            need(pool.shape == (300,) and len(set(pool.tolist())) == 300, 'Primary pool differs')
            stage = stage_rows(d, pool)
            need(np.array_equal(stage[None], raw[prefix + '/stage_input']), 'Primary stage reconstruction differs')
            need(float(d[0, 4, pool].min()) >= float(np.delete(d[0, 4], pool).max()), 'Top300 ordering differs')
            mask = stage[:, 4] > .25
            rows, ids = stage[mask], pool[mask].tolist()
            need(np.array_equal(rows, raw[prefix + '/preclip_rows']), 'Selected native rows differ')
            need(ids == raw[prefix + '/selected_anchor_ids'].tolist() == native['anchor_ids'][role]['one2one'][image],
                'Selected anchor identities differ')
            need(mapped_records(rows) == native['predictions'][role]['one2one'][image], 'Mapped primary records differ')
    actual = {r: details['references']['r111'][r]['one2one'] for r in ROLES}
    for role in ROLES:
        m, d = evaluate(gold, details['predictions'][role]['one2one'], details['final_anchor_ids'][role]['one2one'])
        need(m == summary['measurement']['references']['r111'][role]['one2one'] and d == actual[role], 'Local evaluator parity differs')
    stages = {role: stage_audit(raw, details, gold, role) for role in ROLES}
    corners, corner_rows = common_corners(details, gold)
    conditions = {}
    condition_details = {}
    for condition in protocol['counterfactuals']:
        name, receiver, donor = condition['name'], condition['geometry_and_keypoints'], condition['scores_and_native_pool']
        predictions, anchors, audits, native_rows, native_ids = {}, {}, {}, {}, {}
        for image in gold:
            receive = raw[f'{receiver}/one2one/{image}/decoded']
            score = raw[f'{donor}/one2one/{image}/decoded'][0, 4]
            pool = raw[f'{donor}/one2one/{image}/pool_anchor_ids']
            rows = stage_rows(receive, pool, score)
            mask = rows[:, 4] > .25
            records = mapped_records(rows[mask])
            ids = pool[mask].tolist()
            predictions[image], audits[image] = fixed_suppression(records, 'one2one')
            anchors[image] = [ids[i] for i in audits[image]['retained_native_prediction_indices']]
            native_rows[image], native_ids[image] = records, ids
        m, d = evaluate(gold, predictions, anchors)
        conditions[name] = {'geometry_and_keypoints': receiver, 'scores_and_native_pool': donor, 'measurement': m,
            'versus_reference': changes(actual['reference'], d), 'versus_candidate': changes(actual['candidate'], d)}
        condition_details[name] = {**d, 'predictions': predictions, 'final_anchor_ids': anchors,
            'native_predictions': native_rows, 'native_anchor_ids': native_ids, 'suppression': audits}
    extras = {}
    for role in ROLES:
        extras[role] = []
        for row in actual[role]['unmatched']:
            image, p = row['image'], row['prediction']
            vals = [_box_iou(p['bbox_xyxy'], target['bbox_xyxy']) for target in gold[image]]
            gi = int(np.argmax(vals)) if vals else None
            extras[role].append({**row, 'highest_reference_iou': vals[gi] if gi is not None else None,
                'highest_reference_id': f'{image}/R{gi + 1:03}' if gi is not None and vals[gi] > 0 else None})
    result = {'schema': 'training-label-return-r114-analysis-v1', 'protocol_sha256': PROTOCOL_SHA,
        'analysis_script_sha256': sha(Path(__file__)), 'input_hashes': protocol['inputs'],
        'verification': {'all_input_hashes': True, 'decoded_arrays_verified': len(traces),
            'all_four_measurements_exact': True, 'all_four_details_exact': True,
            'primary_stage_reconstructions_exact': 40, 'common_input_hashes': True,
            'local_evaluator_exact': True},
        'actual_measurement': measurement,
        'failure_counts': {r: dict(Counter(x['earliest_failure'] for x in stages[r])) for r in ROLES},
        'misses': {r: [x for x in stages[r] if not x['detected']] for r in ROLES},
        'actual_duplicate_owners': {r: actual[r]['duplicate_owners'] for r in ROLES},
        'same_anchor_duplicate_fates': duplicate_fates(raw, details, gold),
        'common_corner_comparison': corners, 'counterfactuals': conditions,
        'work': {'new_model_loads': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
            'counterfactual_conditions': len(conditions), 'counterfactual_image_evaluations': len(conditions) * len(gold)},
        'automatic_promotion': False, 'development_only': True}
    write(args.output / 'summary.json', result)
    write(args.output / 'all-reference-stages.json.gz', stages)
    write(args.output / 'common-endpoint-errors.json.gz', corner_rows)
    write(args.output / 'actual-extras.json', extras)
    write(args.output / 'counterfactual-details.json.gz', condition_details)
    print(json.dumps({'verification': result['verification'], 'failure_counts': result['failure_counts'],
        'common_corners': corners, 'counterfactuals': {k: v['measurement'] for k, v in conditions.items()}}, indent=2))


if __name__ == '__main__':
    main()
