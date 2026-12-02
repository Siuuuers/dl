#!/usr/bin/env python3
"""One fixed same-anchor, box-supported score average on the saved R104 output.

Write the protocol first, then execute. No model or training operation occurs.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from audit_initialization_cases_r105 import box_iou_many, dense_boxes, load, sha
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression
import run_initialization_r104 as driver

SOURCE = '007cecb6e3918b1a1299c31a647648915aa2f0e0'
RETURN = 'e6a08a907bf674f25ede7ee793621e5311230297'
AUDIT_SOURCE = '3d22a96d4764469fa3b712519e717a374642239a'
SUMMARY_SHA = '94add1259a806f81939fca7ba1e29c115a9cac49073e707f38fee5e8fb3e2226'
REFERENCE_SHA = 'd3d5c1b57cda17f6d39564c2d86daef6c8432f1bfd7e8d093c4813294a093d00'
ROLES = ('reference', 'candidate')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def save(path, value):
    path.write_bytes(encoded(value))


def save_packed(path, value):
    path.write_bytes(gzip.compress(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode(), mtime=0))


def checked_inputs(root, returned):
    require(sha(returned / 'evaluation/summary.json') == SUMMARY_SHA, 'Pinned summary differs')
    summary = load(returned / 'evaluation/summary.json')
    require(summary['source'] == SOURCE, 'Executed source differs')
    hashes = {'evaluation/summary.json': SUMMARY_SHA, 'references/r102/manifest.json': REFERENCE_SHA}
    hashes.update({'evaluation/' + name: value for name, value in summary['evidence_sha256'].items()})
    for name, expected in hashes.items():
        require(sha(returned / name) == expected, 'Returned input differs: ' + name)
    source_hashes = {}
    for name, commit in (
        ('scripts/audit_initialization_cases_r105.py', AUDIT_SOURCE),
        ('scripts/run_initialization_r104.py', SOURCE),
        ('scripts/run_current_heads_r75.py', SOURCE),
        ('scripts/run_one2one_background_r94.py', SOURCE),
    ):
        expected = hashlib.sha256(subprocess.check_output(['git', 'show', commit + ':' + name], cwd=root)).hexdigest()
        require(sha(root / name) == expected, 'Inherited source differs: ' + name)
        source_hashes[name] = {'commit': commit, 'sha256': expected}
    return summary, hashes, source_hashes


def protocol(inputs, sources):
    return {
        'schema': 'r106-same-anchor-score-protocol-v1',
        'scope': 'One retrospective fixed-output operational diagnostic; defined after baseline/full-cohort inspection and before candidate execution',
        'result_commit': RETURN, 'executed_model_source': SOURCE,
        'input_sha256': inputs, 'inherited_source': sources,
        'roles': list(ROLES),
        'algorithm': [
            'Pair one-to-one and one-to-many dense predictions at the same anchor index; do not perform nearest-box matching.',
            'Decode each head using its own xyxy/xywh convention and map/clip boxes to original-image pixels.',
            'Compute same-anchor cross-head box IoU in float64. If IoU>=0.50, replace the one-to-one score by an equal arithmetic mean of the two float32 scores; otherwise retain its original score.',
            'Retain each anchor\'s one-to-one box, class and all keypoint values.',
            'Recompute one-to-one top300 by descending modified score, apply the existing strict score>0.25 gate and the existing postclip hard NMS with IoU>0.50.',
        ],
        'arithmetic': 'Supported score = float32((one2one_score + one2many_score) * 0.5); all input probabilities are float32.',
        'top300_gate': 'Before candidate execution, exact full300 original-anchor order, selected preclip rows, mapped records, suppression and complete scoring must replay. Candidate execution stops if selected300 scores or the300/301 boundary have unresolved ties.',
        'top300_tie_policy': 'Stable score sort by original dense index; no unresolved candidate top300/boundary tie is accepted as native-equivalent.',
        'support_iou_inclusive': .50, 'score_cutoff_strict': .25, 'additional_nms_iou_strict': .50,
        'ground_truth_use': 'Reference labels are used only for scoring and later diagnostics; the operational rule receives no reference boxes, corners, visibility or identity.',
        'evaluation': 'Both initializers, fixed R102658 references, all583 complete pairs, empty images and invalid outputs retained.',
        'acceptance': 'Do not adopt unless misses, duplicate extras and other extras are all no worse, with at least one strictly better; retain corner changes and empty-image outcomes even if primary counts pass.',
        'no_variants_or_sweep': True, 'no_max_score_rule': True, 'no_known_corner_gate': True,
        'no_geometry_or_keypoint_averaging': True, 'no_model_calls': True, 'no_training': True,
        'prior_difference': 'R93 paired-box averaging and R94 corner-corroborated averaging paired selected rows, changed box coordinates and retained one-to-one scores. This rule instead changes dense same-anchor scores and therefore may change threshold passage, suppression order and final representatives.',
        'limits': 'Heads share a model and are not independent evidence. A box-overlap gate does not guarantee correct physical extent. Final selected boxes/corners can change because anchor representatives change.',
    }


def top300(scores):
    order = np.argsort(-scores, kind='stable')
    pool = order[:300]
    require(len(np.unique(scores[pool])) == 300, 'Unresolved score ties inside top300')
    require(scores[order[299]] > scores[order[300]], 'Unresolved score tie at top300 boundary')
    return pool


def preclip_rows(decoded, scores, ids):
    return np.concatenate((decoded[0, :4, :][:, ids].T, scores[ids, None],
        np.zeros((len(ids), 1), np.float32), decoded[0, 5:, :][:, ids].T), axis=1)


def aligned_iou(first, second):
    first, second = first.astype(np.float64), second.astype(np.float64)
    intersection = np.maximum(0, np.minimum(first[:, 2:], second[:, 2:]) - np.maximum(first[:, :2], second[:, :2])).prod(axis=1)
    area_a = np.maximum(0, first[:, 2:] - first[:, :2]).prod(axis=1)
    area_b = np.maximum(0, second[:, 2:] - second[:, :2]).prod(axis=1)
    union = area_a + area_b - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def score_only_rule(one, many):
    """Prediction-only transformation; reference labels are deliberately absent."""
    _, boxes_one = dense_boxes(one, 'one2one')
    _, boxes_many = dense_boxes(many, 'one2many')
    overlaps = aligned_iou(boxes_one, boxes_many)
    support = overlaps >= .50
    values = one[0, 4].copy()
    values[support] = (one[0, 4, support] + many[0, 4, support]) * np.float32(.5)
    return values, overlaps, support


def compact_metrics(value):
    d = value['detection']
    return {'fronts': d['gold_count'], 'detected': d['tp'], 'misses': d['fn'],
        'duplicates': d['duplicate_fp'], 'other_extras': d['other_fp'], 'all_extras': d['fp'],
        'within5': value['pairs']['within5'], 'within10': value['pairs']['within10'],
        'complete_pair_denominator': value['pairs']['eligible'], 'empty_image_outputs': value['empty_image_outputs'],
        'invalid_outputs': value['invalid_outputs'], 'known_corner_groups': value['known_corner_groups']}


def paired_changes(before, after):
    old = {r['reference_id']: r for r in before}
    new = {r['reference_id']: r for r in after}
    require(set(old) == set(new) and len(old) == 658, 'Paired reference population differs')
    return {
        'gained': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
        'lost': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
        'changed_matched_anchors_among_jointly_detected': [
            {'reference_id': k, 'before': old[k]['anchor'], 'after': new[k]['anchor']}
            for k in sorted(old) if old[k]['detected'] and new[k]['detected'] and old[k]['anchor'] != new[k]['anchor']],
        'complete_pair_success_changes': {str(n): {
            'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
            'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])}
            for n in (5, 10)},
        'known_corner_outcomes_changed': [k for k in sorted(old) if old[k]['known_corner_outcomes'] != new[k]['known_corner_outcomes']],
    }


def changed_case_stages(root, returned, results, before, after, stages):
    """Reference-conditioned explanation after the fixed operational outputs exist."""
    references = driver.read_refs(root)['r102']
    output = {}
    with np.load(returned / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        for role, result in results.items():
            old_cases = {r['reference_id']: r for r in before['references']['r102'][role]['one2one']['cases']}
            new_cases = {r['reference_id']: r for r in after['references']['r102'][role]['one2one']['cases']}
            output[role] = []
            for reference_id in sorted(result['changes']['gained'] + result['changes']['lost']):
                old, new = old_cases[reference_id], new_cases[reference_id]
                image, index = old['image'], old['reference_index']
                one = arrays[role + '/one2one/' + image + '/decoded']
                many = arrays[role + '/one2many/' + image + '/decoded']
                scores, cross_iou, supported = score_only_rule(one, many)
                _, boxes = dense_boxes(one, 'one2one')
                ious = box_iou_many(boxes, references[image][index]['bbox_xyxy'])
                eligible = np.flatnonzero(ious >= .50)
                best = int(eligible[np.argmax(scores[eligible])]) if len(eligible) else None
                stage = next(r for r in stages if r['role'] == role and r['image'] == image)
                pool = set(stage['candidate_top300'])
                selected = set(stage['candidate_selected_anchor_ids'])
                final = set(after['final_anchor_ids'][role]['one2one'][image])
                above = {int(i) for i in eligible if scores[i] > .25}
                eligible_selected = above & selected
                eligible_final = above & final
                reason = ('matched' if new['detected'] else 'no_eligible_geometry' if best is None
                    else 'score_cutoff' if not above else 'top300_truncation' if not eligible_selected
                    else 'postclip_suppression' if not eligible_final else 'final_matching_competition')
                original_anchor = old['anchor']
                original_score = None if original_anchor is None else {
                    'anchor': original_anchor, 'one2one_score': float(one[0, 4, original_anchor]),
                    'one2many_score': float(many[0, 4, original_anchor]),
                    'cross_head_box_iou': float(cross_iou[original_anchor]), 'supported': bool(supported[original_anchor]),
                    'candidate_score': float(scores[original_anchor]), 'in_candidate_top300': original_anchor in pool,
                    'in_candidate_final_output': original_anchor in final}
                best_record = None if best is None else {'anchor': best, 'score': float(scores[best]),
                    'reference_iou': float(ious[best]),
                    'dense_score_rank_1based': int(np.flatnonzero(np.argsort(-scores, kind='stable') == best)[0]) + 1,
                    'in_candidate_top300': best in pool, 'in_candidate_final_output': best in final}
                output[role].append({'reference_id': reference_id, 'change': 'gained' if new['detected'] else 'lost',
                    'candidate_stage': reason, 'eligible_above_cutoff': len(above),
                    'eligible_native_selected': len(eligible_selected), 'eligible_final': len(eligible_final),
                    'highest_score_eligible': best_record, 'original_matched_anchor': original_score})
    return output


def execute(root, returned, output, write_only=False):
    output.mkdir(parents=True, exist_ok=True)
    summary, inputs, sources = checked_inputs(root, returned)
    expected = encoded(protocol(inputs, sources))
    protocol_path = output / 'score-protocol.json'
    if write_only:
        if protocol_path.exists():
            require(protocol_path.read_bytes() == expected, 'Existing protocol differs; preserved without overwrite')
        else:
            protocol_path.write_bytes(expected)
        print(json.dumps({'protocol_written': str(protocol_path), 'sha256': sha(protocol_path), 'candidate_executed': False}))
        return
    require(protocol_path.exists() and protocol_path.read_bytes() == expected, 'Write the exact protocol first with --write-protocol-only')
    protocol_sha = sha(protocol_path)
    native = load(returned / 'evaluation/native-predictions.json.gz')
    original = load(returned / 'evaluation/details.json.gz')
    traces = load(returned / 'evaluation/traces.json')
    lookup = {(t['role'], t['head'], t['image_id']): t for t in traces}
    baseline_native, baseline_ids = copy.deepcopy(native['predictions']), copy.deepcopy(native['anchor_ids'])
    baseline_checks = []
    with np.load(returned / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        require(len(arrays.files) == 400 and len(traces) == 80, 'Native inventory differs')
        for trace in traces:
            key = trace['array_prefix']
            decoded = arrays[key + '/decoded']
            require(hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256'], 'Decoded array hash differs')
            require(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(), 'Dense array contract differs')
            if trace['head'] != 'one2one':
                continue
            role, image = trace['role'], trace['image_id']
            scores = decoded[0, 4]
            pool = top300(scores)
            ids = pool[scores[pool] > .25]
            rows = preclip_rows(decoded, scores, ids)
            require(np.array_equal(pool, arrays[key + '/pool_anchor_ids']), 'Full baseline top300 order differs')
            require(np.array_equal(ids, arrays[key + '/selected_anchor_ids']), 'Baseline selected anchors differ')
            require(np.array_equal(rows, arrays[key + '/preclip_rows']), 'Baseline preclip records differ')
            records = mapped_records(rows)
            require(records == native['predictions'][role]['one2one'][image], 'Baseline mapped records differ')
            retained, audit = fixed_suppression(records, 'one2one')
            require(retained == original['predictions'][role]['one2one'][image] and audit == original['suppression'][role]['one2one'][image], 'Baseline final records/suppression differ')
            baseline_native[role]['one2one'][image], baseline_ids[role]['one2one'][image] = records, ids.tolist()
            baseline_checks.append({'role': role, 'image': image, 'full_top300_exact': True,
                'preclip_records_exact': True, 'selected_anchor_ids_exact': True, 'mapped_and_suppressed_records_exact': True})
        measured_before, details_before = driver.score_outputs(root, baseline_native, baseline_ids)
        require(measured_before == summary['measurement'] and details_before == original, 'Complete baseline scoring or identities differ')
        # This gate must complete before the candidate score transformation is called.
        require(sha(protocol_path) == protocol_sha, 'Protocol changed before candidate execution')
        candidate_native, candidate_ids = copy.deepcopy(baseline_native), copy.deepcopy(baseline_ids)
        support_rows, stage_rows = [], []
        for trace in traces:
            if trace['head'] != 'one2one':
                continue
            role, image, key = trace['role'], trace['image_id'], trace['array_prefix']
            partner = lookup[(role, 'one2many', image)]
            require(trace['input_tensor_sha256'] == partner['input_tensor_sha256'] and trace['image_sha256'] == partner['image_sha256'], 'Cross-head image/input identities differ')
            one, many = arrays[key + '/decoded'], arrays[partner['array_prefix'] + '/decoded']
            scores, overlaps, supported = score_only_rule(one, many)
            require(scores.dtype == np.float32 and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), 'Candidate score contract differs')
            require(np.array_equal(scores[~supported], one[0, 4, ~supported]), 'Unsupported scores changed')
            pool = top300(scores)
            ids = pool[scores[pool] > .25]
            candidate_records = mapped_records(preclip_rows(one, scores, ids))
            original_records = mapped_records(preclip_rows(one, one[0, 4], ids))
            for new, old in zip(candidate_records, original_records):
                require({k: v for k, v in new.items() if k != 'confidence'} == {k: v for k, v in old.items() if k != 'confidence'}, 'Per-anchor geometry/class/keypoints changed')
            candidate_native[role]['one2one'][image], candidate_ids[role]['one2one'][image] = candidate_records, ids.tolist()
            original_pool = arrays[key + '/pool_anchor_ids']
            support_rows.append({'role': role, 'image': image, 'dense_anchors': len(scores),
                'supported_anchors': int(supported.sum()), 'unsupported_anchors': int((~supported).sum()),
                'supported_baseline_top300': int(supported[original_pool].sum()), 'supported_candidate_top300': int(supported[pool].sum()),
                'baseline_above_cutoff': int((one[0, 4] > .25).sum()), 'candidate_above_cutoff': int((scores > .25).sum()),
                'crossed_up': int(((one[0, 4] <= .25) & (scores > .25)).sum()),
                'crossed_down': int(((one[0, 4] > .25) & (scores <= .25)).sum()),
                'score_increases': int((scores > one[0, 4]).sum()), 'score_decreases': int((scores < one[0, 4]).sum()),
                'top300_anchor_set_gained': sorted(set(pool.tolist()) - set(original_pool.tolist())),
                'top300_anchor_set_lost': sorted(set(original_pool.tolist()) - set(pool.tolist()))})
            # Keep exact score changes for the union of top300 pools, without a large low-score background dump.
            union = sorted(set(pool.tolist()) | set(original_pool.tolist()))
            stage_rows.append({'role': role, 'image': image, 'candidate_top300': pool.tolist(),
                'candidate_selected_anchor_ids': ids.tolist(),
                'anchor_scores': [{'anchor': i, 'support_iou': float(overlaps[i]), 'supported': bool(supported[i]),
                    'one2one_score': float(one[0, 4, i]), 'one2many_score': float(many[0, 4, i]), 'candidate_score': float(scores[i])}
                    for i in union]})
        measured_after, details_after = driver.score_outputs(root, candidate_native, candidate_ids)
    require(sha(protocol_path) == protocol_sha, 'Protocol changed during candidate execution')
    results = {}
    for role in ROLES:
        before = measured_before['references']['r102'][role]['one2one']
        after = measured_after['references']['r102'][role]['one2one']
        d0, d1 = before['detection'], after['detection']
        joint = all(d1[k] <= d0[k] for k in ('fn', 'duplicate_fp', 'other_fp')) and any(d1[k] < d0[k] for k in ('fn', 'duplicate_fp', 'other_fp'))
        change = paired_changes(details_before['references']['r102'][role]['one2one']['cases'], details_after['references']['r102'][role]['one2one']['cases'])
        results[role] = {'baseline': compact_metrics(before), 'score_candidate': compact_metrics(after),
            'changes': change, 'joint_primary_improvement': joint,
            'decision': 'Eligible for further review; not automatically promoted.' if joint else 'Reject this fixed rule for this arm: no joint primary improvement.'}
        require(measured_before['references']['r102'][role]['one2many'] == measured_after['references']['r102'][role]['one2many'], 'Unchanged diagnostic head was altered')
        for row in support_rows:
            if row['role'] != role:
                continue
            image = row['image']
            stage = next(r for r in stage_rows if r['role'] == role and r['image'] == image)
            support = {r['anchor']: r['supported'] for r in stage['anchor_scores']}
            final = details_after['final_anchor_ids'][role]['one2one'][image]
            row['final_outputs'] = len(final)
            row['supported_final_outputs'] = sum(support[i] for i in final)
    totals = {role: {k: sum(r[k] for r in support_rows if r['role'] == role) for k in (
        'dense_anchors', 'supported_anchors', 'unsupported_anchors', 'supported_baseline_top300', 'supported_candidate_top300',
        'baseline_above_cutoff', 'candidate_above_cutoff', 'crossed_up', 'crossed_down', 'score_increases', 'score_decreases',
        'final_outputs', 'supported_final_outputs')} for role in ROLES}
    explanations = changed_case_stages(root, returned, results, details_before, details_after, stage_rows)
    for role in ROLES:
        results[role]['changed_case_stage_audit'] = explanations[role]
    result = {'schema': 'r106-same-anchor-score-result-v1', 'status': 'completed', 'protocol_sha256': protocol_sha,
        'results': results, 'same_anchor_support_counts': totals, 'baseline_replay_images': len(baseline_checks),
        'model_deserializations': 0, 'model_forwards': 0, 'optimizer_updates': 0, 'annotation_edits': 0,
        'automatic_promotion': False, 'candidate_rules_tested': 1}
    save(output / 'score-summary.json', result)
    save(output / 'score-support.json', support_rows)
    save_packed(output / 'score-details.json.gz', {'candidate_scoring': details_after, 'candidate_stages': stage_rows})
    validation = {'schema': 'r106-same-anchor-score-validation-v1', 'status': 'passed',
        'script_sha256': sha(Path(__file__)), 'protocol_sha256_before_and_after': protocol_sha,
        'baseline_replay_preceded_candidate_construction': True, 'complete_baseline_details_exact': True,
        'full_top300_checks': baseline_checks, 'baseline_top300_and_candidate_top300_no_unresolved_ties': True,
        'decoded_hashes_verified': 80, 'inherited_source': sources, 'input_sha256': inputs,
        'per_anchor_geometry_class_keypoints_unchanged': True,
        'scope': 'Saved-array NumPy arithmetic; original native Torch/Torchvision operators and models were not executed.',
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
        'artifacts': {name: sha(output / name) for name in ('score-protocol.json', 'score-summary.json', 'score-support.json', 'score-details.json.gz')}}
    save(output / 'score-validation.json', validation)
    print(json.dumps({'status': 'completed', 'protocol_sha256': protocol_sha,
        'results': {role: {key: value for key, value in item.items() if key in ('baseline', 'score_candidate', 'joint_primary_improvement', 'decision')}
                    for role, item in results.items()}, 'candidate_rules_tested': 1}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--return-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--write-protocol-only', action='store_true')
    args = parser.parse_args()
    output = args.output or args.root / 'docs/thesis/evidence/quality-extent-r106'
    execute(args.root.resolve(), args.return_root.resolve(), output.resolve(), args.write_protocol_only)


if __name__ == '__main__':
    main()
