#!/usr/bin/env python3
"""Verify the two already-executed R114 hybrids and all saved dense-stage audit rows.

This review creates no new conditions, calls no model, and imports no root
analysis functions. It independently checks the supplied hybrid native records
against their declared dense donors, then uses the separate scalar audit scorer.

Set R114_REPO, R114_EVIDENCE, R114_REVIEW_OUTPUT and R114_ANALYSIS_OUTPUT.
Run verify_saved_evaluation.py first to populate R114_REVIEW_OUTPUT.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

import verify_saved_evaluation as v

sys.path.insert(0, str(v.REPO / 'scripts'))
import run_training_labels_r113 as frozen

ROOT_OUT = v.environment_path('R114_ANALYSIS_OUTPUT')


def mapping(dense, anchor, score=None):
    row = dense[0, :, anchor]
    value = [float(x) for x in row]
    for axis in (1, 3, 6, 9):
        value[axis] = float(np.float32(row[axis] - np.float32(8)))
    for axis in (0, 2, 5, 8):
        value[axis] = min(1280., max(0., value[axis]))
    for axis in (1, 3, 6, 9):
        value[axis] = min(720., max(0., value[axis]))
    return {'class_id': 0, 'bbox_xyxy': value[:4],
            'confidence': value[4] if score is None else float(score),
            'keypoints': [value[5:8], value[8:11]]}


def boxes_from(dense):
    out = dense[0, :4].T.copy()
    out[:, 1] = np.maximum(np.float32(0), np.minimum(np.float32(720), out[:, 1] - np.float32(8)))
    out[:, 3] = np.maximum(np.float32(0), np.minimum(np.float32(720), out[:, 3] - np.float32(8)))
    out[:, 0] = np.maximum(np.float32(0), np.minimum(np.float32(1280), out[:, 0]))
    out[:, 2] = np.maximum(np.float32(0), np.minimum(np.float32(1280), out[:, 2]))
    return out.astype(np.float64)


def direct_ious(boxes, g):
    intersection = np.maximum(0., np.minimum(boxes[:, 2], g[2]) - np.maximum(boxes[:, 0], g[0])) * \
        np.maximum(0., np.minimum(boxes[:, 3], g[3]) - np.maximum(boxes[:, 1], g[1]))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    ga = (g[2] - g[0]) * (g[3] - g[1])
    return intersection / (area + ga - intersection)


def changed(before, after):
    a, b = [{r['reference_id']: r for r in x['cases']} for x in (before, after)]
    return {'gained': sorted(k for k in a if not a[k]['detected'] and b[k]['detected']),
            'lost': sorted(k for k in a if a[k]['detected'] and not b[k]['detected']),
            'pair_changes': {str(n): {'gained': sorted(k for k in a if not a[k]['within' + str(n)] and b[k]['within' + str(n)]),
                                     'lost': sorted(k for k in a if a[k]['within' + str(n)] and not b[k]['within' + str(n)])} for n in (5, 10)}}


def main():
    protocol_path = v.REPO / 'docs/thesis/evidence/training-label-return-r114/protocol.json'
    protocol = v.read(protocol_path)
    expected_protocol_sha = '57024f898a46ddc8bbe98996771f0087904fb1e622fcb0ceae235ab5d5e14073'
    assert v.sha(protocol_path) == expected_protocol_sha
    source_script = v.REPO / 'scripts/analyze_training_label_return_r114.py'
    result = v.read(ROOT_OUT / 'summary.json')
    assert result['analysis_script_sha256'] == v.sha(source_script)
    for relative, expected in protocol['inputs'].items():
        assert v.sha(v.RETURN / relative) == expected, relative
    saved = v.read(v.RETURN / 'evaluation/native-predictions.json.gz')
    details = v.read(v.RETURN / 'evaluation/details.json.gz')
    returned = v.read(v.RETURN / 'evaluation/summary.json')
    traces = v.read(v.RETURN / 'evaluation/traces.json')
    hybrid_details = v.read(ROOT_OUT / 'counterfactual-details.json.gz')
    expected_stages = v.read(ROOT_OUT / 'all-reference-stages.json.gz')
    gold = frozen.read_refs(v.REPO)['r111']
    dense_checks, diagonal_checks, pool_ties, native_rows_verified = 0, 0, 0, 0
    nearest_score_margin, nearest_iou_margin = math.inf, math.inf
    report_stages = {}
    with np.load(v.RETURN / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as archive:
        for trace in traces:
            dense = archive[trace['array_prefix'] + '/decoded']
            assert dense.dtype == np.float32 and dense.shape == (1, 11, 19320) and np.isfinite(dense).all()
            assert hashlib.sha256(dense.tobytes()).hexdigest() == trace['full_decoded_sha256']
            dense_checks += 1
        inputs = {(t['role'], t['head'], t['image_id']): (t['image_sha256'], t['input_tensor_sha256']) for t in traces}
        for image in gold:
            assert len({inputs[(role, head, image)] for role in v.ROLES for head in v.HEADS}) == 1
        for role in v.ROLES:
            rows_for_role = []
            cases = {c['reference_id']: c for c in details['references']['r111'][role]['one2one']['cases']}
            for image, targets in sorted(gold.items()):
                prefix = f'{role}/one2one/{image}'
                dense, pool = archive[prefix + '/decoded'], archive[prefix + '/pool_anchor_ids']
                assert pool.shape == (300,) and len(set(pool.tolist())) == 300 and int(pool.min()) >= 0 and int(pool.max()) < 19320
                scores = dense[0, 4]
                pool_scores = scores[pool]
                assert np.all(pool_scores[:-1] >= pool_scores[1:])
                outside = np.ones(19320, dtype=bool)
                outside[pool] = False
                assert pool_scores.min() >= scores[outside].max()
                pool_ties += int(np.count_nonzero(pool_scores[:-1] == pool_scores[1:]))
                nearest_score_margin = min(nearest_score_margin, float(np.abs(scores.astype(float) - .25).min()))
                stage = np.empty((300, 12), dtype=np.float32)
                for j, anchor in enumerate(pool):
                    r = dense[0, :, anchor]
                    stage[j, :5] = r[:5]
                    stage[j, 5] = 0
                    stage[j, 6:] = r[5:]
                assert np.array_equal(stage[None], archive[prefix + '/stage_input'])
                selected = [int(a) for a in pool if scores[a] > .25]
                assert selected == archive[prefix + '/selected_anchor_ids'].tolist() == saved['anchor_ids'][role]['one2one'][image]
                assert np.array_equal(stage[stage[:, 4] > .25], archive[prefix + '/preclip_rows'])
                assert [mapping(dense, a) for a in selected] == saved['predictions'][role]['one2one'][image]
                diagonal_checks += 1
                boxes = boxes_from(dense)
                final_ids = details['final_anchor_ids'][role]['one2one'][image]
                final_set, pool_set = set(final_ids), set(pool.tolist())
                removals = {selected[s['native_prediction_index']]: selected[s['suppressor_native_prediction_index']]
                            for s in details['suppression'][role]['one2one'][image]['postclip_050_suppressed']}
                for gi, target in enumerate(targets):
                    identity = f'{image}/R{gi + 1:03}'
                    overlaps = direct_ious(boxes, target['bbox_xyxy'])
                    nearest_iou_margin = min(nearest_iou_margin, float(np.abs(overlaps - .5).min()))
                    eligible = np.flatnonzero(overlaps >= .5).tolist()
                    gated = [a for a in eligible if scores[a] > .25]
                    pooled = [a for a in gated if a in pool_set]
                    final = [a for a in pooled if a in final_set]
                    case = cases[identity]
                    if case['detected']:
                        category = 'matched'
                    else:
                        gates = [('no_eligible_geometry', eligible), ('score', gated), ('top300', pooled), ('postclip_suppression', final)]
                        category = next((name for name, values in gates if not values), 'matching_competition')
                    best = min(eligible, key=lambda a: (-float(scores[a]), a)) if eligible else None
                    best_iou = int(np.argmax(overlaps))
                    links = []
                    if not case['detected']:
                        for a in pooled:
                            if a in removals:
                                b = removals[a]
                                links.append({'anchor': a, 'score': float(scores[a]), 'target_iou': float(overlaps[a]),
                                              'suppressor_anchor': b, 'suppressor_score': float(scores[b]),
                                              'suppressor_target_iou': float(overlaps[b]), 'mutual_iou': v.iou(boxes[a], boxes[b])})
                    rows_for_role.append({'role': role, 'image': image, 'reference_id': identity,
                        'known_corners': sum(k[2] == 2 for k in target['keypoints']), 'reference_box': target['bbox_xyxy'],
                        'detected': case['detected'], 'matched_anchor': case['anchor'], 'earliest_failure': category,
                        'eligible_dense_count': len(eligible), 'eligible_above_score_count': len(gated),
                        'eligible_top300_count': len(pooled), 'eligible_final_count': len(final),
                        'best_eligible_anchor': best, 'best_eligible_score': float(scores[best]) if best is not None else None,
                        'best_eligible_iou': float(overlaps[best]) if best is not None else None,
                        'best_eligible_box': boxes[best].tolist() if best is not None else None,
                        'highest_iou_anchor': best_iou, 'highest_iou': float(overlaps[best_iou]),
                        'highest_iou_score': float(scores[best_iou]), 'eligible_final_anchors': final, 'suppression_links': links})
            report_stages[role] = rows_for_role
        v.compare(report_stages, expected_stages, 'dense-stage-audit')
        observed_failure_counts = {role: dict(Counter(row['earliest_failure'] for row in rows)) for role, rows in report_stages.items()}
        assert observed_failure_counts == result['failure_counts']
        reviewed_conditions = {}
        for condition in protocol['counterfactuals']:
            name, geometry, scores_from = condition['name'], condition['geometry_and_keypoints'], condition['scores_and_native_pool']
            outputs = hybrid_details[name]
            for image in gold:
                dense = archive[f'{geometry}/one2one/{image}/decoded']
                score_dense = archive[f'{scores_from}/one2one/{image}/decoded']
                pool = archive[f'{scores_from}/one2one/{image}/pool_anchor_ids'].tolist()
                selected = [a for a in pool if score_dense[0, 4, a] > .25]
                assert selected == outputs['native_anchor_ids'][image]
                assert [mapping(dense, a, score_dense[0, 4, a]) for a in selected] == outputs['native_predictions'][image]
                native_rows_verified += len(selected)
            # Audit the existing saved records; do not introduce another hybrid.
            native, anchors = deepcopy(saved['predictions']), deepcopy(saved['anchor_ids'])
            native['reference']['one2one'] = outputs['native_predictions']
            anchors['reference']['one2one'] = outputs['native_anchor_ids']
            measure, audited = v.independent(native, anchors, gold)
            comparison_details = audited['references']['r111']['reference']['one2one']
            measurement = measure['references']['r111']['reference']['one2one']
            v.compare(measurement, result['counterfactuals'][name]['measurement'], name + '/measurement')
            for key in ('predictions', 'final_anchor_ids', 'suppression'):
                v.compare(audited[key]['reference']['one2one'], outputs[key], name + '/' + key)
            for key, value in comparison_details.items():
                v.compare(value, outputs[key], name + '/' + key)
            for baseline in v.ROLES:
                expected_changes = changed(details['references']['r111'][baseline]['one2one'], comparison_details)
                assert expected_changes == result['counterfactuals'][name]['versus_' + baseline]
            donor_detected = {c['reference_id'] for c in details['references']['r111'][scores_from]['one2one']['cases'] if c['detected']}
            hybrid_detected = {c['reference_id'] for c in comparison_details['cases'] if c['detected']}
            assert donor_detected == hybrid_detected
            reviewed_conditions[name] = {'exact_native_donor_record_reconstruction': True, 'full_independent_measurement_and_details_check': True,
                                        'all_detected_reference_ids_equal_score_donor': True,
                                        'missed_duplicates_other': [measurement['detection'][k] for k in ('fn', 'duplicate_fp', 'other_fp')]}
        fate_checks = []
        for fate in result['same_anchor_duplicate_fates']:
            old = fate['reference_duplicate']
            image, anchor = old['image'], old['anchor']
            dense = archive[f'candidate/one2one/{image}/decoded']
            prediction = mapping(dense, anchor)
            assert prediction == fate['candidate_same_anchor_prediction']
            native = details['native_anchor_ids']['candidate']['one2one'][image]
            final = details['final_anchor_ids']['candidate']['one2one'][image]
            assert prediction['confidence'] > .25 and anchor in native and anchor not in final
            removal = next(x for x in details['suppression']['candidate']['one2one'][image]['postclip_050_suppressed'] if x['native_prediction_index'] == native.index(anchor))
            assert fate['candidate_same_anchor_outcome'] == 'suppressed'
            assert fate['candidate_suppression'] == {'suppressor_anchor': native[removal['suppressor_native_prediction_index']], 'mutual_iou': removal['iou']}
            candidate_cases = {c['reference_id']: c for c in details['references']['r111']['candidate']['one2one']['cases']}
            for owner in fate['candidate_original_owners']:
                case = candidate_cases[owner['reference_id']]
                assert owner['detected'] == case['detected'] and owner['matched_anchor'] == case['anchor']
                v.compare(v.iou(prediction['bbox_xyxy'], gold[image][case['reference_index']]['bbox_xyxy']), owner['same_anchor_box_iou'], 'duplicate-fate-iou')
            fate_checks.append({'image': image, 'anchor': anchor, 'suppressed': True})
    own_endpoints = v.read(v.OUT / 'common-endpoint-analysis.json')['one2one']
    common = result['common_corner_comparison']
    assert common['common_available'] == own_endpoints['common_available']
    assert common['paired']['improved'] == own_endpoints['endpoints_smaller_error']
    assert common['paired']['worsened'] == own_endpoints['endpoints_larger_error']
    for role in v.ROLES:
        for ours, theirs in [('mean', 'mean_px'), ('median', 'median_px'), ('p95', 'p95_px')]:
            v.compare(own_endpoints['common_error_distributions'][role][ours], common['arms'][role][theirs], 'common-corner/' + role + '/' + ours)
    assert not [k for k in sys.modules if k.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}]
    receipt = {'schema': 'r114-independent-root-diagnostics-review-v1', 'passed': True,
        'protocol_sha256': expected_protocol_sha, 'analysis_script_sha256': v.sha(source_script),
        'review_script_sha256': v.sha(Path(__file__)),
        'output_hashes': {name: v.sha(ROOT_OUT / name) for name in (
            'actual-extras.json', 'all-reference-stages.json.gz', 'common-endpoint-errors.json.gz',
            'counterfactual-details.json.gz', 'summary.json')},
        'decoded_arrays_sha_verified': dense_checks, 'exact_primary_stage_and_mapping_diagonals': diagonal_checks,
        'adjacent_score_ties_in_donor_pools': pool_ties, 'donor_pools_monotonically_sorted_and_top300': True,
        'minimum_dense_score_distance_to_cutoff': nearest_score_margin,
        'minimum_dense_iou_distance_to_match_cutoff': nearest_iou_margin,
        'all_reference_stage_rows_verified': sum(map(len, report_stages.values())), 'failure_counts': observed_failure_counts,
        'hybrid_native_records_verified_against_declared_donors': native_rows_verified,
        'existing_conditions_reviewed': reviewed_conditions, 'same_anchor_duplicate_fates_verified': fate_checks,
        'common_endpoint_comparison_independently_verified': True, **v.CHECK,
        'new_conditions': 0, 'model_imports': 0, 'model_loads': 0, 'model_forwards': 0, 'optimizer_updates': 0,
        'limitations': ['The score donor changes the entire score vector, strict-gate selection and top300 pool, and downstream ordering; it is not an isolated score-calibration test.',
            'Geometry donor includes all box coordinates, both keypoint coordinates and both keypoint confidence channels.',
            'Shared dense anchors establish spatial indexing only; they do not establish shared physical-object ownership.',
            'Earliest-failure categories describe the fixed saved outputs, not the training cause; a box crossing IoU 0.5 would change its category.',
            'No eligible box above score was lost to top300 in either actual arm; raising top300 has no observed recall benefit here.',
            'Zero formal duplicates does not prove all physical duplicate predictions are gone: matching uses annotated ownership and IoU at least 0.5.',
            'The two hybrids are synthetic interventions on one development run; their results are nonadditive and are not deployable detector results.']}
    v.save('root-diagnostics-review.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
