#!/usr/bin/env python3
"""Describe retained R115 records only; no native assignment/model execution."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root, evidence = map(Path, sys.argv[1:3])
read = lambda p: json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
result = read(root / 'results.json')
for name, expected in result['artifacts'].items():
    assert sha(root / name) == expected
rows, probes, cohort = [read(root / n) for n in ('all-reference-assignments.json.gz', 'highlighted-probes.json.gz', 'cohort.json')]
index = {(r['role'], r['condition'], r['reference_id']): r for r in rows}
probe_index = {(r['role'], r['condition'], r['probe_id']): r for r in probes}
details = read(evidence / 'evaluation/details.json.gz')

def brief(a):
    return {k: a[k] for k in ('anchor', 'score', 'quality_target', 'clipped_reference_iou', 'pair_ciou', 'pair_oks',
        'pair_quality', 'alignment_metric', 'saved_final_selected', 'negative_own_logit_derivative_unscaled',
        'negative_own_logit_derivative_scaled')}

summary = {'schema': 'r115-retained-assignment-description-v1', 'source_result_sha256': sha(root / 'results.json'),
           'source_script_sha256': sha(Path(__file__)), 'roles': {}, 'candidate_misses': [], 'candidate_extra_observations': [],
           'candidate_control_observations': [], 'native_calls': 0, 'model_forwards': 0, 'gradient_calls': 0}
with np.load(root / 'assignment-arrays.npz', allow_pickle=False) as arrays:
    for role in ('candidate', 'reference'):
        before = [r for r in rows if r['role'] == role and r['condition'] == 'native_pose']
        changed, groups, correct = [], {}, {}
        for k in (0, 1, 2):
            group = [r for r in before if r['known_corners'] == k]
            q_changes, iou_changes, identities = [], [], 0
            for old in group:
                new = index[role, 'single_corner_ciou', old['reference_id']]
                assert len(old['assigned']) == len(new['assigned']) == 1
                a, b = old['assigned'][0], new['assigned'][0]
                q_changes.append(b['quality_target'] - a['quality_target'])
                iou_changes.append(b['clipped_reference_iou'] - a['clipped_reference_iou'])
                if a['anchor'] != b['anchor']:
                    identities += 1
                    changed.append({'reference_id': old['reference_id'], 'known_corners': k, 'saved_detected': old['saved_detected'],
                        'native': brief(a), 'single_corner_ciou': brief(b),
                        'evaluator_eligibility_gained': a['clipped_reference_iou'] < .5 <= b['clipped_reference_iou'],
                        'evaluator_eligibility_lost': b['clipped_reference_iou'] < .5 <= a['clipped_reference_iou']})
                if k in (0, 2):
                    assert a['anchor'] == b['anchor'] and a['quality_target'] == b['quality_target']
                    assert a['negative_own_logit_derivative_unscaled'] == b['negative_own_logit_derivative_unscaled']
            groups[str(k)] = {'references': len(group), 'assigned_anchor_changes': identities,
                'q_change_signs': dict(Counter('increase' if v > 0 else 'decrease' if v < 0 else 'equal' for v in q_changes)),
                'assigned_iou_change_signs': dict(Counter('increase' if v > 0 else 'decrease' if v < 0 else 'equal' for v in iou_changes))}
        for condition in ('native_pose', 'single_corner_ciou'):
            distribution = Counter()
            for case in details['references']['r111'][role]['one2one']['cases']:
                if not case['detected']: continue
                key = f'{role}/{condition}/{case["image"]}/'; anchor = case['anchor']
                fg, owner = bool(arrays[key + 'fg'][anchor]), int(arrays[key + 'owner'][anchor])
                distribution['background' if not fg else 'foreground_same_reference' if owner == case['reference_index'] else 'foreground_other_reference'] += 1
            correct[condition] = dict(distribution)
        summary['roles'][role] = {'known_corner_groups': groups, 'changed_references': changed,
                                  'saved_correct_final_output_assignment': correct}
    for identity in cohort['candidate_misses']:
        a, b = [index['candidate', condition, identity] for condition in ('native_pose', 'single_corner_ciou')]
        summary['candidate_misses'].append({'reference_id': identity, 'known_corners': a['known_corners'],
            'saved_failure_stage': a['saved_failure_stage'], 'native': brief(a['assigned'][0]),
            'single_corner_ciou': brief(b['assigned'][0]), 'native_best_eligible_probe': a['best_eligible_probe'],
            'alternative_best_eligible_probe': b['best_eligible_probe']})
    for probe in cohort['probes']:
        if probe['category'] != 'extra' and 'control' not in probe['category']: continue
        a, b = [probe_index['candidate', condition, probe['probe_id']]['observation'] for condition in ('native_pose', 'single_corner_ciou')]
        target = 'candidate_extra_observations' if probe['category'] == 'extra' else 'candidate_control_observations'
        summary[target].append({**probe, 'native': a, 'single_corner_ciou': b})
summary['interpretation_limits'] = [
    'Assignment labels are a current reference-conditioned training-objective diagnostic, not physical ownership or historical TRAIN labels.',
    'Above-score-gate counts refer to fixed scores on newly selected training anchors. No scores, boxes, final detections or recognition totals changed.',
    'Zero/two-known positive identities and q are unchanged here, but their scaled derivatives can change through the shared per-image target-score normalizer.',
    'Some correct final detections are native assignment background; background status cannot be used as an inference-time rejection rule.',
    'Only one-known pair-quality treatment was executed. No outcome-driven coefficient selection, extra ablation or additional native/model call occurred.'
]
(root / 'interpretation.json').write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + '\n')
print(json.dumps({'candidate_anchor_changes': len(summary['roles']['candidate']['changed_references']),
                  'candidate_changed_detected_references': sum(x['saved_detected'] for x in summary['roles']['candidate']['changed_references']),
                  'candidate_correct_output_assignment': summary['roles']['candidate']['saved_correct_final_output_assignment'],
                  'extra_observations': len(summary['candidate_extra_observations']), 'misses': len(summary['candidate_misses'])}, indent=2))
