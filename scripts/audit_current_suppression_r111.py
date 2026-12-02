#!/usr/bin/env python3
"""Describe existing suppression ledger entries for the two R111 suppression misses.

Reads saved native outputs and their original suppression ledger. No new NMS,
threshold choice, inference or candidate intervention is performed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from probe_current_failures_r111 import read, save, sha, need, iou_matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--r104-work', type=Path, required=True)
    ap.add_argument('--replay', type=Path, required=True)
    ap.add_argument('--cohort', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    native_path = args.r104_work/'return/evaluation/native-predictions.json.gz'
    details_path = args.r104_work/'return/evaluation/details.json.gz'
    native, details, replay, cohort = map(read, (native_path, details_path, args.replay, args.cohort))
    data = replay['references']['r111']['reference']['one2one']
    subject_rows = [r for r in cohort['residual_stages'] if r['stage'] == 'postclip_suppression']
    need([r['reference_id'] for r in subject_rows] == ['new_000009/R057', 'new_000086/R057'], 'Frozen suppression subject set differs')
    output = []
    for subject in subject_rows:
        image, gi = subject['image'], subject['reference_index']
        gold = replay['gold']['r111'][image]
        anchors = native['anchor_ids']['reference']['one2one'][image]
        values = native['predictions']['reference']['one2one'][image]
        ledger = details['suppression']['reference']['one2one'][image]
        need(ledger['postclip_070_prepass'] is None and ledger['strict_iou'] == .5, 'Suppression policy differs')
        boxes = np.asarray([r['bbox_xyxy'] for r in values], dtype=np.float64)
        ious = iou_matrix(boxes, gold)
        final = replay['final_anchor_ids']['reference']['one2one'][image]
        removed = {r['native_prediction_index']: r for r in ledger['postclip_050_suppressed']}
        matches = {r['anchor']: r['reference_id'] for r in data['cases'] if r['image'] == image and r['detected']}
        unmatched = {r['anchor']: r['category'] for r in data['unmatched'] if r['image'] == image}

        def describe(index):
            anchor = anchors[index]
            nearest = int(ious[index].argmax())
            fate = 'matched' if anchor in matches else unmatched.get(anchor, 'suppressed')
            return {'native_prediction_index': index, 'anchor': anchor,
                'prediction': values[index], 'iou_with_subject': float(ious[index, gi]),
                'maximum_r111_reference_iou': float(ious[index, nearest]),
                'maximum_iou_reference': image+f'/R{nearest+1:03d}',
                'eligible_r111_references': [image+f'/R{j+1:03d}' for j in np.flatnonzero(ious[index] >= .5)],
                'final_prediction_index': final.index(anchor) if anchor in final else None,
                'final_fate': fate, 'matched_reference': matches.get(anchor)}

        eligible = [i for i, r in enumerate(values) if ious[i, gi] >= .5 and r['confidence'] > .25]
        need(len(eligible) == subject['eligible_native_count'], 'Saved native eligibility count differs')
        records = []
        for index in eligible:
            need(index in removed, 'Eligible native output has no recorded suppressor')
            entry = removed[index]
            winner = entry['suppressor_native_prediction_index']
            pair = float(iou_matrix(boxes[index:index+1], [{'bbox_xyxy': boxes[winner].tolist()}])[0, 0])
            need(abs(pair-entry['iou']) <= 1e-12 and pair > .5, 'Saved pair IoU differs')
            need(anchors[winner] in final and anchors[index] not in final, 'Saved suppression fate differs')
            records.append({'is_frozen_selected_probe': anchors[index] == subject['anchor'],
                'removed': describe(index), 'suppressor': describe(winner),
                'postclip_pair_iou': pair, 'original_ledger': entry})
        need(sum(r['is_frozen_selected_probe'] for r in records) == 1, 'Frozen selected probe absent')
        output.append({'reference_id': subject['reference_id'], 'reference': gold[gi],
            'selected_anchor': subject['anchor'], 'all_eligible_above_gate_native_records': records})
    inputs = {'native_predictions': native_path, 'original_suppression_ledger': details_path,
              'r111_replay': args.replay, 'frozen_cohort': args.cohort}
    result = {'schema': 'r111-saved-suppression-competitors-v1', 'rows': output,
        'sources': {k: {'sha256': sha(p), 'bytes': p.stat().st_size} for k, p in inputs.items()},
        'runner_sha256': sha(__file__), 'model_loads': 0, 'model_forwards': 0,
        'new_suppression_applications': 0, 'threshold_sweeps': 0,
        'interpretation': 'Describes the already executed strict postclip IoU>0.50 suppression. Eligibility and final fate use the frozen R111 annotations. This does not measure a new postprocessing policy.'}
    save(args.output, result, True)
    for row in output:
        for r in row['all_eligible_above_gate_native_records']:
            a,b = r['removed'],r['suppressor']
            print(row['reference_id'], 'A'+str(a['anchor']), 'suppressed by A'+str(b['anchor']),
                  'pairIoU',r['postclip_pair_iou'],'subjectIoU',a['iou_with_subject'],b['iou_with_subject'],
                  'scores',a['prediction']['confidence'],b['prediction']['confidence'],'winner fate',b['final_fate'])


if __name__ == '__main__':
    main()
