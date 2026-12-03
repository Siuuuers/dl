#!/usr/bin/env python3
"""Replay two frozen suppression alternatives on the R113 saved primary outputs.

No detector, training or new prediction generation. Use recovered evidence.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path

import run_training_labels_r113 as source
from analyze_training_label_return_r114 import evaluate, changes
from run_one2one_background_r94 import fixed_suppression
from pose_scoring import _box_iou

PROTOCOL_SHA = '64c5400be68f7099efea9445f10fa9144576ff28f2436e5634394bcb58c35fdd'
POLICIES = ('gaussian_soft_nms_050', 'diou_nms_050')
ROLES = ('reference', 'candidate')


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_text())


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == '.gz' else data)


def diou(a, b):
    overlap = _box_iou(a, b)
    distance = sum(((a[k] + a[k + 2]) / 2 - (b[k] + b[k + 2]) / 2) ** 2 for k in (0, 1))
    diagonal = sum((max(a[k + 2], b[k + 2]) - min(a[k], b[k])) ** 2 for k in (0, 1))
    penalty = distance / diagonal if diagonal else 0.
    return overlap - penalty, overlap, penalty


def suppress(records, policy):
    need(policy in POLICIES, 'Unexpected policy')
    need(all(math.isfinite(r['confidence']) and r['confidence'] > .25 and r['class_id'] == 0 for r in records),
        'Native score or class contract differs')
    scores = [float(r['confidence']) for r in records]
    remaining = set(range(len(records)))
    retained, events, dropped, exact_ties = [], [], [], 0
    while remaining:
        selected = min(remaining, key=lambda i: (-scores[i], i))
        if scores[selected] <= .25:
            dropped.extend({'native_index': i, 'reason': 'decayed_score', 'final_score': scores[i]}
                for i in sorted(remaining))
            break
        remaining.remove(selected)
        retained.append(selected)
        for index in sorted(remaining):
            if policy == 'gaussian_soft_nms_050':
                overlap = _box_iou(records[selected]['bbox_xyxy'], records[index]['bbox_xyxy'])
                if overlap > 0:
                    before = scores[index]
                    factor = math.exp(-(overlap * overlap) / .5)
                    scores[index] *= factor
                    events.append({'selected_native_index': selected, 'affected_native_index': index,
                        'iou': overlap, 'factor': factor, 'score_before': before, 'score_after': scores[index]})
            else:
                criterion, overlap, penalty = diou(records[selected]['bbox_xyxy'], records[index]['bbox_xyxy'])
                exact_ties += criterion == .5
                if criterion >= .5:
                    remaining.remove(index)
                    events.append({'selected_native_index': selected, 'affected_native_index': index,
                        'iou': overlap, 'center_penalty': penalty, 'diou': criterion})
                    dropped.append({'native_index': index, 'reason': 'diou_suppression', 'final_score': scores[index],
                        'suppressor_native_index': selected})
    final = []
    for index in retained:
        row = deepcopy(records[index])
        row['confidence'] = scores[index]
        final.append(row)
    need(len(retained) + len(dropped) == len(records), 'Proposal accounting differs')
    need(len(set(retained + [d['native_index'] for d in dropped])) == len(records), 'Proposal identities repeat')
    need(all(r['confidence'] > .25 for r in final), 'Strict final score gate differs')
    return final, {'retained_native_indices': retained, 'discarded': dropped, 'events': events,
        'final_scores_by_native_index': scores, 'exact_diou_threshold_ties': exact_ties}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--evidence', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    protocol_path = args.repo / 'docs/thesis/evidence/model-diagnostics-r115/postprocess-protocol.json'
    need(sha(protocol_path) == PROTOCOL_SHA, 'Frozen protocol changed')
    protocol = read(protocol_path)
    for name, expected in protocol['inputs'].items():
        need(sha(args.evidence / name) == expected, 'Input hash changed: ' + name)
    need(sha(args.repo / protocol['analysis_helper']['path']) == protocol['analysis_helper']['sha256'],
        'Frozen scoring helper changed')
    original = read(args.evidence / 'evaluation/summary.json')
    details = read(args.evidence / 'evaluation/details.json.gz')
    native = read(args.evidence / 'evaluation/native-predictions.json.gz')
    staging = read(args.evidence / 'staging.json')
    checked_source = 0
    for name, expected in staging['source_files_sha256'].items():
        need(sha(args.repo / name) == expected, 'Runtime source changed: ' + name)
        checked_source += 1
    gold = source.read_refs(args.repo)['r111']
    baselines, baseline_details = {}, {}
    for role in ROLES:
        predictions, anchors = {}, {}
        for image, records in native['predictions'][role]['one2one'].items():
            predictions[image], audit = fixed_suppression(records, 'one2one')
            need(audit == details['suppression'][role]['one2one'][image], 'Baseline suppression differs')
            need(predictions[image] == details['predictions'][role]['one2one'][image], 'Baseline predictions differ')
            anchors[image] = [native['anchor_ids'][role]['one2one'][image][i] for i in audit['retained_native_prediction_indices']]
            need(anchors[image] == details['final_anchor_ids'][role]['one2one'][image], 'Baseline anchors differ')
        m, d = evaluate(gold, predictions, anchors)
        need(m == original['measurement']['references']['r111'][role]['one2one'], 'Baseline measurement differs')
        need(d == details['references']['r111'][role]['one2one'], 'Baseline cases/details differ')
        baselines[role], baseline_details[role] = m, d
    results, evidence = {}, {}
    for policy in POLICIES:
        results[policy], evidence[policy] = {}, {}
        for role in ROLES:
            predictions, anchors, audits = {}, {}, {}
            for image, records in native['predictions'][role]['one2one'].items():
                predictions[image], audits[image] = suppress(records, policy)
                anchors[image] = [native['anchor_ids'][role]['one2one'][image][i]
                    for i in audits[image]['retained_native_indices']]
            m, d = evaluate(gold, predictions, anchors)
            changed = {}
            for image in gold:
                old = details['final_anchor_ids'][role]['one2one'][image]
                new = anchors[image]
                if old != new:
                    changed[image] = {'added_anchors': sorted(set(new) - set(old)),
                        'removed_anchors': sorted(set(old) - set(new)), 'ordered_anchor_list_equal': False}
            results[policy][role] = {'measurement': m, 'changes': changes(baseline_details[role], d),
                'changed_output_images': changed,
                'exact_diou_threshold_ties': sum(a['exact_diou_threshold_ties'] for a in audits.values())}
            evidence[policy][role] = {**d, 'predictions': predictions, 'anchors': anchors, 'suppression': audits}
    image = 'new_000008'
    ids = native['anchor_ids']['candidate']['one2one'][image]
    records = native['predictions']['candidate']['one2one'][image]
    pair = {str(a): {'native_index': ids.index(a), 'prediction': records[ids.index(a)]} for a in (239, 14759)}
    criterion, overlap, penalty = diou(pair['239']['prediction']['bbox_xyxy'], pair['14759']['prediction']['bbox_xyxy'])
    pair['pair_geometry'] = {'iou': overlap, 'center_penalty': penalty, 'diou': criterion,
        'single_gaussian_decay_factor': math.exp(-overlap ** 2 / .5),
        'single_gaussian_decayed_score_239': pair['239']['prediction']['confidence'] * math.exp(-overlap ** 2 / .5)}
    pair['outcomes'] = {policy: {str(a): {
        'retained': a in evidence[policy]['candidate']['anchors'][image],
        'final_score': evidence[policy]['candidate']['suppression'][image]['final_scores_by_native_index'][ids.index(a)]}
        for a in (239, 14759)} for policy in POLICIES}
    summary = {'schema': 'r115-postprocess-results-v1', 'protocol_sha256': PROTOCOL_SHA,
        'script_sha256': sha(Path(__file__)), 'input_hashes': protocol['inputs'],
        'baseline_gate': {'exact': True, 'image_scores': 40, 'source_files_verified': checked_source},
        'baseline': baselines, 'alternatives': results, 'suppression_pair_8_R001': pair,
        'work': protocol['budget_per_execution'], 'automatic_adoption': False,
        'interpretation': 'Fixed saved-output development comparison; no detector weights, images or annotation changes.'}
    write(args.output / 'postprocess-summary.json', summary)
    write(args.output / 'postprocess-details.json.gz', evidence)
    print(json.dumps({'baseline_gate': summary['baseline_gate'], 'alternatives': results,
        'suppression_pair_8_R001': pair['outcomes'], 'work': summary['work']}, indent=2))


if __name__ == '__main__':
    main()
