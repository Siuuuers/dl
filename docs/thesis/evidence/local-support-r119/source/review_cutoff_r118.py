#!/usr/bin/env python3
"""Independently reconstruct two fixed R118 cutoffs from published R113 arrays.

This is a retrospective reproduction, not a blinded threshold-selection study.
Only the candidate one-to-one head and cutoffs .25 and .10 are evaluated.
Mapping and greedy suppression are scalar implementations in this file. The
previously reviewed R116 scalar label parser, matching and corner arithmetic are
reused; no production R118 analysis function or model implementation is called.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True


class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Model import prohibited: ' + fullname)


sys.meta_path.insert(0, NoModels())
import numpy as np
import review_reference_replay_r116 as scalar

CONDITIONS = (('baseline_025', .25), ('lower_010', .10))
REFERENCE_SHA = 'db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d'
HELPER_SHA = '647c2a47c71d5f66c3ad85ebce6511149775f33ab9d4263e7e6de6bde3b039bd'
EVIDENCE_SHA = {
    'evaluation/native-stage-arrays.npz': '4a29fb16fabdf33aac58dcd81368863da7055b6f42a81158407fed5b7517daeb',
    'evaluation/native-predictions.json.gz': '0dac4f48d03801f655b09306d8d13f61f68d54ac53e7e3182ca126ded7c6457f',
    'evaluation/traces.json': '29dd0804379e4a970ff9114184e26151e363cfcfc2aef92f6dd5f678ddee8d5f',
}
BASELINE_SHA = {
    'amended-measurements.json': '0a840dd071b7eea4cabc7b3ca02f13d42a08f026869e48dd322b43ce074f6541',
    'amended-details.json.gz': 'bc0c099dca57ec25b7e8c5a4fd35e5c8e1ffc54fbab892e040d0a393ba5583d6',
}


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    path = Path(path)
    content = path.read_bytes()
    return json.loads(gzip.decompress(content) if path.suffix == '.gz' else content)


def write(path, value):
    path = Path(path)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    data = gzip.compress(data, mtime=0) if path.suffix == '.gz' else data
    if path.exists():
        need(path.read_bytes() == data, 'Existing reviewer artifact differs and is preserved: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def mapped_row(row):
    """One FP32 row, inverse padding then inclusive image-boundary clipping."""
    need(len(row) == 12, 'Native row width differs')
    values = [np.float32(v) for v in row]
    need(all(math.isfinite(float(v)) for v in values), 'Non-finite native row')
    for index in (1, 3, 7, 10):
        values[index] = np.float32(values[index] - np.float32(8))
    for index in (0, 2, 6, 9):
        values[index] = max(np.float32(0), min(np.float32(1280), values[index]))
    for index in (1, 3, 7, 10):
        values[index] = max(np.float32(0), min(np.float32(720), values[index]))
    return {'bbox_xyxy': [float(v) for v in values[:4]],
            'class_id': int(values[5]), 'confidence': float(values[4]),
            'keypoints': [[float(v) for v in values[6:9]], [float(v) for v in values[9:12]]]}


def suppress(records):
    order = sorted(range(len(records)), key=lambda i: (-records[i]['confidence'], i))
    kept, removed = [], []
    for index in order:
        owner = None
        overlap = None
        for previous in kept:
            if records[index]['class_id'] != records[previous]['class_id']:
                continue
            value = scalar.iou(records[index]['bbox_xyxy'], records[previous]['bbox_xyxy'])
            if value > .50:
                owner, overlap = previous, value
                break
        if owner is None:
            kept.append(index)
        else:
            removed.append({'native_prediction_index': index,
                            'suppressor_native_prediction_index': owner, 'iou': overlap})
    return kept, {'retained_native_prediction_indices': kept, 'postclip_070_prepass': None,
                  'postclip_050_suppressed': removed, 'strict_iou': .50}


def evaluate(gold, predictions, anchors):
    per_image, cases, owners, extras = {}, [], [], []
    invalid = 0
    for image in sorted(gold):
        rows = predictions[image]
        invalid += sum(r['bbox_xyxy'][2] <= r['bbox_xyxy'][0] or
                       r['bbox_xyxy'][3] <= r['bbox_xyxy'][1] for r in rows)
        result = scalar.score_image(gold[image], rows)
        per_image[image] = result
        matched = {p['gold_index']: p['prediction_index'] for p in result['matches']}
        for gi, target in enumerate(gold[image]):
            pi = matched.get(gi)
            cases.append(scalar.case_row(image, gi, target, pi,
                rows[pi] if pi is not None else None, anchors[image][pi] if pi is not None else None))
        for pi in result['duplicate_prediction_indices']:
            eligible = [gi for gi in matched if rows[pi]['class_id'] == gold[image][gi]['class_id'] and
                        scalar.iou(rows[pi]['bbox_xyxy'], gold[image][gi]['bbox_xyxy']) >= .5]
            owners.append({'image': image, 'prediction_index': pi, 'anchor': anchors[image][pi],
                           'matched_reference_owners': [f'{image}/R{gi+1:03}' for gi in eligible]})
        for pi in result['unmatched_prediction_indices']:
            extras.append({'image': image, 'prediction_index': pi, 'anchor': anchors[image][pi],
                           'category': 'duplicate' if pi in result['duplicate_prediction_indices'] else 'other',
                           'prediction': rows[pi]})
    scores = list(per_image.values())
    detection = scalar.metrics(sum(s['gold_count'] for s in scores), sum(s['prediction_count'] for s in scores),
        sum(s['tp'] for s in scores), sum(s['duplicate_fp'] for s in scores),
        sum(s['visible_endpoints'] for s in scores), [e for s in scores for e in s['endpoint_errors_px']])
    detection.pop('endpoint_errors_px')
    detection['image_count'] = len(scores)
    complete = [c for c in cases if c['complete_reference']]
    pairs = {'eligible': len(complete), 'missed_box': sum(not c['detected'] for c in complete),
             'returned_pairs': sum(c['maximum_corner_error_px'] is not None for c in complete),
             'matched_pair_unavailable': sum(c['detected'] and c['maximum_corner_error_px'] is None for c in complete),
             'within5': sum(c['within5'] for c in complete), 'within10': sum(c['within10'] for c in complete)}
    pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
    groups = {str(n): {
        'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
        'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)
    } for n in (0, 1, 2)}
    summary = {'detection': detection, 'pairs': pairs, 'invalid_outputs': invalid,
               'empty_image_outputs': sum(len(predictions[i]) for i, rows in gold.items() if not rows),
               'known_corner_groups': groups}
    return summary, {'per_image': per_image, 'cases': cases, 'duplicate_owners': owners, 'unmatched': extras}


def trace_case(condition, image, gi, wanted_anchor, gold):
    native = condition['native_predictions'][image]
    anchors = condition['native_anchor_ids'][image]
    final = condition['final_anchor_ids'][image]
    ni = anchors.index(wanted_anchor) if wanted_anchor in anchors else None
    target = gold[image][gi]
    links = condition['suppression'][image]['postclip_050_suppressed']
    suppressed = next((r for r in links if r['native_prediction_index'] == ni), None)
    suppressor_index = suppressed['suppressor_native_prediction_index'] if suppressed else None
    matched = [p for p in condition['evaluation']['per_image'][image]['matches'] if p['gold_index'] == gi]
    return {'reference_id': f'{image}/R{gi+1:03}', 'reference': target,
            'anchor': wanted_anchor, 'physical_identity': None,
            'native_prediction_index': ni,
            'prediction': native[ni] if ni is not None else None,
            'reference_iou': scalar.iou(native[ni]['bbox_xyxy'], target['bbox_xyxy']) if ni is not None else None,
            'retained': wanted_anchor in final,
            'suppressor_anchor': anchors[suppressor_index] if suppressor_index is not None else None,
            'suppressor': native[suppressor_index] if suppressor_index is not None else None,
            'mutual_iou': suppressed['iou'] if suppressed else None,
            'suppressor_reference_iou': scalar.iou(native[suppressor_index]['bbox_xyxy'], target['bbox_xyxy']) if suppressor_index is not None else None,
            'reference_matched': bool(matched),
            'matched_anchor': final[matched[0]['prediction_index']] if matched else None,
            'identity_limit': 'Dense anchor IDs and overlap describe this saved output; physical cassette identity is unverified.'}


def reconstruct(args):
    output = args.output
    baseline_dir = args.repo / 'docs/thesis/evidence/annotation-assignment-r116/reference/replay'
    reference = args.repo / 'data/reviews/fronts-2026-12-03-r116/manifest.json'
    need(sha(Path(scalar.__file__)) == HELPER_SHA, 'Scalar helper source differs')
    for relative, expected in EVIDENCE_SHA.items():
        need(sha(args.evidence / relative) == expected, 'Evidence hash differs: ' + relative)
    for name, expected in BASELINE_SHA.items():
        need(sha(baseline_dir / name) == expected, 'Published R116 baseline hash differs: ' + name)
    manifest, gold, _, label_receipts = scalar.load_reference(reference, REFERENCE_SHA)
    need(scalar.reference_counts(gold) == {'images': 20, 'fronts': 666, 'complete_pairs': 583,
        'known_corner_groups': {'0': 23, '1': 60, '2': 583}, 'known_corners': 1226}, 'Reference cohort differs')
    freeze = {'schema': 'r118-independent-cutoff-review-freeze-v1', 'study_type': 'retrospective_reproduction',
        'previously_reported_lower_cutoff_counts': {'fn': 4, 'duplicate_fp': 7, 'other_fp': 125},
        'conditions': dict(CONDITIONS), 'head': 'candidate/one2one', 'same_stored_native_top300_pool_and_order': True,
        'inverse_mapping': 'FP32 y minus8; bbox/keypoint x clipped0..1280,y clipped0..720; zero-area outputs retained',
        'suppression': 'Same-class greedy, stable descending score/input-index order, strict scalar IoU>.50',
        'matching': 'Reviewed R116 scalar matcher, IoU>=.50, visibility2 references, endpoint confidence>=.5',
        'reviewer_source_sha256': sha(__file__), 'scalar_helper_source_sha256': HELPER_SHA,
        'reference_manifest_sha256': REFERENCE_SHA, 'reference_label_receipts': label_receipts,
        'published_evidence_sha256': EVIDENCE_SHA, 'published_baseline_sha256': BASELINE_SHA,
        'new_model_loads': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'numeric_absolute_tolerance': 1e-12, 'numeric_relative_tolerance': 1e-12}
    write(output / 'input-freeze.json', freeze)
    saved_native = read(args.evidence / 'evaluation/native-predictions.json.gz')
    baseline_details = read(baseline_dir / 'amended-details.json.gz')
    baseline_summary = read(baseline_dir / 'amended-measurements.json')
    traces = {r['image_id']: r for r in read(args.evidence / 'evaluation/traces.json')
              if r['role'] == 'candidate' and r['head'] == 'one2one'}
    need(set(traces) == set(gold), 'Trace image cohort differs')
    measurements, details, array_checks = {}, {}, []
    with np.load(args.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        for name, threshold in CONDITIONS:
            result = {key: {} for key in ('native_predictions', 'native_anchor_ids', 'predictions',
                                          'final_anchor_ids', 'suppression')}
            for image in sorted(gold):
                prefix = f'candidate/one2one/{image}'
                decoded = arrays[prefix + '/decoded']
                pool = arrays[prefix + '/pool_anchor_ids']
                stage = arrays[prefix + '/stage_input']
                need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32, 'Decoded shape/type differs')
                need(pool.shape == (300,) and len(set(pool.tolist())) == 300, 'Native pool differs')
                need(stage.shape == (1, 300, 12) and stage.dtype == np.float32, 'Stage shape/type differs')
                need(hashlib.sha256(decoded.tobytes()).hexdigest() == traces[image]['full_decoded_sha256'], 'Decoded hash differs')
                reconstructed = []
                for anchor in pool.tolist():
                    reconstructed.append([decoded[0, c, anchor] for c in range(5)] +
                                         [np.float32(0)] + [decoded[0, c, anchor] for c in range(5, 11)])
                need(np.array_equal(np.asarray(reconstructed, dtype=np.float32), stage[0]), 'Dense-to-stage row differs')
                pool_set = set(pool.tolist())
                need(min(float(decoded[0, 4, a]) for a in pool_set) >=
                     max(float(decoded[0, 4, a]) for a in range(19320) if a not in pool_set), 'Saved top300 scores differ')
                indices = [i for i, row in enumerate(stage[0]) if row[4] > np.float32(threshold)]
                native = [mapped_row(stage[0, i]) for i in indices]
                anchors = [int(pool[i]) for i in indices]
                if name == 'baseline_025':
                    need(np.array_equal(stage[0, indices], arrays[prefix + '/preclip_rows']), 'Baseline preclip rows differ')
                    need(anchors == arrays[prefix + '/selected_anchor_ids'].tolist() ==
                         saved_native['anchor_ids']['candidate']['one2one'][image], 'Baseline native anchors differ')
                    need(native == saved_native['predictions']['candidate']['one2one'][image], 'Baseline native records differ')
                    array_checks.append({'image': image, 'decoded_hash': traces[image]['full_decoded_sha256'],
                        'native_pool': 300, 'baseline_native_rows': len(native), 'exact_native_records_and_anchors': True})
                retained, audit = suppress(native)
                result['native_predictions'][image] = native
                result['native_anchor_ids'][image] = anchors
                result['predictions'][image] = [native[i] for i in retained]
                result['final_anchor_ids'][image] = [anchors[i] for i in retained]
                result['suppression'][image] = audit
            measurements[name], result['evaluation'] = evaluate(gold, result['predictions'], result['final_anchor_ids'])
            details[name] = result
            if name == 'baseline_025':
                for key in ('native_predictions', 'native_anchor_ids', 'predictions', 'final_anchor_ids', 'suppression'):
                    scalar.compare(result[key], baseline_details[key]['candidate']['one2one'], 'baseline/' + key)
                scalar.compare(result['evaluation'], baseline_details['references']['r116']['candidate']['one2one'], 'baseline/evaluation')
                scalar.compare(measurements[name], baseline_summary['references']['r116']['candidate']['one2one'], 'baseline/measurement')
    baseline_comparison = deepcopy(scalar.CHECK)
    case_traces = {name: [trace_case(details[name], 'new_000058', 19, 9687, gold),
                         trace_case(details[name], 'new_000008', 0, 239, gold)] for name, _ in CONDITIONS}
    original = {c['reference_id']: c for c in details['baseline_025']['evaluation']['cases']}
    changed = {c['reference_id']: c for c in details['lower_010']['evaluation']['cases']}
    delta = {'gained_reference_ids': sorted(i for i in original if not original[i]['detected'] and changed[i]['detected']),
             'lost_reference_ids': sorted(i for i in original if original[i]['detected'] and not changed[i]['detected']),
             'representative_anchor_changes': sorted(i for i in original if original[i]['detected'] and changed[i]['detected'] and original[i]['anchor'] != changed[i]['anchor'])}
    summary = {'schema': 'r118-independent-cutoff-review-v1', 'passed': True,
        'study_type': 'retrospective_reproduction', 'conditions': measurements, 'detection_changes': delta,
        'baseline_full_record_comparison': baseline_comparison, 'baseline_native_array_checks': array_checks,
        'inputs_frozen_before_reconstruction': True, 'reviewer_source_sha256': sha(__file__),
        'input_freeze_sha256': sha(output / 'input-freeze.json'),
        'new_model_loads': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0}
    write(output / 'independent-details.json.gz', details)
    write(output / 'independent-case-traces.json', case_traces)
    write(output / 'independent-summary.json', summary)
    print(json.dumps({'status': 'passed', 'conditions': {k: {x: v['detection'][x] for x in ('fn', 'duplicate_fp', 'other_fp')} for k, v in measurements.items()},
                      'invalid_outputs': {k: v['invalid_outputs'] for k, v in measurements.items()},
                      'gains': delta['gained_reference_ids'], 'losses': delta['lost_reference_ids']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reconstruct(args)


if __name__ == '__main__':
    main()
