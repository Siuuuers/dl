#!/usr/bin/env python3
"""Reconstruct the reported score-cutoff tradeoff from frozen R113 predictions.

This is a retrospective replay on the R116 development reference. It neither
loads a detector nor reconstructs the missing unpublished TRAIN/temporal run.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True


class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Detector imports are prohibited in this saved-output replay')


sys.meta_path.insert(0, NoModels())
import numpy as np
from analyze_training_label_return_r114 import evaluate, changes, ious, stage_rows
from evaluate_pose import parse_pose_labels
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression
from pose_scoring import _box_iou

REFERENCE = 'data/reviews/fronts-2026-12-03-r116/manifest.json'
REFERENCE_SHA = 'db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d'
R116 = 'docs/thesis/evidence/annotation-assignment-r116/reference/replay'
CONDITIONS = {'baseline_025': .25, 'lower_010': .10}
INPUTS = {
    'evidence': ['evaluation/native-stage-arrays.npz', 'evaluation/traces.json',
                 'evaluation/native-predictions.json.gz', 'evaluation/summary.json'],
    'repo': [REFERENCE, R116 + '/amended-details.json.gz',
             R116 + '/amended-measurements.json'],
}
PARITY = {'numeric_values': 0, 'maximum_absolute_difference': 0.,
          'relative_tolerance': 1e-12, 'absolute_tolerance': 1e-12,
          'exact_discrete_outcomes': True}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def write(path, value):
    path = Path(path)
    need(not path.exists(), 'Preserve existing output: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == '.gz' else data)


def compare(actual, expected, label):
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), 'Keys differ: ' + label)
        for key in expected:
            compare(actual[key], expected[key], label + '/' + str(key))
    elif isinstance(expected, list):
        need(isinstance(actual, list) and len(actual) == len(expected), 'Length differs: ' + label)
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, label + '/' + str(index))
    elif isinstance(expected, float):
        need(isinstance(actual, (int, float)), 'Numeric type differs: ' + label)
        PARITY['numeric_values'] += 1
        PARITY['maximum_absolute_difference'] = max(PARITY['maximum_absolute_difference'], abs(actual-expected))
        need(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), 'Numeric value differs: ' + label)
    else:
        need(actual == expected, 'Discrete value differs: ' + label)


def local_sources(repo):
    pending = {Path(__file__).name}
    found = set()
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = repo / 'scripts' / name
        found.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([v.name for v in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                child = module.split('.')[0] + '.py'
                if (repo / 'scripts' / child).is_file() and child not in found:
                    pending.add(child)
    return {'scripts/' + name: sha(repo / 'scripts' / name) for name in sorted(found)}


def prepare(args):
    roots = {'repo': args.repo, 'evidence': args.evidence}
    inputs = {scope: {name: sha(roots[scope] / name) for name in paths}
              for scope, paths in INPUTS.items()}
    need(inputs['repo'][REFERENCE] == REFERENCE_SHA, 'R116 reference differs')
    protocol = {
        'schema': 'r118-cutoff-reconstruction-protocol-v1',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'frozen_before_this_reconstruction',
        'study_type': 'retrospective reconstruction of a previously reported cutoff result',
        'prior_outcome_knowledge': {
            'published_baseline': [10, 0, 15],
            'conversation_reported_lower_cutoff': [4, 7, 125],
            'lower_cutoff_result_is_not_a_gate': True,
            'missing_unpublished_train_and_history_artifacts_reconstructed': False,
        },
        'source_base_commit': '6cd1984df0aff3c1e5c217c109bd37e8a92f2601',
        'reference': 'r116', 'role': 'candidate', 'head': 'one2one',
        'conditions': CONDITIONS,
        'contract': {
            'score_gate': 'strictly_greater_than_cutoff',
            'pool': 'unchanged saved native top300 anchor identities and order',
            'mapping': 'float32 subtract 8 from y, clip coordinates to original 1280x720',
            'zero_area_outputs': 'retain, report invalid, count as other unmatched outputs',
            'postclip_suppression': 'greedy stable score order, IoU strictly greater than 0.50',
            'matching': 'unchanged one-to-one confidence order, reference IoU at least 0.50',
            'corner_confidence': .50,
            'all_20_images_and_666_references_retained': True,
            'baseline_parity': 'exact discrete values and native rows; R116 established 1e-12 float tolerance for equivalent IoU formulas',
        },
        'input_hashes': inputs,
        'source_hashes': local_sources(args.repo),
        'budget': {'model_loads': 0, 'model_forwards': 0, 'optimizer_updates': 0,
                   'native_assignment_calls': 0, 'conditions': 2, 'image_scores': 40},
        'automatic_adoption': False,
        'limits': ['Reused development photographs, including shared recording origin.',
                   'No calibrated probability, physical identity, or training-cause claim.',
                   'A lower cutoff may expose later suppression failures.'],
    }
    write(args.output / 'protocol.json', protocol)
    print(json.dumps({'protocol_sha256': sha(args.output / 'protocol.json'),
                      'local_sources': len(protocol['source_hashes'])}))


def load_gold(repo):
    manifest = read(repo / REFERENCE)
    gold = {}
    for identity, info in sorted(manifest['files'].items()):
        path = (repo / REFERENCE).parent / info['path']
        need(path.resolve().is_relative_to((repo / REFERENCE).parent.resolve()), 'Label path escapes reference')
        need(sha(path) == info['sha256'], 'Label hash differs: ' + identity)
        gold[identity] = parse_pose_labels(path.read_text(), 1280, 720, identity)
    need(len(gold) == 20 and sum(map(len, gold.values())) == 666, 'Reference inventory differs')
    return gold


def primary_stage(raw, identity, threshold):
    prefix = 'candidate/one2one/' + identity
    decoded, pool = raw[prefix + '/decoded'], raw[prefix + '/pool_anchor_ids']
    stage = stage_rows(decoded, pool)
    need(np.array_equal(stage[None], raw[prefix + '/stage_input']), 'Native stage differs: ' + identity)
    need(pool.shape == (300,) and len(set(pool.tolist())) == 300, 'Pool membership differs')
    need(float(decoded[0, 4, pool].min()) >= float(np.delete(decoded[0, 4], pool).max()), 'Not a top300 pool')
    mask = stage[:, 4] > threshold
    native = mapped_records(stage[mask])
    ids = pool[mask].tolist()
    final, suppression = fixed_suppression(native, 'one2one')
    final_ids = [ids[i] for i in suppression['retained_native_prediction_indices']]
    return native, ids, final, final_ids, suppression


def inspect_miss(raw, gold, identity, results):
    image, label = identity.split('/')
    gi = int(label[1:]) - 1
    target = gold[image][gi]
    prefix = 'candidate/one2one/' + image
    decoded = raw[prefix + '/decoded'][0]
    boxes = decoded[:4].T.copy()
    boxes[:, [1, 3]] -= np.float32(8)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
    overlap = ious(boxes, target['bbox_xyxy'])
    eligible = np.flatnonzero(overlap >= .50)
    best = int(eligible[np.argmax(decoded[4, eligible])]) if len(eligible) else None
    highest_iou = int(np.argmax(overlap))
    row = {'reference_id': identity, 'reference': target,
           'known_corners': sum(p[2] == 2 for p in target['keypoints']),
           'eligible_dense_count': len(eligible), 'best_eligible_anchor': best,
           'best_eligible_score': float(decoded[4, best]) if best is not None else None,
           'best_eligible_iou': float(overlap[best]) if best is not None else None,
           'best_eligible_box': boxes[best].tolist() if best is not None else None,
           'highest_iou': float(overlap[highest_iou]), 'highest_iou_anchor': highest_iou,
           'conditions': {}}
    for name, threshold in CONDITIONS.items():
        result = results[name]
        native_ids = result['native_anchor_ids'][image]
        final_ids = result['final_anchor_ids'][image]
        case = next(c for c in result['evaluation']['cases'] if c['reference_id'] == identity)
        above = [int(a) for a in eligible if decoded[4, a] > threshold]
        pooled = [a for a in above if a in native_ids]
        kept = [a for a in pooled if a in final_ids]
        reason = ('matched' if case['detected'] else 'no_eligible_geometry' if not len(eligible)
                  else 'score' if not above else 'top300' if not pooled
                  else 'postclip_suppression' if not kept else 'matching_competition')
        events = {native_ids[e['native_prediction_index']]: native_ids[e['suppressor_native_prediction_index']]
                  for e in result['suppression'][image]['postclip_050_suppressed']}
        links = []
        for anchor in pooled:
            if anchor not in events:
                continue
            other = events[anchor]
            links.append({'anchor': anchor, 'score': float(decoded[4, anchor]),
                          'target_iou': float(overlap[anchor]), 'box': boxes[anchor].tolist(),
                          'suppressor_anchor': other, 'suppressor_score': float(decoded[4, other]),
                          'suppressor_target_iou': float(overlap[other]),
                          'suppressor_box': boxes[other].tolist(),
                          'mutual_iou': _box_iou(boxes[anchor].tolist(), boxes[other].tolist())})
        row['conditions'][name] = {'earliest_failure': reason, 'detected': case['detected'],
                                   'matched_anchor': case['anchor'],
                                   'eligible_above_score': len(above), 'eligible_in_pool': len(pooled),
                                   'eligible_final': len(kept), 'suppression_links': links}
    return row


def run(args):
    protocol_path = args.output / 'protocol.json'
    need(args.protocol_sha and sha(protocol_path) == args.protocol_sha, 'Supply the frozen protocol hash')
    protocol = read(protocol_path)
    need(protocol['conditions'] == CONDITIONS, 'Condition changed')
    for scope, inputs in protocol['input_hashes'].items():
        for name, expected in inputs.items():
            need(sha(getattr(args, scope) / name) == expected, 'Input changed: ' + name)
    for name, expected in protocol['source_hashes'].items():
        need(sha(args.repo / name) == expected, 'Source changed: ' + name)
    gold = load_gold(args.repo)
    previous = read(args.repo / R116 / 'amended-details.json.gz')
    previous_metrics = read(args.repo / R116 / 'amended-measurements.json')
    native_saved = read(args.evidence / 'evaluation/native-predictions.json.gz')
    traces = [t for t in read(args.evidence / 'evaluation/traces.json')
              if t['role'] == 'candidate' and t['head'] == 'one2one']
    need(len(traces) == len(gold), 'Trace coverage differs')
    raw = np.load(args.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False)
    for trace in traces:
        decoded = raw[trace['array_prefix'] + '/decoded']
        need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(),
             'Decoded tensor contract differs')
        need(hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256'], 'Decoded hash differs')
    results, measurements = {}, {}
    for name, threshold in CONDITIONS.items():
        result = {key: {} for key in ('native_predictions', 'native_anchor_ids', 'predictions',
                                      'final_anchor_ids', 'suppression')}
        for image in gold:
            values = primary_stage(raw, image, threshold)
            for key, value in zip(result, values):
                result[key][image] = value
            if name == 'baseline_025':
                for key in result:
                    compare(result[key][image], previous[key]['candidate']['one2one'][image],
                            key + '/' + image)
                need(values[0] == native_saved['predictions']['candidate']['one2one'][image], 'Saved native mapping differs')
                need(values[1] == native_saved['anchor_ids']['candidate']['one2one'][image], 'Saved native anchors differ')
        measurement, evaluation = evaluate(gold, result['predictions'], result['final_anchor_ids'])
        result['evaluation'] = evaluation
        if name == 'baseline_025':
            compare(measurement, previous_metrics['references']['r116']['candidate']['one2one'], 'measurement')
            compare(evaluation, previous['references']['r116']['candidate']['one2one'], 'evaluation')
        results[name], measurements[name] = result, measurement
    baseline, lower = results['baseline_025'], results['lower_010']
    for image in gold:
        need(set(baseline['final_anchor_ids'][image]).issubset(lower['final_anchor_ids'][image]),
             'Lower cutoff unexpectedly removed an earlier retained output')
    missed_ids = [c['reference_id'] for c in baseline['evaluation']['cases'] if not c['detected']]
    miss_rows = [inspect_miss(raw, gold, identity, results) for identity in missed_ids]
    transitions = changes(baseline['evaluation'], lower['evaluation'])
    need(not transitions['lost'], 'Fixed high-score outputs should not lose their earlier matches')
    baseline_extras = {(r['image'], r['anchor']) for r in baseline['evaluation']['unmatched']}
    lower_extras = {(r['image'], r['anchor']) for r in lower['evaluation']['unmatched']}
    baseline_corners = {c['reference_id']: c for c in baseline['evaluation']['cases'] if c['complete_reference']}
    lower_corners = {c['reference_id']: c for c in lower['evaluation']['cases'] if c['complete_reference']}
    need(baseline_corners == lower_corners, 'Complete-front outcome record changed')
    summary = {
        'schema': 'r118-cutoff-reconstruction-v1', 'reference': 'r116',
        'protocol_sha256': args.protocol_sha, 'script_sha256': sha(Path(__file__)),
        'model_sha256': read(args.evidence / 'evaluation/summary.json')['model_sha256']['candidate'],
        'verification': {'baseline_parity': PARITY, 'images': 20, 'references': 666,
                         'decoded_arrays_verified': len(traces), 'top300_pools_unchanged': True,
                         'baseline_outputs_retained': True, 'complete_front_cases_identical': True},
        'conditions': {name: {'measurement': measurement} for name, measurement in measurements.items()},
        'detection_changes': transitions,
        'miss_stage_counts': {name: dict(Counter(r['conditions'][name]['earliest_failure'] for r in miss_rows))
                              for name in CONDITIONS},
        'extra_changes': {'previous_extras': len(baseline_extras), 'lower_cutoff_extras': len(lower_extras),
                          'added': [list(x) for x in sorted(lower_extras - baseline_extras)],
                          'removed': [list(x) for x in sorted(baseline_extras - lower_extras)]},
        'misses': miss_rows,
        'work': protocol['budget'], 'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
        'automatic_adoption': False, 'development_only': True,
        'not_recovered': ['unpublished TRAIN assignment runner and arrays',
                          'unpublished temporal-policy source, frozen settings and results'],
    }
    write(args.output / 'summary.json', summary)
    write(args.output / 'details.json.gz', results)
    write(args.output / 'miss-cases.json', miss_rows)
    print(json.dumps({'verification': summary['verification'], 'conditions': measurements,
                      'detection_changes': transitions,
                      'miss_stage_counts': summary['miss_stage_counts']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--protocol-sha')
    args = parser.parse_args()
    prepare(args) if args.prepare else run(args)


if __name__ == '__main__':
    main()
