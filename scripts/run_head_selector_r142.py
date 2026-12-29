#!/usr/bin/env python3
"""Fit/calibrate R142 on TRAIN, then evaluate its separately sealed DEV policy.

No detector package is imported. The two commands have disjoint label inputs:
fit-calibrate reads only the 143-image TRAIN manifest; evaluate reads the fixed
R139 saved development outputs after authenticating the completed fit seal.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time


class NoDetector(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Detector import prohibited in this helper command: ' + fullname)


sys.meta_path.insert(0, NoDetector())
sys.dont_write_bytecode = True
import numpy as np
import head_selector_r142 as helper
from analyze_training_label_return_r114 import evaluate, changes
from evaluate_pose import parse_pose_labels
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/thesis/evidence/head-selector-r142/protocol.json'
PROTOCOL_SHA = '2b18ee90a130d77da15c5568925e8d7d907eda8903dfdb86ce8513e93e53c32e'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and sha(path) == expected, 'Input identity differs: ' + path.name)
    return path


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def write(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if str(path).endswith('.gz'):
        raw = gzip.compress(raw, mtime=0)
    with Path(path).open('xb') as stream:
        stream.write(raw)


def now():
    return datetime.now(timezone.utc).isoformat()


def source_hashes():
    pending = {'run_head_selector_r142.py', 'head_selector_r142.py',
               'export_head_selector_r142.py', 'stage_head_selector_r142.py'}
    result = {}
    while pending:
        name = pending.pop()
        relative = 'scripts/' + name
        if relative in result:
            continue
        path = ROOT / relative
        result[relative] = sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                candidate = module.split('.')[0] + '.py'
                if (ROOT / 'scripts' / candidate).is_file():
                    pending.add(candidate)
    return dict(sorted(result.items()))


def authenticate_implementation(path):
    protocol = read(checked(PROTOCOL, PROTOCOL_SHA))
    seal = read(path)
    need(seal['protocol_sha256'] == PROTOCOL_SHA and seal['source_sha256'] == source_hashes(),
         'Implementation or protocol differs from the pre-fit source seal')
    return protocol


def make_implementation(args):
    checked(PROTOCOL, PROTOCOL_SHA)
    export = read(PROTOCOL.parent / 'export-implementation.json')
    sources = source_hashes()
    need(export['protocol_sha256'] == PROTOCOL_SHA and
         all(sources.get(k) == v for k, v in export['source_sha256'].items()),
         'Pre-export source seal changed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, {'schema': 'r142-pre-fit-source-seal-v1', 'created_at_utc': now(),
        'protocol_sha256': PROTOCOL_SHA, 'source_sha256': sources,
        'export_implementation_sha256': sha(PROTOCOL.parent / 'export-implementation.json'),
        'helper_fit_calls_at_seal': 0, 'development_helper_evaluations_at_seal': 0})
    print(json.dumps({'implementation_sha256': sha(args.output), 'source_files': len(sources)}))


def positive_box(record):
    box = np.asarray(record['bbox_xyxy'], dtype=np.float64)
    return bool(box.shape == (4,) and np.isfinite(box).all()
                and box[2] > box[0] and box[3] > box[1])


def frame_features(frame):
    alternate = frame['one2many']['predictions']
    valid = [i for i, p in enumerate(alternate) if positive_box(p)]
    matrix, support = helper.feature_matrix_and_support(
        [alternate[i] for i in valid], frame['primary_pool_predictions'], frame['one2one']['predictions'])
    return {i: {'values': matrix[j].tolist(), 'support_anchor':
            frame['primary_pool_anchor_ids'][support[j]] if support[j] is not None else None}
            for j, i in enumerate(valid)}


def score_frames(frames, model):
    scores, rows, timings = {}, [], {}
    for image, frame in sorted(frames.items()):
        started = time.perf_counter()
        features = frame_features(frame)
        valid = sorted(features)
        matrix = np.asarray([features[i]['values'] for i in valid], dtype=np.float64).reshape(-1, helper.FEATURE_COUNT)
        margins = helper.decision_function(model, matrix)
        by_index = dict(zip(valid, margins.tolist()))
        scores[image] = [by_index.get(i) for i in range(len(frame['one2many']['predictions']))]
        for i, (anchor, prediction) in enumerate(zip(frame['one2many']['final_anchor_ids'], frame['one2many']['predictions'])):
            rows.append({'image': image, 'anchor': anchor, 'prediction_id': f'one2many/A{anchor}',
                'alternate_index': i, 'margin': by_index.get(i),
                'features': features[i]['values'] if i in features else None,
                'support_anchor': features[i]['support_anchor'] if i in features else None,
                'detector_confidence': prediction['confidence'],
                'status': 'scored' if i in features else 'invalid_geometry'})
        timings[image] = time.perf_counter() - started
    return scores, rows, timings


def policy_outputs(frames, scores, threshold):
    return {image: helper.apply_policy(frame['one2one']['predictions'], frame['one2one']['final_anchor_ids'],
            frame['one2many']['predictions'], frame['one2many']['final_anchor_ids'], scores[image], threshold)
            for image, frame in sorted(frames.items())}


def head_outputs(frames, head):
    return {image: {'predictions': frame[head]['predictions'],
                   'final_prediction_ids': [f'{head}/A{a}' for a in frame[head]['final_anchor_ids']]}
            for image, frame in sorted(frames.items())}


def measured(gold, outputs):
    summary, details = evaluate(gold, {i: f['predictions'] for i, f in outputs.items()},
                                {i: f['final_prediction_ids'] for i, f in outputs.items()})
    return {'measurement': summary, 'evaluation': details}


def detected(details):
    return {r['reference_id'] for r in details['cases'] if r['detected']}


def extra_ids(details):
    return {(r['image'], r['anchor']) for r in details['unmatched']}


def comparison(before, after):
    old, new = before['evaluation'], after['evaluation']
    lhs = {r['reference_id']: r for r in old['cases']}
    rhs = {r['reference_id']: r for r in new['cases']}
    def endpoints(details):
        return {f"{r['reference_id']}/K{p['slot']}": p['error_px']
                for r in details['cases'] for p in r['known_corner_outcomes'] if p['available']}
    a, b = endpoints(old), endpoints(new)
    common = sorted(set(a) & set(b))
    rows = [{'endpoint_id': k, 'before_error_px': a[k], 'after_error_px': b[k]} for k in common]
    return {**changes(old, new),
        'new_extra_prediction_ids': [list(x) for x in sorted(extra_ids(new) - extra_ids(old))],
        'removed_extra_prediction_ids': [list(x) for x in sorted(extra_ids(old) - extra_ids(new))],
        'matching_reassignments': [{'reference_id': k, 'before_prediction_id': lhs[k]['anchor'],
            'after_prediction_id': rhs[k]['anchor']} for k in sorted(lhs)
            if lhs[k]['detected'] and rhs[k]['detected'] and lhs[k]['anchor'] != rhs[k]['anchor']],
        'common_endpoints': {'common_available': len(common),
            'availability_gained': sorted(set(b) - set(a)), 'availability_lost': sorted(set(a) - set(b)),
            'unchanged_errors': sum(a[k] == b[k] for k in common),
            'mean_before_px': float(np.mean([a[k] for k in common])) if common else None,
            'mean_after_px': float(np.mean([b[k] for k in common])) if common else None,
            'maximum_absolute_difference_px': max((abs(a[k] - b[k]) for k in common), default=None),
            'rows': rows}}


def opportunity_audit(frames, gold, baseline):
    """Reference-aware bounds, never features or an admission policy."""
    old = detected(baseline['evaluation'])
    rows, union_count, conflict_pruned_count = [], 0, 0
    def maximum_matching(targets, proposals):
        edges = [[gi for gi, target in enumerate(targets)
                  if positive_box(p) and helper.box_iou(p['bbox_xyxy'], target['bbox_xyxy']) >= .5]
                 for p in proposals]
        owners = {}
        def augment(pi, visited):
            for gi in edges[pi]:
                if gi in visited:
                    continue
                visited.add(gi)
                if gi not in owners or augment(owners[gi], visited):
                    owners[gi] = pi
                    return True
            return False
        for pi in range(len(proposals)):
            augment(pi, set())
        return len(owners)
    for image, frame in sorted(frames.items()):
        primary = frame['one2one']['predictions']
        alternate = frame['one2many']['predictions']
        free = [i for i, p in enumerate(alternate) if positive_box(p)
                and not any(positive_box(q) and helper.box_iou(p['bbox_xyxy'], q['bbox_xyxy']) > .5 for q in primary)]
        union_count += maximum_matching(gold[image], primary + alternate)
        conflict_pruned_count += maximum_matching(gold[image], primary + [alternate[i] for i in free])
        for gi, target in enumerate(gold[image]):
            identity = f'{image}/R{gi + 1:03}'
            if identity in old:
                continue
            adequate = [i for i, p in enumerate(alternate) if positive_box(p)
                        and helper.box_iou(p['bbox_xyxy'], target['bbox_xyxy']) >= .5]
            unblocked = [i for i in adequate if i in free]
            rows.append({'reference_id': identity,
                'adequate_alternate_prediction_ids': [f"one2many/A{frame['one2many']['final_anchor_ids'][i]}" for i in adequate],
                'primary_conflict_free_prediction_ids': [f"one2many/A{frame['one2many']['final_anchor_ids'][i]}" for i in unblocked],
                'status': 'available_before_addition_conflicts' if unblocked else
                          'all_adequate_alternates_conflict_with_primary' if adequate else 'no_adequate_accepted_alternate'})
    return {'reference_aware': True, 'used_for_feature_or_threshold_selection': False,
        'rows': rows, 'counts': dict(sorted(Counter(r['status'] for r in rows).items())),
        'unconstrained_union_maximum_matching': union_count,
        'primary_conflict_pruned_maximum_matching': conflict_pruned_count,
        'bound_limit': 'ignores conflicts between additions, selector threshold, greedy confidence matching and preservation of old matched identities'}


def calibrate(frames, gold, scores):
    baseline = measured(gold, head_outputs(frames, 'one2one'))
    alternate = measured(gold, head_outputs(frames, 'one2many'))
    candidates = set()
    candidate_rows = []
    for image, frame in sorted(frames.items()):
        primary = [p['bbox_xyxy'] for p in frame['one2one']['predictions'] if positive_box(p)]
        for pi, (p, value, anchor) in enumerate(zip(frame['one2many']['predictions'], scores[image], frame['one2many']['final_anchor_ids'])):
            if value is None or not positive_box(p):
                continue
            conflict = any(helper.box_iou(p['bbox_xyxy'], b) > .5 for b in primary)
            candidate_rows.append({'image': image, 'anchor': anchor, 'alternate_index': pi,
                                   'margin': value, 'primary_conflict': conflict})
            if not conflict:
                candidates.add(value)
    trials, best, best_key = [], None, None
    for threshold in sorted(candidates, reverse=True):
        output = policy_outputs(frames, scores, threshold)
        after = measured(gold, output)
        delta = comparison(baseline, after)
        delta['common_endpoints'].pop('rows')
        extras = after['measurement']['detection']['fp']
        eligible = (len(delta['gained']) > 0 and not delta['lost']
                    and extras <= baseline['measurement']['detection']['fp'])
        record = {'threshold_logit': threshold, 'eligible': bool(eligible),
            'added_outputs': sum(len(r['added']) for r in output.values()),
            'measurement': after['measurement'], 'changes': delta}
        trials.append(record)
        key = (len(delta['gained']), -extras, threshold)
        if eligible and (best_key is None or key > best_key):
            best, best_key = threshold, key
    output = policy_outputs(frames, scores, best)
    selected = measured(gold, output)
    delta = comparison(baseline, selected)
    return {'schema': 'r142-calibration-v1', 'threshold_logit': best,
        'status': 'selected' if best is not None else 'abstain_keep_primary',
        'candidate_thresholds': len(candidates), 'trials': trials,
        'candidate_rows': candidate_rows, 'baseline': baseline, 'alternate': alternate,
        'selected': selected, 'selected_outputs': output, 'changes': delta,
        'opportunity_audit': opportunity_audit(frames, gold, baseline),
        'threshold_source': 'thirty helper-calibration TRAIN photographs only',
        'selection_rule': 'max gains, min total extras, highest threshold; no lost baseline reference identities'}


def fit_calibrate(args):
    protocol = authenticate_implementation(args.implementation)
    need(not args.output.exists(), 'Existing experiment preserved; choose a fresh output directory')
    need(all(importlib.metadata.version(k) == v for k, v in protocol['fit']['runtime'].items()),
         'Declared helper fitting runtime differs')
    manifest = read(checked(args.train_manifest, protocol['inputs']['train_manifest_sha256']))
    entries = {r['id']: r for r in manifest['images']}
    need(len(entries) == 143 and all(r['split'] == 'train' for r in entries.values()), 'TRAIN membership differs')
    original = read(checked(args.split, protocol['inputs']['original_split_sha256']))
    fit_ids, calibration_ids = sorted(original['fit'] + ['frame_0127']), original['calibration']
    need(len(fit_ids) == len(set(fit_ids)) == 113 and len(calibration_ids) == len(set(calibration_ids)) == 30
         and not (set(fit_ids) & set(calibration_ids))
         and set(fit_ids) | set(calibration_ids) == set(entries), 'Whole-photograph split differs')
    receipt = read(args.train_export / 'receipt.json')
    need(receipt['status'] == 'complete' and receipt['complete_TRAIN_export']
         and receipt['actual_forward_calls'] == receipt['completed_images'] == 143
         and receipt['model_state_unchanged'] and receipt['optimizer_updates'] == 0
         and not receipt['labels_read'] and receipt['failure'] is None, 'TRAIN export is incomplete or changed')
    for name, expected in receipt['output_sha256'].items():
        checked(args.train_export / name, expected)
    plan = read(args.train_export / 'plan.json')
    current_sources = source_hashes()
    need(plan['protocol_sha256'] == PROTOCOL_SHA
         and plan['model_sha256'] == protocol['inputs']['candidate_checkpoint_sha256']
         and plan['manifest_sha256'] == protocol['inputs']['train_manifest_sha256']
         and plan['source_split'] == 'train'
         and all(current_sources.get(k) == v for k, v in plan['source_sha256'].items()),
         'Export source or frozen input binding differs')
    exported = read(args.train_export / 'proposals.json.gz')
    frames = exported['images']
    need(exported['mode'] == 'train' and not exported['reference_labels_used'] and set(frames) == set(entries),
         'TRAIN export image membership differs')
    gold = {}
    for image, row in sorted(entries.items()):
        path = checked(args.train_data / 'labels' / row['label_file'], row['label_sha256'])
        gold[image] = parse_pose_labels(path.read_text(), 1280, 720, image)
    args.output.mkdir(parents=True)
    write(args.output / 'fit-start.json', {'created_at_utc': now(), 'protocol_sha256': PROTOCOL_SHA,
        'implementation_sha256': sha(args.implementation), 'train_export_receipt_sha256': sha(args.train_export / 'receipt.json'),
        'development_features_or_labels_read': False, 'planned_classifier_fit_calls': 1})
    split = {'fit': fit_ids, 'calibration': calibration_ids, 'unit': 'whole photograph',
        'original_split_sha256': sha(args.split), 'additional_fit_photo': 'frame_0127',
        'calibration_was_in_detector_TRAIN': True, 'recording_independence_established': False}
    write(args.output / 'split.json', split)
    examples, audit, matrix, target = [], [], [], []
    for image in fit_ids:
        frame = frames[image]
        features = frame_features(frame)
        selected = helper.select_training_examples(frame['one2many']['predictions'], gold[image], frame['one2many']['final_anchor_ids'])
        audit.append({'image': image, **selected})
        for row in selected['selected']:
            values = features[row['proposal_index']]
            matrix.append(values['values']); target.append(row['label'])
            examples.append({'image': image, **row, 'features': values['values'], 'support_anchor': values['support_anchor']})
    matrix = np.asarray(matrix, dtype=np.float64).reshape(-1, helper.FEATURE_COUNT)
    target = np.asarray(target, dtype=np.int8)
    write(args.output / 'fit-examples.json.gz', {'examples': examples, 'selection_audit': audit})
    model = helper.fit(matrix, target)
    write(args.output / 'model.json', model)
    model = read(args.output / 'model.json')
    calibration_frames = {i: frames[i] for i in calibration_ids}
    scores, score_rows, timings = score_frames(calibration_frames, model)
    calibration = calibrate(calibration_frames, {i: gold[i] for i in calibration_ids}, scores)
    write(args.output / 'calibration-scores.json.gz', {'rows': score_rows, 'timings_seconds': timings})
    write(args.output / 'calibration.json.gz', calibration)
    policy = {'schema': 'r142-fixed-admission-policy-v1', 'model_sha256': sha(args.output / 'model.json'),
        'protocol_sha256': PROTOCOL_SHA, 'threshold_logit': calibration['threshold_logit'],
        'status': calibration['status'], 'policy_spec': helper.POLICY_SPEC,
        'calibration_sha256': sha(args.output / 'calibration.json.gz'), 'automatic_application_promotion': False}
    write(args.output / 'policy.json', policy)
    summary = {'schema': 'r142-fit-summary-v1', 'fit_calls': 1, 'detector_forwards': 0, 'detector_updates': 0,
        'fit_photographs': 113, 'calibration_photographs': 30, 'fit_examples': len(examples),
        'selection_counts': dict(sorted(sum((Counter(a['counts']) for a in audit), Counter()).items())),
        'class_counts': model['class_counts'], 'fit_iterations': model['iterations'],
        'feature_count': helper.FEATURE_COUNT, 'calibration_status': calibration['status'],
        'threshold_logit': calibration['threshold_logit'], 'calibration_thresholds': calibration['candidate_thresholds'],
        'calibration_baseline': calibration['baseline']['measurement'],
        'calibration_alternate': calibration['alternate']['measurement'],
        'calibration_selected': calibration['selected']['measurement'],
        'calibration_opportunities': calibration['opportunity_audit'],
        'calibration_changes': calibration['changes'], 'python': platform.python_version(),
        'runtime_versions': model['runtime_versions'], 'development_features_or_labels_read': False}
    summary['calibration_changes']['common_endpoints'].pop('rows', None)
    write(args.output / 'fit-summary.json', summary)
    need(source_hashes() == read(args.implementation)['source_sha256'], 'Source changed during helper fitting')
    write(args.output / 'sealed-fit.json', {'schema': 'r142-fitted-policy-seal-v1', 'sealed_at_utc': now(),
        'protocol_sha256': PROTOCOL_SHA, 'implementation_sha256': sha(args.implementation),
        'source_sha256': source_hashes(), 'train_manifest_sha256': sha(args.train_manifest),
        'train_export_receipt_sha256': sha(args.train_export / 'receipt.json'),
        'files': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        'development_helper_evaluation_started': False, 'actual_helper_fit_calls': 1})
    print(json.dumps({k: summary[k] for k in ('fit_examples', 'class_counts', 'fit_iterations',
        'calibration_status', 'threshold_logit', 'calibration_thresholds')}, indent=2))


def development_frames(native, protocol):
    staging = read(checked(native / 'staging.json', protocol['inputs']['native_staging_sha256']))
    details = read(checked(native / 'evaluation/details.json.gz', protocol['inputs']['development_details_sha256']))
    checked(native / 'evaluation/traces.json', protocol['inputs']['development_traces_sha256'])
    raw = np.load(checked(native / 'evaluation/native-stage-arrays.npz', protocol['inputs']['development_arrays_sha256']), allow_pickle=False)
    frames = {}
    images = sorted(details['predictions']['candidate']['one2one'])
    need(len(images) == 20, 'Development image inventory differs')
    for image in images:
        frame = {}
        for head in ('one2one', 'one2many'):
            frame[head] = {key: details[key]['candidate'][head][image] for key in
                ('predictions', 'final_anchor_ids', 'native_predictions', 'native_anchor_ids', 'suppression')}
            prefix = f'candidate/{head}/{image}'
            records = mapped_records(raw[prefix + '/preclip_rows'])
            selected = raw[prefix + '/selected_anchor_ids'].tolist()
            final, suppression = fixed_suppression(records, head)
            need(records == frame[head]['native_predictions'] and selected == frame[head]['native_anchor_ids']
                 and final == frame[head]['predictions'] and suppression == frame[head]['suppression'],
                 'Saved native/final replay differs')
        prefix = 'candidate/one2one/' + image
        stage, anchors = raw[prefix + '/stage_input'], raw[prefix + '/pool_anchor_ids']
        need(stage.shape == (1, 300, 12) and anchors.shape == (300,), 'Primary support pool contract differs')
        records = mapped_records(stage[0])
        valid = [i for i, p in enumerate(records) if positive_box(p)]
        frame['primary_pool_predictions'] = [records[i] for i in valid]
        frame['primary_pool_anchor_ids'] = [int(anchors[i]) for i in valid]
        frame['primary_pool_invalid_anchor_ids'] = [int(a) for i, a in enumerate(anchors) if i not in valid]
        frames[image] = frame
    raw.close()
    references = {}
    for ref in ('r116', 'r111'):
        spec = staging['references'][ref]
        checked(native / 'source' / spec['manifest_path'], spec['manifest_sha256'])
        references[ref] = {}
        for image, row in sorted(spec['labels'].items()):
            p = checked(native / 'source' / row['path'], row['sha256'])
            references[ref][image] = parse_pose_labels(p.read_text(), 1280, 720, image)
        need(set(references[ref]) == set(frames) and sum(map(len, references[ref].values())) == 666,
             'Development reference inventory differs')
    return frames, references, details


def evaluate_development(args):
    protocol = authenticate_implementation(args.implementation)
    need(not args.output.exists(), 'Existing development result preserved; choose a fresh directory')
    seal = read(args.fitted / 'sealed-fit.json')
    need(seal['protocol_sha256'] == PROTOCOL_SHA and seal['implementation_sha256'] == sha(args.implementation)
         and seal['source_sha256'] == source_hashes() and seal['actual_helper_fit_calls'] == 1
         and not seal['development_helper_evaluation_started'], 'Fitted seal differs or is incomplete')
    for name, expected in seal['files'].items():
        checked(args.fitted / name, expected)
    model, policy = read(args.fitted / 'model.json'), read(args.fitted / 'policy.json')
    need(policy['model_sha256'] == sha(args.fitted / 'model.json') and policy['protocol_sha256'] == PROTOCOL_SHA,
         'Fitted model/policy binding differs')
    args.output.mkdir(parents=True)
    write(args.output / 'evaluation-start.json', {'started_at_utc': now(),
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'protocol_sha256': PROTOCOL_SHA,
        'policy_sha256': sha(args.fitted / 'policy.json'), 'detector_forwards': 0, 'helper_fit_calls': 0})
    frames, references, recorded = development_frames(args.native, protocol)
    scores, rows, timings = score_frames(frames, model)
    outputs = policy_outputs(frames, scores, policy['threshold_logit'])
    results, deltas = {}, {}
    for ref, gold in references.items():
        results[ref] = {head: measured(gold, head_outputs(frames, head)) for head in ('one2one', 'one2many')}
        for head in ('one2one', 'one2many'):
            need(results[ref][head]['evaluation']['per_image'] == recorded['references'][ref]['candidate'][head]['per_image'],
                 'Saved R139 comparator matching differs')
        results[ref]['selector'] = measured(gold, outputs)
        deltas[ref] = comparison(results[ref]['one2one'], results[ref]['selector'])
    write(args.output / 'predictions.json.gz', {'images': outputs})
    write(args.output / 'details.json.gz', results)
    write(args.output / 'scores.json.gz', {'rows': rows, 'timings_seconds': timings})
    summary = {'schema': 'r142-development-results-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'model_sha256': sha(args.fitted / 'model.json'),
        'policy_sha256': sha(args.fitted / 'policy.json'), 'source_sha256': source_hashes(),
        'policy': policy, 'measurements': {ref: {k: v['measurement'] for k, v in arms.items()}
                                         for ref, arms in results.items()}, 'changes': deltas,
        'opportunity_audit': opportunity_audit(frames, references['r116'], results['r116']['one2one']),
        'added_outputs': sum(len(v['added']) for v in outputs.values()),
        'all_primary_prefixes_preserved': all(v['primary_prefix_preserved'] for v in outputs.values()),
        'work': {'detector_forwards': 0, 'detector_updates': 0, 'helper_fit_calls': 0,
                 'development_images_scored': len(frames), 'alternate_proposals': len(rows)},
        'score_seconds_by_image': timings, 'automatic_application_promotion': False,
        'limits': protocol['development']['limits'],
        'output_sha256': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    for value in summary['changes'].values():
        value['common_endpoints'].pop('rows')
    write(args.output / 'results.json', summary)
    print(json.dumps({'status': policy['status'], 'threshold_logit': policy['threshold_logit'],
        'added_outputs': summary['added_outputs'],
        'detection': {k: v['detection'] for k, v in summary['measurements']['r116'].items()},
        'gained': deltas['r116']['gained'], 'lost': deltas['r116']['lost']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('seal', 'fit-calibrate', 'evaluate'))
    parser.add_argument('--implementation', type=Path)
    parser.add_argument('--train-manifest', type=Path)
    parser.add_argument('--train-data', type=Path)
    parser.add_argument('--train-export', type=Path)
    parser.add_argument('--split', type=Path)
    parser.add_argument('--fitted', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    required = {'seal': (), 'fit-calibrate': ('implementation', 'train_manifest', 'train_data', 'train_export', 'split'),
                'evaluate': ('implementation', 'fitted', 'native')}[args.command]
    need(all(getattr(args, key) is not None for key in required), 'Required command inputs missing: ' + ', '.join(required))
    {'seal': make_implementation, 'fit-calibrate': fit_calibrate, 'evaluate': evaluate_development}[args.command](args)


if __name__ == '__main__':
    main()
