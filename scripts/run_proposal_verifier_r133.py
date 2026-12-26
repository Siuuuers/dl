#!/usr/bin/env python3
"""Fit/calibrate one frozen R133 verifier, then evaluate its sealed DEV policy.

These are separate commands. The first command reads only TRAIN image/label
payloads. The second never fits a classifier or selects a threshold.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from analyze_training_label_return_r114 import changes, evaluate, need, read, sha, write
from analyze_weak_size_r129 import load_gold, primary
from evaluate_pose import parse_pose_labels
from run_one2one_background_r94 import fixed_suppression
import proposal_appearance_r133 as appearance

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/thesis/evidence/proposal-verifier-r133/protocol.json'
PROTOCOL_SHA = 'a491b140f66695fde45aa6e82557b1a6b0a8338f0d3781aaabdc7b51e1ff1033'
SOURCES = ('scripts/run_proposal_verifier_r133.py', 'scripts/proposal_appearance_r133.py',
           'scripts/analyze_weak_size_r129.py', 'scripts/analyze_training_label_return_r114.py',
           'scripts/run_current_heads_r75.py', 'scripts/run_one2one_background_r94.py',
           'scripts/run_corner_average_r58.py', 'scripts/analyze_corner_suppression_r69.py',
           'scripts/evaluate_pose.py', 'scripts/pose_scoring.py',
           'scripts/audit_reflection_return.py')


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCES}


def frozen_inputs(args):
    need(sha(PROTOCOL) == PROTOCOL_SHA, 'Frozen protocol changed')
    protocol = read(PROTOCOL)
    staging_path = args.evidence / 'staging.json'
    need(sha(staging_path) == protocol['inputs']['staging_sha256'], 'Source staging changed')
    staging = read(staging_path)
    entries = {r['id']: r for r in staging['roles']['candidate']}
    need(len(entries) == 162, 'Source cohort changed')
    return protocol, entries


def fresh_directory(path):
    need(not path.exists(), 'Existing result preserved; choose a new output directory')
    path.mkdir(parents=True)


def image_at(data, entry):
    path = data / 'images' / entry['split'] / Path(entry['image']).name
    need(sha(path) == entry['image_sha256'], 'Original image differs: ' + entry['id'])
    with Image.open(path) as original:
        need(original.size == (1280, 720), 'Original image dimensions differ')
        return original.convert('RGB')


def train_gold(data, entries, ids):
    result = {}
    for image in ids:
        entry = entries[image]
        need(entry['split'] == 'train', 'Non-TRAIN label requested during fitting')
        path = data / 'labels/train' / (image + '.txt')
        need(sha(path) == entry['label_sha256'], 'TRAIN label changed: ' + image)
        result[image] = parse_pose_labels(path.read_text(), 1280, 720, image)
    return result


def make_split(entries):
    groups = {}
    for image, entry in entries.items():
        if entry['split'] == 'train':
            groups.setdefault(image.split('_')[0], []).append(image)
    need(set(groups) == {'new', 'old', 'frame'}, 'Unexpected TRAIN filename prefix')
    fit_ids, calibration_ids, by_prefix = [], [], {}
    for prefix, names in sorted(groups.items()):
        names.sort()
        cut = math.floor(.8 * len(names))
        fit_ids.extend(names[:cut]); calibration_ids.extend(names[cut:])
        by_prefix[prefix] = {'fit': names[:cut], 'calibration': names[cut:]}
    need(len(fit_ids) == 112 and len(calibration_ids) == 30, 'Fixed split counts differ')
    need(not set(fit_ids) & set(calibration_ids), 'Verifier split overlaps')
    return {'fit': sorted(fit_ids), 'calibration': sorted(calibration_ids), 'by_prefix': by_prefix,
            'unit': 'whole photograph', 'recording_independence_established': False,
            'calibration_was_in_detector_TRAIN': True}


def predictions_for(stages, ids):
    return ({i: stages[i]['predictions'] for i in ids},
            {i: stages[i]['final_anchor_ids'] for i in ids})


def evaluate_stages(gold, stages):
    p, a = predictions_for(stages, sorted(gold))
    measurement, detail = evaluate(gold, p, a)
    return {'measurement': measurement, 'evaluation': detail, 'images': stages}


def detection_ids(detail):
    return {c['reference_id'] for c in detail['cases'] if c['detected']}


def extra_ids(detail):
    return {(r['image'], r['anchor']) for r in detail['unmatched']}


def score_images(data, entries, stages, model, ids):
    scores, rows, timings = {}, [], []
    for image in ids:
        started = time.perf_counter()
        raster = image_at(data, entries[image])
        stage = stages[image]
        valid, features = [], []
        scores[image] = {}
        for anchor, prediction in zip(stage['final_anchor_ids'], stage['predictions']):
            try:
                appearance.crop_bounds(raster, prediction['bbox_xyxy'])
            except ValueError as error:
                rows.append({'image': image, 'anchor': anchor, 'status': 'invalid_roi',
                             'reason': str(error), 'logit': None})
                continue
            feature = appearance.extract_features(raster, prediction['bbox_xyxy'])
            valid.append((anchor, prediction)); features.append(feature)
        matrix = np.stack(features) if features else np.empty((0, appearance.FEATURE_COUNT))
        logits = appearance.decision_function(model, matrix)
        for (anchor, prediction), logit in zip(valid, logits):
            scores[image][anchor] = float(logit)
            rows.append({'image': image, 'anchor': anchor, 'status': 'scored',
                         'logit': float(logit), 'detector_score': prediction['confidence']})
        timings.append({'image': image, 'proposals': len(valid),
                        'seconds_image_load_hash_crop_hog_and_score': time.perf_counter() - started})
    return scores, rows, timings


def policy_outputs(baseline, lower, scores, threshold, kind):
    output = {}
    for image, base in baseline.items():
        bp, ba = base['predictions'], base['final_anchor_ids']
        low = lower[image]
        lp, la = low['predictions'], low['final_anchor_ids']
        lookup = dict(zip(la, lp))
        need(all(a in lookup and lookup[a] == p for a, p in zip(ba, bp)),
             'Baseline is not an unchanged subset of the lower-floor survivors')
        if kind == 'admission':
            accepted = [(a, p) for a, p in zip(ba, bp)]
            if threshold is not None:
                accepted += [(a, p) for a, p in zip(la, lp) if a not in ba
                             and p['confidence'] <= .25 and a in scores[image]
                             and scores[image][a] >= threshold]
        elif kind == 'rejection':
            accepted = [(a, p) for a, p in zip(ba, bp)
                        if threshold is None or a not in scores[image] or scores[image][a] >= threshold]
        else:
            raise ValueError('Unknown operating policy')
        anchors = [a for a, _ in accepted]
        final, suppression = fixed_suppression([p for _, p in accepted], 'one2one')
        retained = suppression['retained_native_prediction_indices']
        kept = [anchors[index] for index in retained]
        if kind == 'admission':
            need(set(ba).issubset(kept), 'Admission displaced a protected baseline output')
        output[image] = {'predictions': final, 'final_anchor_ids': kept,
                         'suppression': suppression}
    return output


def select_threshold(gold, baseline, lower, scores, kind):
    before = evaluate_stages(gold, baseline)
    seen, old_extras = detection_ids(before['evaluation']), extra_ids(before['evaluation'])
    candidates = set()
    for image, base in baseline.items():
        anchors = set(base['final_anchor_ids'])
        for anchor, value in scores[image].items():
            if (kind == 'admission' and anchor not in anchors) or (kind == 'rejection' and anchor in anchors):
                candidates.add(value if kind == 'admission' else float(np.nextafter(value, np.inf)))
    records, best, best_value = [], None, 0
    for threshold in sorted(candidates, reverse=kind == 'admission'):
        after = evaluate_stages(gold, policy_outputs(baseline, lower, scores, threshold, kind))
        gained = detection_ids(after['evaluation']) - seen
        lost = seen - detection_ids(after['evaluation'])
        new_extras = extra_ids(after['evaluation']) - old_extras
        extra_reduction = before['measurement']['detection']['fp'] - after['measurement']['detection']['fp']
        valid = not lost and (not new_extras if kind == 'admission' else True)
        utility = len(gained) if kind == 'admission' else extra_reduction
        records.append({'threshold_logit': threshold, 'eligible': bool(valid),
                        'gained': sorted(gained), 'lost': sorted(lost),
                        'new_extra_anchor_ids': [[i, a] for i, a in sorted(new_extras)],
                        'total_extra_reduction': extra_reduction,
                        'detection': after['measurement']['detection']})
        # Sorting implements the fixed tie break; only a strict utility gain replaces it.
        if valid and utility > best_value:
            best, best_value = threshold, utility
    chosen = evaluate_stages(gold, policy_outputs(baseline, lower, scores, best, kind))
    return {'kind': kind, 'threshold_logit': best,
            'status': 'selected' if best is not None else 'abstain_keep_baseline',
            'selection_utility': best_value, 'candidate_thresholds': len(candidates),
            'baseline_measurement': before['measurement'], 'selected_measurement': chosen['measurement'],
            'changes': changes(before['evaluation'], chosen['evaluation']), 'trials': records}


def fit_calibrate(args):
    protocol, entries = frozen_inputs(args)
    split = make_split(entries)
    need(args.train_export is not None, 'TRAIN export is required for fitting')
    export_receipt = read(args.train_export / 'receipt.json')
    need(export_receipt['status'] == 'complete' and export_receipt['complete_TRAIN_export']
         and export_receipt['actual_forward_calls'] == 142 and export_receipt['model_state_unchanged']
         and export_receipt['optimizer_updates'] == 0, 'Incomplete or changed detector export')
    export_plan_path = args.train_export / 'plan.json'
    need(sha(export_plan_path) == export_receipt['output_sha256']['plan.json'], 'TRAIN export plan changed')
    export_plan = read(export_plan_path)
    need(export_plan['model_sha256'] == protocol['inputs']['candidate_checkpoint_sha256']
         and export_plan['staging_sha256'] == protocol['inputs']['staging_sha256']
         and export_plan['protocol_sha256'] == PROTOCOL_SHA
         and export_plan['mode'] == 'train' and export_plan['source_split'] == 'train'
         and export_plan['complete_TRAIN_export_requested'] and export_plan['requested_images'] == 142,
         'Detector export identities differ from the fixed experiment')
    need(export_plan['runtime'] == export_receipt['runtime'], 'Export runtime binding differs')
    expected_images = [{'id': i, 'file': Path(e['image']).name, 'sha256': e['image_sha256']}
                       for i, e in sorted(entries.items())
                       if e['split'] == 'train']
    need(export_plan['images'] == expected_images, 'Export image identity list differs')
    for name, expected in export_plan['source_sha256'].items():
        need(sha(ROOT / name) == expected, 'Detector export source changed: ' + name)
    from audit_score_assignment_r65 import NATIVE_FILES
    from run_current_heads_r75 import EXTRA_NATIVE
    need(export_plan['runtime']['native_files_sha256'] == {**NATIVE_FILES, **EXTRA_NATIVE},
         'Native inference source binding differs')
    proposals_path = args.train_export / 'proposals.json.gz'
    need(sha(proposals_path) == export_receipt['output_sha256']['proposals.json.gz'], 'TRAIN proposals changed')
    proposals = read(proposals_path)
    need(proposals['mode'] == 'train' and proposals['reference_labels_used'] is False,
         'Expected label-free TRAIN proposal export')
    all_ids = sorted(split['fit'] + split['calibration'])
    need(sorted(proposals['lower']['images']) == all_ids, 'TRAIN proposal membership changed')
    gold = train_gold(args.data, entries, all_ids)
    need(sum(map(len, gold.values())) == 3998, 'TRAIN target count changed')
    fresh_directory(args.output)
    sources = source_hashes()
    write(args.output / 'split.json', split)
    feature_rows, labels, ledger, examples = [], [], {}, []
    started = time.perf_counter()
    for image in split['fit']:
        stage = proposals['lower']['images'][image]
        selection = appearance.select_training_examples(stage['predictions'], gold[image], stage['final_anchor_ids'])
        ledger[image] = selection
        raster = image_at(args.data, entries[image])
        for selected in selection['selected']:
            prediction = stage['predictions'][selected['proposal_index']]
            feature_rows.append(appearance.extract_features(raster, prediction['bbox_xyxy']))
            labels.append(selected['label']); examples.append({'image': image, **selected})
    x = np.stack(feature_rows) if feature_rows else np.empty((0, appearance.FEATURE_COUNT))
    write(args.output / 'fit-examples.json.gz', {'images': ledger, 'selected': examples})
    write(args.output / 'fit-input-summary.json', {
        'protocol_sha256': PROTOCOL_SHA, 'fit_images': len(split['fit']),
        'selected_examples': len(labels), 'class_counts': dict(Counter(map(str, labels))),
        'feature_shape': list(x.shape), 'development_payloads_read': False})
    model = appearance.fit(x, labels)
    model.update(protocol_sha256=PROTOCOL_SHA, fit_image_ids=split['fit'])
    write(args.output / 'model.json', model)
    cal_ids = split['calibration']
    lower = {i: proposals['lower']['images'][i] for i in cal_ids}
    baseline = {i: proposals['baseline']['images'][i] for i in cal_ids}
    scores, score_rows, timings = score_images(args.data, entries, lower, model, cal_ids)
    calibration_gold = {i: gold[i] for i in cal_ids}
    policies = {kind: select_threshold(calibration_gold, baseline, lower, scores, kind)
                for kind in ('admission', 'rejection')}
    calibration = {'schema': 'r133-training-calibration-v1', 'protocol_sha256': PROTOCOL_SHA,
                   'images': cal_ids, 'fronts': sum(map(len, calibration_gold.values())),
                   'detector_in_sample': True, 'verifier_fit_disjoint': True,
                   'policies': policies, 'scores': score_rows, 'timings': timings,
                   'baseline': evaluate_stages(calibration_gold, baseline),
                   'lower': evaluate_stages(calibration_gold, lower)}
    write(args.output / 'calibration.json.gz', calibration)
    write(args.output / 'fit-summary.json', {
        'schema': 'r133-fit-summary-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': len(split['fit']), 'calibration_images': len(cal_ids),
        'fit_class_counts': model['class_counts'], 'fit_iterations': model['iterations'],
        'positive_known_corner_counts': dict(Counter(str(r.get('known_corners')) for r in examples if r['label'] == 1)),
        'example_status_counts': dict(sum((Counter(v['counts']) for v in ledger.values()), Counter())),
        'fit_and_calibration_seconds': time.perf_counter() - started,
        'detector_updates': 0, 'verifier_fit_calls': 1, 'development_features_or_labels_read': False,
        'policies': {k: {f: v[f] for f in ('threshold_logit', 'status', 'selection_utility')}
                     for k, v in policies.items()}})
    need(source_hashes() == sources, 'Source changed during fitting/calibration')
    seal = {'schema': 'r133-sealed-fit-v1', 'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
            'protocol_sha256': PROTOCOL_SHA, 'source_sha256': sources,
            'input_sha256': {'staging': sha(args.evidence / 'staging.json'),
                             'train_proposals': sha(proposals_path),
                             'train_export_plan': sha(export_plan_path),
                             'train_export_receipt': sha(args.train_export / 'receipt.json'),
                             'data_manifest': sha(args.data / 'input-manifest.json')},
            'files': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
            'DEV_verifier_evaluation_started': False}
    write(args.output / 'sealed-fit.json', seal)
    print(json.dumps(read(args.output / 'fit-summary.json'), indent=2))


def common_endpoints(before, after):
    def flatten(detail):
        return {f"{c['reference_id']}/K{p['slot']}": p['error_px']
                for c in detail['cases'] for p in c['known_corner_outcomes'] if p['available']}
    left, right = flatten(before), flatten(after)
    common = sorted(set(left) & set(right))
    return {'common_available': len(common),
            'availability_gained': sorted(set(right) - set(left)),
            'availability_lost': sorted(set(left) - set(right)),
            'unchanged_errors': sum(left[k] == right[k] for k in common),
            'maximum_absolute_difference_px': max((abs(left[k] - right[k]) for k in common), default=None)}


def evaluate_dev(args):
    protocol, entries = frozen_inputs(args)
    need(args.fitted is not None, 'A sealed fitted directory is required')
    seal = read(args.fitted / 'sealed-fit.json')
    need(seal['protocol_sha256'] == PROTOCOL_SHA and seal['source_sha256'] == source_hashes(),
         'Sealed protocol/source changed after fitting')
    for name, expected in seal['files'].items():
        need(sha(args.fitted / name) == expected, 'Sealed fit artifact changed: ' + name)
    need(sha(args.data / 'input-manifest.json') == seal['input_sha256']['data_manifest'], 'Input set changed')
    model, calibration = read(args.fitted / 'model.json'), read(args.fitted / 'calibration.json.gz')
    ids = sorted(i for i, e in entries.items() if e['split'] == 'val')
    raw_path = args.evidence / 'evaluation/native-stage-arrays.npz'
    need(sha(raw_path) == protocol['inputs']['DEV_raw_arrays_sha256'], 'Saved DEV arrays changed')
    raw = np.load(raw_path, allow_pickle=False)
    stages = {name: {i: primary(raw, i, floor) for i in ids}
              for name, floor in (('baseline', .25), ('lower', .10))}
    raw.close()
    expected = read(ROOT / 'docs/thesis/evidence/local-size-r129/dev-details.json.gz')
    gold = load_gold(args.evidence, ids)
    measured = {name: evaluate_stages(gold, value) for name, value in stages.items()}
    need(measured == expected, 'Complete saved-output baseline/lower replay differs from R129')
    fresh_directory(args.output)
    write(args.output / 'evaluation-start.json', {
        'protocol_sha256': PROTOCOL_SHA, 'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'),
        'started_at_utc': datetime.now(timezone.utc).isoformat(), 'baseline_and_lower_replay_exact': True})
    scores, score_rows, timings = score_images(args.data, entries, stages['lower'], model, ids)
    results = dict(measured)
    policy_changes = {}
    for kind in ('admission', 'rejection'):
        threshold = calibration['policies'][kind]['threshold_logit']
        output = policy_outputs(stages['baseline'], stages['lower'], scores, threshold, kind)
        results[kind] = evaluate_stages(gold, output)
        before, after = results['baseline']['evaluation'], results[kind]['evaluation']
        policy_changes[kind] = {**changes(before, after),
            'new_extra_anchor_ids': [[i, a] for i, a in sorted(extra_ids(after) - extra_ids(before))],
            'removed_extra_anchor_ids': [[i, a] for i, a in sorted(extra_ids(before) - extra_ids(after))],
            'common_endpoints': common_endpoints(before, after)}
    outcome = {}
    for item in results['lower']['evaluation']['unmatched']:
        outcome[(item['image'], item['anchor'])] = item['category'] + '_extra'
    prior_detected = detection_ids(results['baseline']['evaluation'])
    for case in results['lower']['evaluation']['cases']:
        if case['detected']:
            outcome[(case['image'], case['anchor'])] = ('recovery' if case['reference_id'] not in prior_detected else 'matched')
    for row in score_rows:
        row['lower_floor_outcome'] = outcome[(row['image'], row['anchor'])]
        row['baseline_output'] = row['anchor'] in stages['baseline'][row['image']]['final_anchor_ids']
        row['policy_outputs'] = {kind: row['anchor'] in results[kind]['images'][row['image']]['final_anchor_ids']
                                 for kind in ('admission', 'rejection')}
    write(args.output / 'details.json.gz', results)
    write(args.output / 'scores.json', {'model_sha256': sha(args.fitted / 'model.json'), 'rows': score_rows})
    summary = {'schema': 'r133-development-results-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'),
        'model_sha256': sha(args.fitted / 'model.json'), 'source_sha256': source_hashes(),
        'measurements': {name: result['measurement'] for name, result in results.items()},
        'policies': {k: {f: calibration['policies'][k][f] for f in ('threshold_logit', 'status', 'selection_utility')}
                     for k in ('admission', 'rejection')},
        'changes': policy_changes, 'timings': timings,
        'baseline_and_lower_R129_replay_exact': True,
        'work': {'development_detector_forwards': 0, 'verifier_fit_calls': 0, 'development_images_scored': len(ids),
                 'valid_proposals_scored': sum(r['status'] == 'scored' for r in score_rows),
                 'invalid_roi_abstentions': sum(r['status'] != 'scored' for r in score_rows)},
        'limits': ['Reused development images, partly the same video as TRAIN.',
                   'Calibration images were held out from verifier fitting, but were in detector training.',
                   'No independent-video improvement, calibrated correctness probability, or live-default change is claimed.'],
        'automatic_promotion': False,
        'outputs_sha256': {name: sha(args.output / name) for name in ('details.json.gz', 'scores.json')}}
    write(args.output / 'results.json', summary)
    print(json.dumps({'measurements': {k: v['detection'] for k, v in summary['measurements'].items()},
                      'policies': summary['policies'], 'changes': summary['changes']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit-calibrate', 'evaluate'))
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--train-export', type=Path)
    parser.add_argument('--fitted', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    existed_before = args.output.exists()
    try:
        (fit_calibrate if args.command == 'fit-calibrate' else evaluate_dev)(args)
    except Exception as error:
        if not existed_before and args.output.is_dir():
            write(args.output / 'failure.json', {
                'schema': 'r133-incomplete-run-v1', 'command': args.command,
                'status': 'not_complete_or_evaluable', 'type': type(error).__name__,
                'message': str(error), 'protocol_sha256': PROTOCOL_SHA,
                'policy_recipe_changed': False,
                'sealed_fit_created': (args.output / 'sealed-fit.json').exists()})
        raise


if __name__ == '__main__':
    main()
