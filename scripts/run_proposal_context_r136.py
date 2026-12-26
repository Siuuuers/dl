#!/usr/bin/env python3
"""Fit and evaluate the fixed R136 inside-plus-context representation ablation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from analyze_training_label_return_r114 import need, read, sha, write
from analyze_weak_size_r129 import load_gold, primary
from evaluate_pose import parse_pose_labels
import proposal_appearance_r133 as appearance
import proposal_context_r136 as context
import run_proposal_verifier_r133 as policy
import run_proposal_adequacy_r134 as adequacy
import run_proposal_rbf_r135 as nonlinear


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/thesis/evidence/proposal-context-r136/protocol.json'
PROTOCOL_SHA = '448daad4a1e13209f88809190736132c2ad8b3aa0e47efd9408bddb99b4f5f03'
PARENT134 = ROOT / 'docs/thesis/evidence/proposal-adequacy-r134'
PARENT135 = ROOT / 'docs/thesis/evidence/proposal-rbf-r135'
CONTROL_ARMS = {**{name: name for name in nonlinear.CONTROL_ARMS},
                'r135_admission': 'admission', 'r135_rejection': 'rejection', 'r135_combined': 'combined'}


def source_hashes():
    return {**nonlinear.source_hashes(),
            'scripts/proposal_context_r136.py': sha(ROOT / 'scripts/proposal_context_r136.py'),
            'scripts/run_proposal_context_r136.py': sha(Path(__file__))}


def load_protocol(path=PROTOCOL):
    return adequacy.checked_json(path, PROTOCOL_SHA, 'Frozen R136 protocol')


def inputs(args):
    protocol = load_protocol()
    bound = {}
    for name, root in (('parent_r134', PARENT134), ('parent_r135', PARENT135)):
        bound[name] = {}
        for filename, digest in protocol[name].items():
            if filename.startswith('dev/'):
                continue
            need(sha(root / filename) == digest, name + ' file identity differs: ' + filename)
            if not filename.endswith('.npz'):
                bound[name][filename] = read(root / filename)
    prior135, prior134, entries, manifest, split, original_examples, fitted134 = nonlinear.inputs(args)
    need(prior135 == bound['parent_r135']['protocol.json']
         and prior134 == bound['parent_r134']['protocol.json'], 'Inherited experiment protocols differ')
    nonlinear.validate_seal(PARENT135 / 'fit', prior135, prior134, nonlinear.source_hashes())
    fixed = protocol['fixed_inputs']
    need(fitted134['fit/model.json']['feature_array_sha256_f64_le'] == fixed['inside_feature_array_sha256_f64_le']
         and fitted134['fit/model.json']['label_array_sha256_i8'] == fixed['label_array_sha256_i8']
         and fitted134['fit/model.json']['class_counts'] == fixed['fit_class_counts'],
         'Pinned inside-feature/label identity differs')
    need(protocol['features']['count'] == context.FEATURE_COUNT
         and protocol['features']['schema'] == context.SCHEMA
         and protocol['features']['context_fraction'] == context.CONTEXT_FRACTION
         and protocol['features']['context_minimum_pixels'] == context.CONTEXT_MINIMUM_PIXELS,
         'Fixed context feature recipe differs')
    for key in ('C', 'class_weight', 'max_iter', 'penalty', 'random_state', 'solver', 'fit_thread_limit'):
        need(protocol['fit'][key] == context.FIT_SPEC[key], 'Fixed context fit recipe differs: ' + key)
    return protocol, prior135, prior134, entries, manifest, split, original_examples, fitted134


def score_images(data, entries, stages, model, ids):
    scores, rows, timings = {}, [], []
    for image in ids:
        started = time.perf_counter()
        raster = policy.image_at(data, entries[image])
        stage, valid, features = stages[image], [], []
        scores[image] = {}
        for anchor, prediction in zip(stage['final_anchor_ids'], stage['predictions']):
            try:
                appearance.crop_bounds(raster, prediction['bbox_xyxy'])
            except ValueError as error:
                rows.append({'image': image, 'anchor': anchor, 'status': 'invalid_roi',
                             'reason': str(error), 'logit': None})
                continue
            features.append(context.extract_features(raster, prediction['bbox_xyxy']))
            valid.append((anchor, prediction))
        matrix = np.stack(features) if features else np.empty((0, context.FEATURE_COUNT))
        logits = context.decision_function(model, matrix)
        for (anchor, prediction), value in zip(valid, logits):
            scores[image][anchor] = float(value)
            rows.append({'image': image, 'anchor': anchor, 'status': 'scored',
                         'logit': float(value), 'detector_score': prediction['confidence']})
        timings.append({'image': image, 'proposals': len(valid),
                        'seconds_image_load_hash_crop_context_hog_and_score': time.perf_counter() - started})
    return scores, rows, timings


def calibrate_combined(gold, baseline, lower, scores, policies):
    result = nonlinear.calibrate_combined(gold, baseline, lower, scores, policies)
    result.update(score_kind='linear_decision_logit',
                  legacy_field='threshold_logit contains a linear decision logit, not calibrated correctness confidence.')
    return result


def fit_calibrate(args):
    protocol, _, prior134, entries, _, split, original_examples, fitted134 = inputs(args)
    proposals = adequacy.export_inputs(args, prior134, entries, split)
    gold = policy.train_gold(args.data, entries, sorted(split['fit'] + split['calibration']))
    need(sum(map(len, gold.values())) == prior134['inputs']['train_fronts'], 'TRAIN census differs')
    sources, features, labels, selected = source_hashes(), [], [], []
    started = time.perf_counter()
    for image in split['fit']:
        stage = proposals['lower']['images'][image]
        selection = adequacy.expanded_selection(stage['predictions'], gold[image], stage['final_anchor_ids'],
                                                original_examples['images'][image])
        need(selection == fitted134['fit/fit-examples.json.gz']['images'][image], 'R134 expanded selection differs')
        raster = policy.image_at(args.data, entries[image])
        for row in selection['selected']:
            selected.append({'image': image, **row})
            prediction = stage['predictions'][row['proposal_index']]
            features.append(context.extract_features(raster, prediction['bbox_xyxy']))
            labels.append(row['label'])
    need(selected == fitted134['fit/fit-examples.json.gz']['selected'], 'R134 selected row order differs')
    features, labels = np.stack(features), np.asarray(labels, dtype=np.int8)
    fixed = protocol['fixed_inputs']
    inside_hash = context.array_hash(features[:, :appearance.FEATURE_COUNT], '<f8')
    label_hash = context.array_hash(labels, 'i1')
    corners = dict(Counter(str(row['known_corners']) for row in selected if row['label'] == 1))
    need(inside_hash == fixed['inside_feature_array_sha256_f64_le']
         and label_hash == fixed['label_array_sha256_i8']
         and features.shape == (fixed['fit_rows'], context.FEATURE_COUNT)
         and dict(Counter(map(str, labels))) == fixed['fit_class_counts']
         and corners == prior134['supervision']['expected_positive_known_corner_counts'],
         'Fixed inside-feature/label/corner census differs; context fit may not start')
    write(args.output / 'split.json', split)
    write(args.output / 'fit-input-summary.json', {
        'schema': 'r136-fit-input-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': len(split['fit']), 'selected_examples': len(labels),
        'feature_shape': list(features.shape), 'class_counts': fixed['fit_class_counts'],
        'inside_feature_array_sha256_f64_le': inside_hash,
        'feature_array_sha256_f64_le': context.array_hash(features, '<f8'), 'label_array_sha256_i8': label_hash,
        'positive_known_corner_counts': corners, 'parent_selected_identities_and_order_exact': True,
        'development_payloads_read': False, 'new_detector_forwards': 0})
    model = context.fit(features, labels)
    model.update(protocol_sha256=PROTOCOL_SHA, fit_image_ids=split['fit'],
                 parent_r134_model_sha256=protocol['parent_r134']['fit/model.json'])
    write(args.output / 'model.json', model)
    cal = split['calibration']
    baseline = {i: proposals['baseline']['images'][i] for i in cal}
    lower = {i: proposals['lower']['images'][i] for i in cal}
    scores, rows, timings = score_images(args.data, entries, lower, model, cal)
    targets = {i: gold[i] for i in cal}
    policies = {k: policy.select_threshold(targets, baseline, lower, scores, k)
                for k in ('admission', 'rejection')}
    for value in policies.values():
        value['score_kind'] = 'linear_decision_logit'
    policies['combined'] = calibrate_combined(targets, baseline, lower, scores, policies)
    write(args.output / 'calibration.json.gz', {
        'schema': 'r136-training-calibration-v1', 'protocol_sha256': PROTOCOL_SHA,
        'score_kind': 'linear_decision_logit', 'images': cal, 'fronts': sum(map(len, targets.values())),
        'detector_in_sample': True, 'verifier_fit_disjoint': True, 'policies': policies,
        'scores': rows, 'timings': timings, 'baseline': policy.evaluate_stages(targets, baseline),
        'lower': policy.evaluate_stages(targets, lower)})
    summary = {
        'schema': 'r136-fit-summary-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': len(split['fit']), 'calibration_images': len(cal), 'fit_class_counts': model['class_counts'],
        'feature_count': context.FEATURE_COUNT, 'fit_iterations': model['iterations'],
        'positive_known_corner_counts': corners, 'inside_feature_array_sha256_f64_le': inside_hash,
        'feature_array_sha256_f64_le': model['feature_array_sha256_f64_le'],
        'native_portable_max_absolute_logit_delta': model['native_portable_max_absolute_logit_delta'],
        'native_portable_parity_rows': model['native_portable_parity_rows'],
        'native_portable_atol': 1e-10, 'native_portable_rtol': 1e-12,
        'model_json_bytes': (args.output / 'model.json').stat().st_size,
        'fit_and_calibration_seconds': time.perf_counter() - started, 'new_detector_forwards': 0,
        'detector_updates': 0, 'verifier_fit_calls': 1, 'scaler_fits': 1,
        'development_features_or_labels_read': False, 'score_kind': 'linear_decision_logit',
        'policies': nonlinear.compact_policies(policies)}
    write(args.output / 'fit-summary.json', summary)
    need(source_hashes() == sources, 'Sources changed during context fitting/calibration')
    write(args.output / 'sealed-fit.json', {
        'schema': 'r136-sealed-fit-v1', 'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': PROTOCOL_SHA, 'source_sha256': sources,
        'parent_r134_sha256': protocol['parent_r134'], 'parent_r135_sha256': protocol['parent_r135'],
        'input_sha256': {'staging': prior134['inputs']['staging_sha256'],
                         'data_manifest': prior134['parent']['input_manifest_sha256'],
                         'train_proposals': prior134['parent']['train_proposals_sha256'],
                         'inside_feature_matrix': inside_hash, 'labels': label_hash},
        'files': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        'DEV_verifier_evaluation_started': False})
    print(json.dumps(summary, indent=2))


def validate_seal(folder, protocol, prior134, sources):
    seal = read(folder / 'sealed-fit.json')
    need(seal['schema'] == 'r136-sealed-fit-v1' and seal['protocol_sha256'] == PROTOCOL_SHA
         and seal['source_sha256'] == sources and seal['parent_r134_sha256'] == protocol['parent_r134']
         and seal['parent_r135_sha256'] == protocol['parent_r135']
         and seal['DEV_verifier_evaluation_started'] is False, 'Sealed R136 source/protocol/parent differs')
    need(set(seal['files']) == {'run-start.json', 'split.json', 'fit-input-summary.json', 'model.json',
         'calibration.json.gz', 'fit-summary.json'}, 'Sealed R136 inventory differs')
    for name, digest in seal['files'].items():
        need(sha(folder / name) == digest, 'Sealed R136 file differs: ' + name)
    need(seal['input_sha256'] == {
        'staging': prior134['inputs']['staging_sha256'], 'data_manifest': prior134['parent']['input_manifest_sha256'],
        'train_proposals': prior134['parent']['train_proposals_sha256'],
        'inside_feature_matrix': protocol['fixed_inputs']['inside_feature_array_sha256_f64_le'],
        'labels': protocol['fixed_inputs']['label_array_sha256_i8']}, 'Sealed R136 inputs differ')
    return seal


def evaluate_dev(args):
    protocol, _, prior134, entries, manifest, _, _, _ = inputs(args)
    need(args.fitted is not None, 'A sealed R136 context fit is required')
    sources = source_hashes()
    seal = validate_seal(args.fitted, protocol, prior134, sources)
    model, calibration = read(args.fitted / 'model.json'), read(args.fitted / 'calibration.json.gz')
    need(model['protocol_sha256'] == calibration['protocol_sha256'] == PROTOCOL_SHA
         and calibration['schema'] == 'r136-training-calibration-v1', 'R136 fitted artifact protocol differs')
    context.validate_artifact(model)
    ids = sorted(i for i, e in entries.items() if e['split'] == 'val')
    raw_path = args.evidence / 'evaluation/native-stage-arrays.npz'
    need(sha(raw_path) == prior134['inputs']['DEV_raw_arrays_sha256'], 'DEV native arrays differ')
    with np.load(raw_path, allow_pickle=False) as raw:
        stages = {name: {i: primary(raw, i, floor) for i in ids}
                  for name, floor in (('baseline', .25), ('lower', .10))}
    gold = load_gold(args.evidence, ids)
    for row in manifest['records']:
        if row['split'] == 'val':
            path = args.data / row['label']
            need(sha(path) == row['label_sha256'], 'Staged DEV reference differs')
            need(parse_pose_labels(path.read_text(), 1280, 720, row['id']) == gold[row['id']],
                 'Staged/authenticated DEV references differ')
    old_summary = adequacy.checked_json(PARENT135 / 'dev/results.json', protocol['parent_r135']['dev/results.json'],
                                        'R135 DEV results')
    old_details = adequacy.checked_json(PARENT135 / 'dev/details.json.gz', protocol['parent_r135']['dev/details.json.gz'],
                                        'R135 DEV details')
    # Authenticate the intermediate R134 controls as well as their R135 copies.
    mid_summary = adequacy.checked_json(PARENT134 / 'dev/results.json', protocol['parent_r134']['dev/results.json'],
                                        'R134 DEV results')
    mid_details = adequacy.checked_json(PARENT134 / 'dev/details.json.gz', protocol['parent_r134']['dev/details.json.gz'],
                                        'R134 DEV details')
    for old_name, mid_name in nonlinear.CONTROL_ARMS.items():
        need(old_details[old_name] == mid_details[mid_name]
             and old_summary['measurements'][old_name] == mid_summary['measurements'][mid_name],
             'Intermediate frozen control differs: ' + old_name)
    results = {k: policy.evaluate_stages(gold, v) for k, v in stages.items()}
    for new_name, old_name in CONTROL_ARMS.items():
        replay = results[new_name] if new_name in results else policy.evaluate_stages(gold, old_details[old_name]['images'])
        need(replay == old_details[old_name] and replay['measurement'] == old_summary['measurements'][old_name],
             'Frozen R135 control differs: ' + old_name)
        results[new_name] = replay
    started = datetime.now(timezone.utc).isoformat()
    need(seal['sealed_at_utc'] < started, 'Context fit was not sealed before DEV scoring')
    write(args.output / 'evaluation-start.json', {
        'schema': 'r136-evaluation-start-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'started_at_utc': started,
        'all_nine_R135_controls_replayed_exactly': True})
    scores, rows, timings = score_images(args.data, entries, stages['lower'], model, ids)
    empty, comparisons, baseline_changes = sorted(i for i in ids if not gold[i]), {}, {}
    for kind in ('admission', 'rejection', 'combined'):
        output = (nonlinear.combined_outputs(stages['baseline'], stages['lower'], scores, calibration['policies']['combined'])
                  if kind == 'combined' else policy.policy_outputs(stages['baseline'], stages['lower'], scores,
                       calibration['policies'][kind]['threshold_logit'], kind))
        results[kind] = policy.evaluate_stages(gold, output)
        comparisons[kind] = adequacy.compare(results['r133_rejection'], results[kind], empty)
        baseline_changes[kind] = adequacy.compare(results['baseline'], results[kind], empty)
    outcome = {(row['image'], row['anchor']): row['category'] + '_extra'
               for row in results['lower']['evaluation']['unmatched']}
    detected = policy.detection_ids(results['baseline']['evaluation'])
    for case in results['lower']['evaluation']['cases']:
        if case['detected']:
            outcome[(case['image'], case['anchor'])] = ('recovery' if case['reference_id'] not in detected else 'matched')
    for row in rows:
        row['lower_floor_outcome'] = outcome[(row['image'], row['anchor'])]
        row['baseline_output'] = row['anchor'] in stages['baseline'][row['image']]['final_anchor_ids']
        row['policy_outputs'] = {k: row['anchor'] in results[k]['images'][row['image']]['final_anchor_ids']
                                 for k in ('admission', 'rejection', 'combined')}
    need(source_hashes() == sources, 'Sources changed during DEV context scoring')
    write(args.output / 'details.json.gz', results)
    write(args.output / 'scores.json', {'schema': 'r136-proposal-scores-v1', 'score_kind': 'linear_decision_logit',
                                      'model_sha256': sha(args.fitted / 'model.json'), 'rows': rows})
    summary = {
        'schema': 'r136-development-results-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'model_sha256': sha(args.fitted / 'model.json'),
        'source_sha256': sources, 'parent_r134_sha256': protocol['parent_r134'], 'parent_r135_sha256': protocol['parent_r135'],
        'measurements': {k: v['measurement'] for k, v in results.items()},
        'policies': nonlinear.compact_policies(calibration['policies']), 'score_kind': 'linear_decision_logit',
        'changes': baseline_changes, 'comparisons_to_r133_rejection': comparisons, 'timings': timings,
        'all_nine_R135_controls_replayed_exactly': True, 'combined_is_separate_integration_check': True,
        'work': {'new_detector_forwards': 0, 'development_detector_forwards': 0, 'verifier_fit_calls': 0,
                 'development_images_scored': len(ids), 'valid_proposals_scored': sum(r['status'] == 'scored' for r in rows),
                 'invalid_roi_abstentions': sum(r['status'] != 'scored' for r in rows)},
        'limits': [protocol['scope']['limits'], prior134['success']['seed46']], 'automatic_promotion': False,
        'outputs_sha256': {name: sha(args.output / name) for name in ('details.json.gz', 'scores.json')}}
    write(args.output / 'results.json', summary)
    print(json.dumps({'measurements': {k: v['detection'] for k, v in summary['measurements'].items()},
                     'policies': summary['policies'], 'comparisons_to_r133_rejection': comparisons}, indent=2))


def execute(args):
    policy.fresh_directory(args.output)
    write(args.output / 'run-start.json', {'schema': 'r136-run-start-v1', 'command': args.command,
          'started_at_utc': datetime.now(timezone.utc).isoformat(), 'expected_protocol_sha256': PROTOCOL_SHA})
    try:
        (fit_calibrate if args.command == 'fit-calibrate' else evaluate_dev)(args)
    except Exception as error:
        write(args.output / 'failure.json', {'schema': 'r136-incomplete-run-v1', 'command': args.command,
              'status': 'not_complete_or_evaluable', 'type': type(error).__name__, 'message': str(error),
              'protocol_sha256': PROTOCOL_SHA, 'policy_recipe_changed': False,
              'sealed_fit_created': (args.output / 'sealed-fit.json').exists()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit-calibrate', 'evaluate'))
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--train-export', type=Path)
    parser.add_argument('--fitted', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    execute(parser.parse_args())


if __name__ == '__main__':
    main()
