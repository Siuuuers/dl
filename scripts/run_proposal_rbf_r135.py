#!/usr/bin/env python3
"""Execute the fixed R135 classifier-family ablation and declared composition."""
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
import proposal_rbf_r135 as rbf
import run_proposal_verifier_r133 as policy
import run_proposal_adequacy_r134 as adequacy


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/thesis/evidence/proposal-rbf-r135/protocol.json'
PROTOCOL_SHA = 'db59754625e51bea693f89a5aa67957566c749b306befe246b42632e515c06f5'
PARENT = ROOT / 'docs/thesis/evidence/proposal-adequacy-r134'
CONTROL_ARMS = {'baseline': 'baseline', 'lower': 'lower', 'r133_admission': 'r133_admission',
                'r133_rejection': 'r133_rejection', 'r134_admission': 'admission', 'r134_rejection': 'rejection'}
SCORE_NOTE = 'threshold_logit is a legacy policy key containing an SVM decision margin, not a logit.'


def source_hashes():
    return {**adequacy.source_hashes(),
            'scripts/proposal_rbf_r135.py': sha(ROOT / 'scripts/proposal_rbf_r135.py'),
            'scripts/run_proposal_rbf_r135.py': sha(Path(__file__))}


def load_protocol(path=PROTOCOL):
    return adequacy.checked_json(path, PROTOCOL_SHA, 'Frozen R135 protocol')


def inputs(args):
    protocol = load_protocol()
    bound = {name: adequacy.checked_json(PARENT / name, digest, 'R134 ' + name)
             for name, digest in protocol['parent_r134'].items() if not name.startswith('dev/')}
    prior, entries, manifest, split, original_examples = adequacy.inputs(args)
    need(prior == bound['protocol.json'], 'R134 input protocol differs')
    adequacy.validate_seal(PARENT / 'fit', prior, adequacy.source_hashes())
    need(split == bound['fit/split.json'], 'R134 split differs')
    model = bound['fit/model.json']
    appearance.validate_artifact(model)
    need(model['feature_array_sha256_f64_le'] == protocol['fixed_inputs']['feature_array_sha256_f64_le']
         and model['label_array_sha256_i8'] == protocol['fixed_inputs']['label_array_sha256_i8']
         and model['class_counts'] == protocol['fixed_inputs']['fit_class_counts'],
         'R134 feature/label identity differs')
    need(all(protocol['classifier'][key] == value for key, value in rbf.CLASSIFIER_SPEC.items()),
         'Fixed R135 classifier recipe differs')
    need(protocol['portable']['batch_rows'] == rbf.BATCH_ROWS and protocol['portable']['schema'] == rbf.SCHEMA,
         'Portable scoring recipe differs')
    return protocol, prior, entries, manifest, split, original_examples, bound


def score_images(data, entries, stages, model, arrays, ids):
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
                             'reason': str(error), 'margin': None})
                continue
            features.append(appearance.extract_features(raster, prediction['bbox_xyxy']))
            valid.append((anchor, prediction))
        matrix = np.stack(features) if features else np.empty((0, rbf.FEATURE_COUNT))
        margins = rbf.decision_function(model, arrays, matrix)
        for (anchor, prediction), margin in zip(valid, margins):
            scores[image][anchor] = float(margin)
            rows.append({'image': image, 'anchor': anchor, 'status': 'scored',
                         'margin': float(margin), 'detector_score': prediction['confidence']})
        timings.append({'image': image, 'proposals': len(valid),
                        'seconds_image_load_hash_crop_hog_and_kernel': time.perf_counter() - started})
    return scores, rows, timings


def composition(baseline, lower, scores, rejection_threshold, admission_threshold):
    kept = policy.policy_outputs(baseline, lower, scores, rejection_threshold, 'rejection')
    # The admission primitive's <=0.25 constraint prevents restoring rejected strong boxes.
    return policy.policy_outputs(kept, lower, scores, admission_threshold, 'admission')


def calibrate_combined(gold, baseline, lower, scores, policies):
    rejection = policies['rejection']['threshold_logit']
    admission = policies['admission']['threshold_logit']
    before = policy.evaluate_stages(gold, baseline)
    attempted = policy.evaluate_stages(gold, composition(baseline, lower, scores, rejection, admission))
    empty = sorted(i for i, refs in gold.items() if not refs)
    change = adequacy.compare(before, attempted, empty)
    guard = {'no_baseline_reference_lost': not change['lost'],
             'no_new_unmatched_image_anchor': not change['new_extra_anchor_ids']}
    enabled = all(guard.values())
    selected = attempted if enabled else before
    return {'kind': 'combined', 'enabled': enabled,
            'status': 'selected_composition' if enabled else 'abstain_keep_baseline',
            'score_kind': 'svm_decision_margin', 'legacy_field': SCORE_NOTE,
            'rejection_threshold_logit': rejection, 'admission_threshold_logit': admission,
            'guard': guard, 'composition_trials': 1, 'joint_threshold_search': False,
            'attempted_measurement': attempted['measurement'], 'attempted_changes': change,
            'selected_measurement': selected['measurement'],
            'selected_changes': adequacy.compare(before, selected, empty)}


def combined_outputs(baseline, lower, scores, selected):
    if not selected['enabled']:
        return baseline
    return composition(baseline, lower, scores, selected['rejection_threshold_logit'],
                       selected['admission_threshold_logit'])


def fit_calibrate(args):
    protocol, prior, entries, _, split, original_examples, bound = inputs(args)
    proposals = adequacy.export_inputs(args, prior, entries, split)
    gold = policy.train_gold(args.data, entries, sorted(split['fit'] + split['calibration']))
    need(sum(map(len, gold.values())) == prior['inputs']['train_fronts'], 'TRAIN census differs')
    sources, features, labels, selected = source_hashes(), [], [], []
    started = time.perf_counter()
    for image in split['fit']:
        stage = proposals['lower']['images'][image]
        selection = adequacy.expanded_selection(stage['predictions'], gold[image], stage['final_anchor_ids'],
                                                original_examples['images'][image])
        need(selection == bound['fit/fit-examples.json.gz']['images'][image], 'R134 expanded ledger differs')
        raster = policy.image_at(args.data, entries[image])
        for row in selection['selected']:
            selected.append({'image': image, **row})
            prediction = stage['predictions'][row['proposal_index']]
            features.append(appearance.extract_features(raster, prediction['bbox_xyxy']))
            labels.append(row['label'])
    need(selected == bound['fit/fit-examples.json.gz']['selected'], 'R134 selected order differs')
    features, labels = np.stack(features), np.asarray(labels, dtype=np.int8)
    fixed = protocol['fixed_inputs']
    feature_hash, label_hash = rbf.array_hash(features, '<f8'), rbf.array_hash(labels, 'i1')
    need(feature_hash == fixed['feature_array_sha256_f64_le'] and label_hash == fixed['label_array_sha256_i8']
         and features.shape == (fixed['fit_rows'], fixed['feature_count'])
         and dict(Counter(map(str, labels))) == fixed['fit_class_counts'],
         'Reconstructed R134 features/labels differ; no SVC fit may start')
    write(args.output / 'split.json', split)
    write(args.output / 'fit-input-summary.json', {
        'schema': 'r135-fit-input-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': len(split['fit']), 'selected_examples': len(labels),
        'class_counts': fixed['fit_class_counts'], 'feature_shape': list(features.shape),
        'feature_array_sha256_f64_le': feature_hash, 'label_array_sha256_i8': label_hash,
        'parent_selected_identities_and_order_exact': True, 'parent_scaler_reused': True,
        'development_payloads_read': False, 'new_detector_forwards': 0})
    model, payload = rbf.fit(features, labels, bound['fit/model.json'])
    need(model['mean'] == bound['fit/model.json']['mean'] and model['scale'] == bound['fit/model.json']['scale'],
         'Parent fitted scaler changed')
    model.update(protocol_sha256=PROTOCOL_SHA, fit_image_ids=split['fit'],
                 parent_r134_model_sha256=protocol['parent_r134']['fit/model.json'])
    (args.output / 'support-vectors.npz').write_bytes(payload)
    write(args.output / 'model.json', model)
    arrays = rbf.load_support_vectors((args.output / 'support-vectors.npz').read_bytes(), read(args.output / 'model.json'))
    cal = split['calibration']
    baseline = {i: proposals['baseline']['images'][i] for i in cal}
    lower = {i: proposals['lower']['images'][i] for i in cal}
    scores, rows, timings = score_images(args.data, entries, lower, model, arrays, cal)
    targets = {i: gold[i] for i in cal}
    policies = {k: policy.select_threshold(targets, baseline, lower, scores, k)
                for k in ('admission', 'rejection')}
    for value in policies.values():
        value.update(score_kind='svm_decision_margin', legacy_field=SCORE_NOTE)
    policies['combined'] = calibrate_combined(targets, baseline, lower, scores, policies)
    write(args.output / 'calibration.json.gz', {
        'schema': 'r135-training-calibration-v1', 'protocol_sha256': PROTOCOL_SHA,
        'score_kind': 'svm_decision_margin', 'legacy_field': SCORE_NOTE,
        'images': cal, 'fronts': sum(map(len, targets.values())), 'detector_in_sample': True,
        'verifier_fit_disjoint': True, 'policies': policies, 'scores': rows, 'timings': timings,
        'baseline': policy.evaluate_stages(targets, baseline), 'lower': policy.evaluate_stages(targets, lower)})
    summary = {
        'schema': 'r135-fit-summary-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': len(split['fit']), 'calibration_images': len(cal), 'fit_class_counts': model['class_counts'],
        'fit_iterations': model['iterations'], 'support_vector_count': model['support_vector_count'],
        'support_class_counts': model['support_class_counts'], 'resolved_gamma': model['resolved_gamma'],
        'native_portable_max_absolute_margin_delta': model['native_portable_max_absolute_margin_delta'],
        'native_portable_parity_rows': model['native_portable_parity_rows'],
        'native_portable_atol': rbf.PARITY_ATOL, 'native_portable_rtol': rbf.PARITY_RTOL,
        'model_json_bytes': (args.output / 'model.json').stat().st_size, 'support_vectors_bytes': len(payload),
        'fit_and_calibration_seconds': time.perf_counter() - started, 'new_detector_forwards': 0,
        'detector_updates': 0, 'verifier_fit_calls': 1, 'scaler_fits': 0,
        'development_features_or_labels_read': False, 'score_kind': 'svm_decision_margin',
        'policies': compact_policies(policies)}
    write(args.output / 'fit-summary.json', summary)
    need(source_hashes() == sources, 'Sources changed during fitting/calibration')
    write(args.output / 'sealed-fit.json', {
        'schema': 'r135-sealed-fit-v1', 'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': PROTOCOL_SHA, 'source_sha256': sources, 'parent_r134_sha256': protocol['parent_r134'],
        'input_sha256': {'staging': prior['inputs']['staging_sha256'],
                         'data_manifest': prior['parent']['input_manifest_sha256'],
                         'train_proposals': prior['parent']['train_proposals_sha256'],
                         'feature_matrix': feature_hash, 'labels': label_hash},
        'files': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        'DEV_verifier_evaluation_started': False})
    print(json.dumps(summary, indent=2))


def compact_policies(policies):
    result = {k: {f: policies[k][f] for f in ('threshold_logit', 'status', 'selection_utility', 'score_kind')}
              for k in ('admission', 'rejection')}
    result['combined'] = {f: policies['combined'][f] for f in (
        'enabled', 'status', 'rejection_threshold_logit', 'admission_threshold_logit', 'guard', 'score_kind')}
    return result


def validate_seal(folder, protocol, prior, sources):
    seal = read(folder / 'sealed-fit.json')
    need(seal['schema'] == 'r135-sealed-fit-v1' and seal['protocol_sha256'] == PROTOCOL_SHA
         and seal['source_sha256'] == sources and seal['parent_r134_sha256'] == protocol['parent_r134']
         and seal['DEV_verifier_evaluation_started'] is False, 'Sealed R135 source/protocol/parent differs')
    need(set(seal['files']) == {'run-start.json', 'split.json', 'fit-input-summary.json', 'model.json',
         'support-vectors.npz', 'calibration.json.gz', 'fit-summary.json'}, 'Sealed R135 inventory differs')
    for name, digest in seal['files'].items():
        need(sha(folder / name) == digest, 'Sealed R135 file differs: ' + name)
    need(seal['input_sha256'] == {
        'staging': prior['inputs']['staging_sha256'], 'data_manifest': prior['parent']['input_manifest_sha256'],
        'train_proposals': prior['parent']['train_proposals_sha256'],
        'feature_matrix': protocol['fixed_inputs']['feature_array_sha256_f64_le'],
        'labels': protocol['fixed_inputs']['label_array_sha256_i8']}, 'Sealed R135 inputs differ')
    return seal


def evaluate_dev(args):
    protocol, prior, entries, manifest, _, _, _ = inputs(args)
    need(args.fitted is not None, 'A sealed R135 fit is required')
    sources = source_hashes()
    seal = validate_seal(args.fitted, protocol, prior, sources)
    model, calibration = read(args.fitted / 'model.json'), read(args.fitted / 'calibration.json.gz')
    need(model['protocol_sha256'] == calibration['protocol_sha256'] == PROTOCOL_SHA
         and calibration['schema'] == 'r135-training-calibration-v1', 'R135 fitted artifact protocol differs')
    arrays = rbf.load_support_vectors((args.fitted / 'support-vectors.npz').read_bytes(), model)
    ids = sorted(i for i, e in entries.items() if e['split'] == 'val')
    raw_path = args.evidence / 'evaluation/native-stage-arrays.npz'
    need(sha(raw_path) == prior['inputs']['DEV_raw_arrays_sha256'], 'DEV native arrays differ')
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
    parent_results = adequacy.checked_json(PARENT / 'dev/results.json', protocol['parent_r134']['dev/results.json'],
                                           'R134 DEV results')
    parent_details = adequacy.checked_json(PARENT / 'dev/details.json.gz', protocol['parent_r134']['dev/details.json.gz'],
                                           'R134 DEV details')
    results = {k: policy.evaluate_stages(gold, v) for k, v in stages.items()}
    for new_name, old_name in CONTROL_ARMS.items():
        replay = results[new_name] if new_name in results else policy.evaluate_stages(gold, parent_details[old_name]['images'])
        need(replay == parent_details[old_name]
             and replay['measurement'] == parent_results['measurements'][old_name], 'Frozen R134 control differs: ' + old_name)
        results[new_name] = replay
    started = datetime.now(timezone.utc).isoformat()
    need(seal['sealed_at_utc'] < started, 'SVC was not sealed before DEV scoring')
    write(args.output / 'evaluation-start.json', {
        'schema': 'r135-evaluation-start-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'started_at_utc': started,
        'all_six_R134_controls_replayed_exactly': True})
    scores, rows, timings = score_images(args.data, entries, stages['lower'], model, arrays, ids)
    empty, comparisons, baseline_changes = sorted(i for i in ids if not gold[i]), {}, {}
    for kind in ('admission', 'rejection', 'combined'):
        output = (combined_outputs(stages['baseline'], stages['lower'], scores, calibration['policies']['combined'])
                  if kind == 'combined' else policy.policy_outputs(stages['baseline'], stages['lower'], scores,
                       calibration['policies'][kind]['threshold_logit'], kind))
        results[kind] = policy.evaluate_stages(gold, output)
        comparisons[kind] = adequacy.compare(results['r133_rejection'], results[kind], empty)
        baseline_changes[kind] = adequacy.compare(results['baseline'], results[kind], empty)
    outcome = {(row['image'], row['anchor']): row['category'] + '_extra'
               for row in results['lower']['evaluation']['unmatched']}
    old_detected = policy.detection_ids(results['baseline']['evaluation'])
    for case in results['lower']['evaluation']['cases']:
        if case['detected']:
            outcome[(case['image'], case['anchor'])] = ('recovery' if case['reference_id'] not in old_detected else 'matched')
    for row in rows:
        row['lower_floor_outcome'] = outcome[(row['image'], row['anchor'])]
        row['baseline_output'] = row['anchor'] in stages['baseline'][row['image']]['final_anchor_ids']
        row['policy_outputs'] = {k: row['anchor'] in results[k]['images'][row['image']]['final_anchor_ids']
                                 for k in ('admission', 'rejection', 'combined')}
    need(source_hashes() == sources, 'Sources changed during DEV evaluation')
    write(args.output / 'details.json.gz', results)
    write(args.output / 'scores.json', {'schema': 'r135-proposal-scores-v1', 'score_kind': 'svm_decision_margin',
                                      'model_sha256': sha(args.fitted / 'model.json'), 'rows': rows})
    summary = {
        'schema': 'r135-development-results-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'model_sha256': sha(args.fitted / 'model.json'),
        'source_sha256': sources, 'parent_r134_sha256': protocol['parent_r134'],
        'measurements': {k: v['measurement'] for k, v in results.items()},
        'policies': compact_policies(calibration['policies']), 'score_kind': 'svm_decision_margin',
        'legacy_policy_field': SCORE_NOTE, 'changes': baseline_changes,
        'comparisons_to_r133_rejection': comparisons, 'timings': timings,
        'all_six_R134_controls_replayed_exactly': True,
        'combined_is_separate_integration_check': True,
        'work': {'new_detector_forwards': 0, 'development_detector_forwards': 0, 'verifier_fit_calls': 0,
                 'development_images_scored': len(ids), 'valid_proposals_scored': sum(r['status'] == 'scored' for r in rows),
                 'invalid_roi_abstentions': sum(r['status'] != 'scored' for r in rows)},
        'limits': [protocol['stop_and_scope']['limits'], prior['success']['seed46']],
        'automatic_promotion': False,
        'outputs_sha256': {name: sha(args.output / name) for name in ('details.json.gz', 'scores.json')}}
    write(args.output / 'results.json', summary)
    print(json.dumps({'measurements': {k: v['detection'] for k, v in summary['measurements'].items()},
                     'policies': summary['policies'], 'comparisons_to_r133_rejection': comparisons}, indent=2))


def execute(args):
    policy.fresh_directory(args.output)
    write(args.output / 'run-start.json', {'schema': 'r135-run-start-v1', 'command': args.command,
          'started_at_utc': datetime.now(timezone.utc).isoformat(), 'expected_protocol_sha256': PROTOCOL_SHA})
    try:
        (fit_calibrate if args.command == 'fit-calibrate' else evaluate_dev)(args)
    except Exception as error:
        write(args.output / 'failure.json', {'schema': 'r135-incomplete-run-v1', 'command': args.command,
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
