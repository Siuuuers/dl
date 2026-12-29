#!/usr/bin/env python3
"""Independently reconstruct the R143 residual cohorts and fixed policies.

Only NumPy and the separate R142 independent audit's elementary calculations
are used. No detector, scikit-learn, production helper or R143 runner is imported.
Development replay requires the explicit --development argument and successful
TRAIN calibration. A null policy is never scored on development images.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import audit_head_selector_r142 as independent

require = independent.require
close = independent.close
checked = independent.checked
read = independent.read
sha = independent.sha

ARMS = ('residual_original', 'residual_usefulness')
EXPECTED = {'residual_original': {'0': 101, '1': 14},
            'residual_usefulness': {'0': 107, '1': 14}}
STATUS = {'adequate': 'positive', 'partial_overlap': 'inadequate_overlap',
          'zero_overlap': 'zero_intersection', 'duplicate': 'duplicate_adequate_proposal',
          'ambiguous_ownership': 'multiple_eligible_references',
          'invalid_geometry': 'invalid_geometry'}


def identities(image, measurement):
    return {f'{image}/R{row["gold_index"] + 1:03}' for row in measurement['matches']}


def source_data(args):
    old_protocol_path = args.repo / 'docs/thesis/evidence/head-selector-r142/protocol.json'
    old_protocol = read(checked(old_protocol_path,
        '2b18ee90a130d77da15c5568925e8d7d907eda8903dfdb86ce8513e93e53c32e'))
    old_seal = read(args.r142_fitted / 'sealed-fit.json')
    require(old_seal['protocol_sha256'] == sha(old_protocol_path), 'R142 fit/protocol binding')
    for name, digest in old_seal['files'].items():
        checked(args.r142_fitted / name, digest)
    for name, digest in old_seal['source_sha256'].items():
        checked(args.repo / name, digest)
    receipt_path = checked(args.train_export / 'receipt.json', old_seal['train_export_receipt_sha256'])
    receipt = read(receipt_path)
    require(receipt['status'] == 'complete' and receipt['complete_TRAIN_export']
            and receipt['actual_forward_calls'] == receipt['completed_images'] == 143
            and receipt['model_state_unchanged'] and receipt['optimizer_updates'] == 0
            and not receipt['labels_read'] and receipt['failure'] is None,
            'Frozen original TRAIN export differs')
    for name, digest in receipt['output_sha256'].items():
        checked(args.train_export / name, digest)
    plan = read(args.train_export / 'plan.json')
    require(plan['protocol_sha256'] == sha(old_protocol_path)
            and plan['model_sha256'] == old_protocol['inputs']['candidate_checkpoint_sha256']
            and plan['source_split'] == 'train' and not plan['labels_read'],
            'R142 export checkpoint/source binding')
    require(all(old_seal['source_sha256'].get(k) == v for k, v in plan['source_sha256'].items()),
            'Export source closure differs')
    manifest_path = checked(args.train_data / 'train-manifest.json',
                            old_protocol['inputs']['train_manifest_sha256'])
    require(plan['manifest_sha256'] == sha(manifest_path), 'Manifest/export identity')
    entries = {r['id']: r for r in read(manifest_path)['images']}
    exported = read(args.train_export / 'proposals.json.gz')
    frames = exported['images']
    require(exported['mode'] == 'train' and not exported['reference_labels_used'], 'TRAIN proposal source')
    split = read(args.r142_fitted / 'split.json')
    original = read(checked(args.original_split or args.repo / old_protocol['inputs']['original_split_path'],
                            old_protocol['inputs']['original_split_sha256']))
    require(split['fit'] == sorted(original['fit'] + ['frame_0127'])
            and split['calibration'] == original['calibration'], 'Unchanged whole-photo split', 'split')
    require(len(split['fit']) == 113 and len(split['calibration']) == 30
            and not set(split['fit']) & set(split['calibration'])
            and set(split['fit']) | set(split['calibration']) == set(entries) == set(frames)
            and all(r['split'] == 'train' for r in entries.values()), '143 TRAIN source photographs', 'split')
    gold = {image: independent.parse_labels(checked(args.train_data / 'labels' / row['label_file'], row['label_sha256']))
            for image, row in sorted(entries.items())}
    census_path = args.repo / 'docs/thesis/evidence/head-selector-r142/incremental-admission-census.json'
    census = read(checked(census_path,
        '4be364ef1741de7e3b6f8a2ce4064ba512c5f8517d0206d2ef2005c8dff9f737'))
    require(census['work']['helper_fits'] == census['work']['detector_forwards'] == 0
            and not census['work']['development_images_or_labels_read'], 'TRAIN-only census provenance')
    bindings = {'train_manifest': manifest_path, 'train_export': args.train_export / 'proposals.json.gz',
                'train_export_receipt': receipt_path, 'fit_split': args.r142_fitted / 'split.json',
                'original_fit_examples': args.r142_fitted / 'fit-examples.json.gz',
                'sealed_fit': args.r142_fitted / 'sealed-fit.json'}
    for key, path in bindings.items():
        checked(path, census['input_sha256'][key])
    return old_protocol, frames, gold, split, census


def derive_cohorts(frames, gold, split, census):
    recorded = {(r['image'], r['prediction_id']): r for r in census['proposals']}
    cohorts, all_rows, feature_cache = {arm: [] for arm in ARMS}, [], {}
    for image, frame in sorted(frames.items()):
        partition = 'fit' if image in split['fit'] else 'calibration'
        primary, alternate = frame['one2one'], frame['one2many']
        require(len(primary['predictions']) == len(primary['final_anchor_ids'])
                and len(alternate['predictions']) == len(alternate['final_anchor_ids']), 'Proposal identity lengths')
        require(all(p['confidence'] > .25 and p['class_id'] == 0
                    for p in primary['predictions'] + alternate['predictions']), 'Accepted proposal score/class contract')
        targets = independent.targets(alternate['predictions'], gold[image], alternate['final_anchor_ids'])
        baseline = independent.match(gold[image], primary['predictions'])
        before = identities(image, baseline)
        values, supports = independent.frame_features(frame)
        feature_cache[image] = (values, supports)
        for index, (proposal, anchor) in enumerate(zip(alternate['predictions'], alternate['final_anchor_ids'])):
            if not independent.valid_box(proposal):
                continue
            primary_iou = max((independent.overlap(proposal['bbox_xyxy'], p['bbox_xyxy'])
                               for p in primary['predictions'] if independent.valid_box(p)), default=0.)
            if primary_iou > .5:
                continue
            after = independent.match(gold[image], primary['predictions'] + [proposal])
            after_ids = identities(image, after)
            gained, lost = sorted(after_ids - before), sorted(before - after_ids)
            delta_tp, delta_fp = after['tp'] - baseline['tp'], after['fp'] - baseline['fp']
            useful = int(delta_tp >= 1 and not lost and delta_fp <= 0)
            require(delta_fp == 1 - delta_tp and delta_tp in (0, 1) and not lost,
                    'Pure insertion count/identity contract', 'counterfactual')
            owner_count = len(targets[index]['eligible'])
            original_label = targets[index]['label'] if partition == 'fit' else None
            row = {'image': image, 'partition': partition, 'anchor': int(anchor),
                   'prediction_id': f'one2many/A{anchor}', 'proposal_index': index,
                   'original_label': original_label, 'utility_label': useful,
                   'owner_count': owner_count, 'delta_tp': delta_tp, 'delta_fp': delta_fp,
                   'gained': gained, 'lost': lost, 'primary_maximum_iou': primary_iou,
                   'original_category': STATUS[targets[index]['category']] if partition == 'fit' else None,
                   'features': values[index], 'support_anchor': supports[index]}
            all_rows.append(row)
            old = recorded[(image, row['prediction_id'])]
            require(old['partition'] == partition and old['alternate_index'] == index
                    and old['original_r142_fit_label'] == original_label
                    and old['original_r142_fit_category'] == row['original_category']
                    and old['proposed_incremental_usefulness_label'] == useful
                    and old['delta_tp'] == delta_tp and old['delta_fp'] == delta_fp
                    and old['gained_reference_ids'] == gained and old['lost_reference_ids'] == lost
                    and len(old['eligible_reference_ids']) == owner_count,
                    'Independent isolated labels differ from R142 census', 'counterfactual')
            close(primary_iou, old['primary_maximum_iou'], 'Independent primary conflict overlap', group='counterfactual_iou')
            close(targets[index]['maximum_iou'], old['maximum_reference_iou'], 'Independent reference overlap', group='counterfactual_iou')
            if partition != 'fit':
                continue
            if original_label is not None:
                require(original_label == useful, 'Original residual label changed unexpectedly', 'cohort')
                cohorts['residual_original'].append({**row, 'label': original_label})
            if owner_count <= 1:
                cohorts['residual_usefulness'].append({**row, 'label': useful})
    require(len(all_rows) == len(recorded) == 134, 'Complete isolated-addition census', 'cohort')
    for arm, rows in cohorts.items():
        counts = dict(Counter(str(r['label']) for r in rows))
        require(counts == EXPECTED[arm], arm + ': expected label counts', 'cohort')
        require(len({r['image'] for r in rows}) == 62
                and len({r['image'] for r in rows if r['label']}) == 10,
                arm + ': effective photograph support', 'cohort')
    excluded = [r for r in all_rows if r['partition'] == 'fit' and r['owner_count'] > 1]
    require([(r['image'], r['anchor']) for r in excluded] == [('new_000006', 14854)],
            'Ambiguous fitting proposal exclusion', 'cohort')
    a_keys = {(r['image'], r['anchor']) for r in cohorts[ARMS[0]]}
    extra = [r for r in cohorts[ARMS[1]] if (r['image'], r['anchor']) not in a_keys]
    require(len(extra) == 6 and all(r['label'] == 0 and r['original_category'] == 'duplicate_adequate_proposal'
                                   for r in extra), 'Six added negative examples only', 'cohort')
    summary = {'isolated_additions': len(all_rows), 'eligible_fit': sum(r['partition'] == 'fit' for r in all_rows),
        'eligible_calibration': sum(r['partition'] == 'calibration' for r in all_rows),
        'arms': {arm: {'examples': len(rows), 'class_counts': dict(Counter(str(r['label']) for r in rows)),
                      'contributing_photographs': len({r['image'] for r in rows}),
                      'positive_photographs': len({r['image'] for r in rows if r['label']})}
                 for arm, rows in cohorts.items()},
        'extension_negative_ids': [r['image'] + '/' + r['prediction_id'] for r in extra],
        'excluded_ambiguous_ids': [r['image'] + '/' + r['prediction_id'] for r in excluded]}
    return cohorts, all_rows, summary


def check_model(path, examples, expected, parameters):
    model = read(path)
    lookup = {(r['image'], r['anchor']): r for r in expected}
    require(len(examples) == len(lookup) and len({(r['image'], r['anchor']) for r in examples}) == len(examples),
            'Unique fit row identity set', 'model')
    require(set(lookup) == {(r['image'], r['anchor']) for r in examples}, 'Exact independently derived fit cohort', 'model')
    for row in examples:
        own = lookup[(row['image'], row['anchor'])]
        require(row['label'] == own['label'] and row['proposal_index'] == own['proposal_index']
                and row['support_anchor'] == own['support_anchor'], 'Fit target/feature support identity', 'model')
        for a, b in zip(own['features'], row['features']):
            close(a, b, 'Independent fit feature', group='feature_error')
    matrix = np.asarray([r['features'] for r in examples], dtype='<f8')
    target = np.asarray([r['label'] for r in examples], dtype=np.int8)
    require(matrix.shape == (len(examples), 8), 'Eight-feature fitting matrix', 'model')
    require(hashlib.sha256(matrix.tobytes()).hexdigest() == model['feature_array_sha256_f64_le']
            and hashlib.sha256(target.tobytes()).hexdigest() == model['label_array_sha256_i8'],
            'Exact fitted feature and target bytes', 'model')
    require(model['class_counts'] == dict(Counter(str(int(v)) for v in target))
            and model['fit_rows'] == len(examples) and model['classes'] == [0, 1]
            and model['schema'] == 'head-selector-r142-v1' and model['converged']
            and max(model['iterations']) < 2000, 'Fitted model counts and convergence', 'model')
    for key, value in parameters.items():
        require(model['fit_spec'][key] == value, 'Unchanged fit parameter ' + key, 'model')
    for axis in range(8):
        column = matrix[:, axis].tolist()
        mean = math.fsum(column) / len(column)
        scale = math.sqrt(math.fsum((v - mean) ** 2 for v in column) / len(column)) or 1.
        close(mean, model['mean'][axis], 'Fit-only standardization mean', group='normalizer_error')
        close(scale, model['scale'][axis], 'Fit-only standardization scale', group='normalizer_error')
    z = (matrix - np.asarray(model['mean'])) / np.asarray(model['scale'])
    augmented = np.column_stack([z, np.ones(len(z))])
    coefficients = np.r_[np.asarray(model['coef']), model['intercept']]
    logits = augmented @ coefficients
    probabilities = np.exp(-np.logaddexp(0., -logits))
    counts = Counter(int(v) for v in target)
    weights = np.asarray([len(target) / (2 * counts[int(v)]) for v in target])
    gradient = coefficients + float(parameters['C']) * augmented.T @ (weights * (probabilities - target))
    objective = .5 * float(coefficients @ coefficients) + float(parameters['C']) * float(
        np.sum(weights * (np.logaddexp(0., logits) - target * logits)))
    return model, {'examples': len(examples), 'class_counts': model['class_counts'], 'iterations': model['iterations'],
        'l2_logistic_objective': objective, 'stationarity_gradient_linf': float(np.max(np.abs(gradient))),
        'stationarity_scope': 'Descriptive numerical check of the serialized balanced L2 solution, including the penalized intercept at intercept_scaling=1. No optimization or refit.'}


def check_calibration(directory, frames, gold, model):
    scores = independent.check_score_rows(frames, read(directory / 'calibration-scores.json.gz')['rows'], model, 'Calibration')
    calibration = read(directory / 'calibration.json.gz')
    baseline_output, alternate_output = independent.as_head(frames, 'one2one'), independent.as_head(frames, 'one2many')
    baseline, alternate = independent.measure(gold, baseline_output), independent.measure(gold, alternate_output)
    for name, actual, outputs in (('baseline', baseline, baseline_output), ('alternate', alternate, alternate_output)):
        independent.check_measurement(actual, calibration[name]['measurement'], 'Calibration ' + name)
        independent.check_details(actual, calibration[name]['evaluation'], outputs, 'Calibration ' + name)
    thresholds = {scores[image][i] for image, frame in frames.items()
                  for i, proposal in enumerate(frame['one2many']['predictions'])
                  if independent.valid_box(proposal) and scores[image][i] is not None
                  and not any(independent.valid_box(p) and independent.overlap(proposal['bbox_xyxy'], p['bbox_xyxy']) > .5
                              for p in frame['one2one']['predictions'])}
    require(len(thresholds) == calibration['candidate_thresholds'] == 12
            and sorted(thresholds, reverse=True) == [r['threshold_logit'] for r in calibration['trials']],
            'Complete twelve-threshold TRAIN calibration grid', 'calibration')
    selected_threshold, best_key, trials = None, None, []
    for trial in calibration['trials']:
        outputs = independent.policy_outputs(frames, scores, trial['threshold_logit'])
        outcome = independent.measure(gold, outputs)
        independent.check_measurement(outcome, trial['measurement'], 'Calibration threshold')
        gained, lost = independent.check_changes(baseline, outcome, trial['changes'], 'Calibration threshold')
        eligible = bool(gained) and not lost and outcome['totals']['fp'] <= baseline['totals']['fp']
        additions = sum(len(row['added_indices']) for row in outputs.values())
        require(eligible == trial['eligible'] and additions == trial['added_outputs'], 'Calibration admissibility and count', 'calibration')
        key = (len(gained), -outcome['totals']['fp'], trial['threshold_logit'])
        if eligible and (best_key is None or key > best_key):
            selected_threshold, best_key = trial['threshold_logit'], key
        trials.append({'threshold_logit': trial['threshold_logit'], 'added_outputs': additions,
                       'tp': outcome['totals']['tp'], 'fn': outcome['totals']['fn'], 'fp': outcome['totals']['fp'],
                       'gained': gained, 'lost': lost, 'eligible': eligible})
    policy = read(directory / 'policy.json')
    require(selected_threshold == calibration['threshold_logit'] == policy['threshold_logit'],
            'Calibration threshold selected without retuning', 'calibration')
    require(policy['status'] == calibration['status'] == ('selected' if selected_threshold is not None else 'abstain_keep_primary'),
            'Policy calibration status', 'calibration')
    checked(directory / 'model.json', policy['model_sha256'])
    checked(directory / 'calibration.json.gz', policy['calibration_sha256'])
    outputs = independent.policy_outputs(frames, scores, selected_threshold)
    selected = independent.measure(gold, outputs)
    independent.check_output_records(outputs, calibration['selected_outputs'], 'Fixed calibration policy')
    independent.check_measurement(selected, calibration['selected']['measurement'], 'Fixed calibration policy')
    independent.check_details(selected, calibration['selected']['evaluation'], outputs, 'Fixed calibration policy')
    independent.check_changes(baseline, selected, calibration['changes'], 'Fixed calibration policy')
    independent.check_opportunities(frames, gold, baseline, calibration['opportunity_audit'], 'Calibration')
    return policy, {'baseline': dict(baseline['totals']), 'selected': dict(selected['totals']),
                   'status': policy['status'], 'threshold_logit': selected_threshold, 'trials': trials,
                   'gained': sorted(selected['detected'] - baseline['detected']),
                   'lost': sorted(baseline['detected'] - selected['detected'])}


def check_cohort_artifact(args, rows, frames):
    artifact = read(args.fitted / 'cohort.json.gz')
    own = {(r['image'], r['anchor']): r for r in rows}
    published = {(r['image'], r['anchor']): r for r in artifact['proposals']}
    require(len(published) == len(artifact['proposals']) == len(own)
            and set(published) == set(own), 'Published cohort candidate identities', 'cohort')
    for key, expected in own.items():
        row = published[key]
        labels = {'residual_original': expected['original_label'],
                  'residual_usefulness': expected['utility_label']
                  if expected['partition'] == 'fit' and expected['owner_count'] <= 1 else None}
        require(row['arm_labels'] == labels and row['alternate_index'] == expected['proposal_index']
                and row['delta_tp'] == expected['delta_tp'] and row['delta_fp'] == expected['delta_fp']
                and row['gained_reference_ids'] == expected['gained']
                and row['lost_reference_ids'] == expected['lost']
                and row['support_anchor'] == expected['support_anchor'], 'Published isolated target/features', 'cohort')
        for a, b in zip(row['features'], expected['features']):
            close(a, b, 'Published cohort feature', group='feature_error')
    ledger = {(r['image'], r['anchor']): r for r in artifact['eligibility_ledger']}
    require(len(ledger) == len(artifact['eligibility_ledger']) == sum(len(f['one2many']['predictions']) for f in frames.values()),
            'Full alternate-pool eligibility ledger', 'cohort')
    for image, frame in frames.items():
        for index, (proposal, anchor) in enumerate(zip(frame['one2many']['predictions'], frame['one2many']['final_anchor_ids'])):
            key = (image, anchor)
            expected = 'invalid_geometry' if not independent.valid_box(proposal) else 'residual_candidate' if key in own else 'primary_conflict'
            require(ledger[key]['alternate_index'] == index and ledger[key]['eligibility'] == expected,
                    'Eligibility ledger classification', 'cohort')
    require(artifact['census_rows_recomputed'] == 134 and artifact['original_labels_unchanged'] == 115
            and not artifact['reference_aware_targets_are_runtime_features'], 'Cohort source interpretation', 'cohort')


def audit_fit(args, old_protocol, cohorts, rows, frames, gold, split):
    implementation = read(args.implementation)
    require(implementation['protocol_sha256'] == sha(args.protocol), 'R143 prospective protocol binding')
    for relative, digest in implementation['source_sha256'].items():
        checked(args.repo / relative, digest)
    seal = read(args.fitted / 'sealed-fit.json')
    require(seal['protocol_sha256'] == sha(args.protocol)
            and seal['implementation_sha256'] == sha(args.implementation)
            and seal['source_sha256'] == implementation['source_sha256'], 'Fixed R143 source/model seal')
    require(seal['work']['actual_helper_fit_calls'] == seal['work']['completed_helper_fits'] == 2
            and not seal['development_helper_evaluation_started']
            and not seal['work']['development_features_or_labels_read'],
            'Exactly two helper fits before development')
    for relative, digest in seal['files'].items():
        checked(args.fitted / relative, digest)
    current_split = read(args.fitted / 'split.json')
    require(current_split['fit'] == split['fit'] and current_split['calibration'] == split['calibration'],
            'R143 retains previous whole-photo split', 'split')
    check_cohort_artifact(args, rows, frames)
    calibration_frames = {i: frames[i] for i in split['calibration']}
    calibration_gold = {i: gold[i] for i in split['calibration']}
    output, models, policies = {}, {}, {}
    for arm in ARMS:
        directory = args.fitted / arm
        example_file = read(directory / 'fit-examples.json.gz')
        checked(args.fitted / 'cohort.json.gz', example_file['cohort_sha256'])
        examples = example_file['examples']
        model, numerical = check_model(directory / 'model.json', examples, cohorts[arm], old_protocol['fit']['parameters'])
        policy, calibration = check_calibration(directory, calibration_frames, calibration_gold, model)
        models[arm], policies[arm] = model, policy
        output[arm] = {'fitting': numerical, 'calibration': calibration}
    eligible = [arm for arm in ARMS if policies[arm]['status'] == 'selected']
    require(eligible == seal['eligible_for_development'], 'Development gate follows calibration', 'calibration')
    return models, policies, output


def audit_development(args, old_protocol, models, policies):
    result = read(args.development / 'results.json')
    seal = read(args.fitted / 'sealed-fit.json')
    require(result['sealed_fit_sha256'] == sha(args.fitted / 'sealed-fit.json')
            and result['protocol_sha256'] == sha(args.protocol)
            and result['implementation_sha256'] == sha(args.implementation)
            and result['source_sha256'] == seal['source_sha256'], 'Development sealed source binding')
    for name, digest in result['output_sha256'].items():
        checked(args.development / name, digest)
    start = read(args.development / 'evaluation-start.json')
    require(datetime.fromisoformat(start['started_at_utc']) > datetime.fromisoformat(seal['sealed_at_utc']),
            'Both fitted policies sealed before development', 'chronology')
    eligible = [arm for arm in ARMS if policies[arm]['status'] == 'selected']
    require(start['eligible_arms'] == eligible and set(result['arms']) == set(ARMS), 'Only qualifying arms evaluated', 'development_gate')
    require(result['work']['detector_forwards'] == result['work']['detector_updates'] == result['work']['helper_fit_calls'] == 0
            and not result['cross_arm_development_selection'] and not result['automatic_application_promotion'],
            'Fixed development execution budget and interpretation', 'development_gate')
    for arm in ARMS:
        require(result['arms'][arm]['policy'] == policies[arm], 'Sealed arm policy preserved', 'development_gate')
        if arm not in eligible:
            require(result['arms'][arm]['status'] == 'skipped_calibration_abstention'
                    and not result['arms'][arm]['new_development_measurement']
                    and result['work']['development_images_scored_by_arm'][arm] == 0
                    and not (args.development / arm).exists(), 'Abstaining arm has no DEV scores or measurements', 'development_gate')
    if not eligible:
        require(result['status'] == 'skipped_all_arms_abstained'
                and not result['work']['development_arrays_or_labels_read']
                and not (args.development / 'comparators.json.gz').exists(), 'All-abstention stop before DEV read', 'development_gate')
        return {'status': result['status'], 'development_arrays_or_labels_read': False,
                'scored_arms': [], 'new_recognition_measurement': False}
    require(args.native is not None, 'Independent native replay requires --native')
    staging = read(checked(args.native / 'staging.json', old_protocol['inputs']['native_staging_sha256']))
    source = read(checked(args.native / 'evaluation/details.json.gz', old_protocol['inputs']['development_details_sha256']))
    native_path = checked(args.native / 'evaluation/native-stage-arrays.npz', old_protocol['inputs']['development_arrays_sha256'])
    frames = {}
    with np.load(native_path, allow_pickle=False) as arrays:
        for image in sorted(source['predictions']['candidate']['one2one']):
            frame = {head: {'predictions': source['predictions']['candidate'][head][image],
                            'final_anchor_ids': source['final_anchor_ids']['candidate'][head][image]}
                     for head in ('one2one', 'one2many')}
            prefix = 'candidate/one2one/' + image
            pool = independent.inverse_rows(arrays[prefix + '/stage_input'][0])
            anchors = arrays[prefix + '/pool_anchor_ids'].tolist()
            valid = [i for i, proposal in enumerate(pool) if independent.valid_box(proposal)]
            frame['primary_pool_predictions'] = [pool[i] for i in valid]
            frame['primary_pool_anchor_ids'] = [anchors[i] for i in valid]
            frames[image] = frame
    require(len(frames) == 20 and result['work']['development_arrays_or_labels_read'], 'Fixed DEV frame inventory', 'split')
    gold, baseline = {}, {}
    comparators = read(args.development / 'comparators.json.gz')
    for reference in ('r116', 'r111'):
        spec = staging['references'][reference]
        checked(args.native / 'source' / spec['manifest_path'], spec['manifest_sha256'])
        gold[reference] = {image: independent.parse_labels(checked(args.native / 'source' / row['path'], row['sha256']))
                           for image, row in sorted(spec['labels'].items())}
        require(set(gold[reference]) == set(frames) and sum(map(len, gold[reference].values())) == 666,
                'Fixed 666-front development reference', 'split')
        baseline[reference] = {}
        for head in ('one2one', 'one2many'):
            outputs = independent.as_head(frames, head)
            measured = independent.measure(gold[reference], outputs)
            independent.check_measurement(measured, comparators[reference][head]['measurement'], reference + '/' + head)
            independent.check_details(measured, comparators[reference][head]['evaluation'], outputs, reference + '/' + head)
            baseline[reference][head] = measured
    summary = {}
    for arm in eligible:
        directory = args.development / arm
        measured_result = read(directory / 'results.json')
        require(measured_result == result['arms'][arm]
                and measured_result['status'] == 'evaluated_once'
                and measured_result['model_sha256'] == sha(args.fitted / arm / 'model.json')
                and measured_result['policy_sha256'] == sha(args.fitted / arm / 'policy.json')
                and result['work']['development_images_scored_by_arm'][arm] == 20,
                'Evaluated arm fixed model/policy binding', 'development_gate')
        for name, digest in measured_result['output_sha256'].items():
            checked(directory / name, digest)
        scores = independent.check_score_rows(frames, read(directory / 'scores.json.gz')['rows'], models[arm], arm + ' DEV')
        outputs = independent.policy_outputs(frames, scores, policies[arm]['threshold_logit'])
        independent.check_output_records(outputs, read(directory / 'predictions.json.gz')['images'], arm + ' DEV')
        details = read(directory / 'details.json.gz')
        reference_results = {}
        for reference in ('r116', 'r111'):
            measured = independent.measure(gold[reference], outputs)
            independent.check_measurement(measured, measured_result['measurements'][reference], arm + '/' + reference)
            independent.check_measurement(measured, details[reference]['measurement'], arm + '/' + reference + '/details')
            independent.check_details(measured, details[reference]['evaluation'], outputs, arm + '/' + reference)
            gained, lost = independent.check_changes(baseline[reference]['one2one'], measured,
                measured_result['changes'][reference], arm + '/' + reference)
            reference_results[reference] = {'totals': dict(measured['totals']), 'gained': gained, 'lost': lost,
                'new_extra_ids': [list(v) for v in sorted(measured['extra_ids'] - baseline[reference]['one2one']['extra_ids'])]}
        additions = sum(len(v['added_indices']) for v in outputs.values())
        require(additions == measured_result['added_outputs'] and measured_result['all_primary_prefixes_preserved'],
                'Actual development additions and protected primary records', 'policy')
        summary[arm] = {'reference_results': reference_results, 'added_outputs': additions,
                        'all_output_records_reproduced': True}
    return {'status': 'independently_replayed', 'development_arrays_or_labels_read': True,
            'scored_arms': eligible, 'arms': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--train-export', type=Path, required=True)
    parser.add_argument('--r142-fitted', type=Path, required=True)
    parser.add_argument('--original-split', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--implementation', type=Path)
    parser.add_argument('--fitted', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--development', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Preserve prior audit output')
    require(args.fitted is None or (args.protocol is not None and args.implementation is not None),
            'Fit auditing requires prospective protocol and implementation seal')
    require(args.development is None or args.fitted is not None, 'Development audit requires a sealed fit')
    old_protocol, frames, gold, split, census = source_data(args)
    cohorts, rows, summary = derive_cohorts(frames, gold, split, census)
    fitted, development = None, None
    if args.fitted is not None:
        models, policies, fitted = audit_fit(args, old_protocol, cohorts, rows, frames, gold, split)
        if args.development is not None:
            development = audit_development(args, old_protocol, models, policies)
    result = {'schema': 'r143-independent-train-audit-v1', 'status': 'passed',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_sha256': sha(Path(__file__)),
        'independent_primitives_sha256': sha(Path(independent.__file__)),
        'work': {'detector_forwards': 0, 'helper_fits': 0,
                 'development_images_or_labels_read': bool(development and development['development_arrays_or_labels_read'])},
        'inputs': {'r142_sealed_fit_sha256': sha(args.r142_fitted / 'sealed-fit.json'),
                   'train_export_sha256': sha(args.train_export / 'proposals.json.gz'),
                   'r143_protocol_sha256': sha(args.protocol) if args.protocol else None,
                   'r143_implementation_sha256': sha(args.implementation) if args.implementation else None,
                   'r143_sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json') if args.fitted else None},
        'cohort': summary, 'fitted': fitted, 'development': development,
        'checks': dict(independent.CHECKS), 'total_assertions': sum(independent.CHECKS.values()),
        'maximum_numerical_differences': dict(independent.MAXIMA),
        'limits': ['No classifier is refitted or reoptimized.',
                   'Reference-aware isolated utility is TRAIN supervision, not an inference feature.',
                   'The independent computation verifies implementation, not unseen-recording recognition.',
                   'All calibration photographs trained the frozen detector.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'cohort': summary, 'fitted': fitted,
                      'assertions': result['total_assertions']}, indent=2))


if __name__ == '__main__':
    main()
