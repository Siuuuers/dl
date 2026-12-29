#!/usr/bin/env python3
"""Two frozen R143 residual-cohort fits, TRAIN calibration, and gated DEV replay.

The eight features, estimator recipe and runtime admission policy are inherited
unchanged from R142. A restricts the original full-pool fitting labels to the
residual proposals. B extends those examples with unambiguous proposals labeled
by their isolated incremental usefulness. No detector is imported or executed.
An arm that abstains on calibration never scores development proposals.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import platform
import traceback

import numpy as np
import run_head_selector_r142 as previous

helper = previous.helper
need, read, write, checked, sha, now = (
    previous.need, previous.read, previous.write, previous.checked, previous.sha, previous.now)
ROOT = Path(__file__).resolve().parents[1]
ARMS = ('residual_original', 'residual_usefulness')
PRIMARY_ARM = 'residual_usefulness'
EXPECTED_COUNTS = {'residual_original': {'0': 101, '1': 14},
                   'residual_usefulness': {'0': 107, '1': 14}}
INPUT_KEYS = ('r142_protocol_sha256', 'train_manifest_sha256',
              'train_export_receipt_sha256', 'train_proposals_sha256',
              'r142_sealed_fit_sha256', 'incremental_census_sha256')


def source_hashes():
    # The only local import above is the R142 runner. Its recursive source seal
    # includes all transitive helpers and the historical exporter/stager.
    result = previous.source_hashes()
    result['scripts/' + Path(__file__).name] = sha(__file__)
    return dict(sorted(result.items()))


def protocols(path):
    protocol = read(path)
    need(all(isinstance(protocol.get('inputs', {}).get(k), str)
             and len(protocol['inputs'][k]) == 64 for k in INPUT_KEYS),
         'R143 protocol lacks the required authenticated inputs')
    need(protocol['inputs']['r142_protocol_sha256'] == previous.PROTOCOL_SHA,
         'R143 must inherit the fixed R142 feature, fitting and native contracts')
    old = read(checked(previous.PROTOCOL, previous.PROTOCOL_SHA))
    need(protocol['inputs']['train_manifest_sha256'] == old['inputs']['train_manifest_sha256'],
         'TRAIN inventory differs from R142')
    return protocol, old


def authenticate_implementation(args):
    protocol, old = protocols(args.protocol)
    seal = read(args.implementation)
    need(seal['protocol_sha256'] == sha(args.protocol)
         and seal['source_sha256'] == source_hashes()
         and seal['planned_helper_fit_calls'] == 2,
         'R143 implementation or protocol differs from the pre-fit seal')
    return protocol, old


def make_implementation(args):
    protocols(args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, {'schema': 'r143-pre-fit-source-seal-v1', 'created_at_utc': now(),
        'protocol_sha256': sha(args.protocol), 'source_sha256': source_hashes(),
        'planned_helper_fit_calls': 2, 'actual_helper_fit_calls_at_seal': 0,
        'development_helper_evaluations_at_seal': 0})
    print(json.dumps({'implementation_sha256': sha(args.output),
                      'source_files': len(source_hashes())}))


def count_record(measurement):
    d = measurement['detection']
    return {'tp': d['tp'], 'fn': d['fn'], 'fp': d['fp'],
            'duplicates': d['duplicate_fp'], 'other': d['other_fp']}


def label_frame(image, frame, references, partition):
    """Derive residual targets from this TRAIN photograph, without fitting.

    Original representatives are selected on the complete alternate pool before
    applying the primary-conflict filter. Reference ownership is supervision,
    never a runtime admission condition.
    """
    need(partition in ('fit', 'calibration'), 'Unexpected helper partition')
    primary, alternate = frame['one2one'], frame['one2many']
    original = helper.select_training_examples(alternate['predictions'], references,
        alternate['final_anchor_ids']) if partition == 'fit' else None
    original_rows = {r['proposal_index']: r for r in original['ledger']} if original else {}
    features = previous.frame_features(frame)
    baseline_output = previous.head_outputs({image: frame}, 'one2one')
    before = previous.measured({image: references}, baseline_output)
    primary_boxes = [p['bbox_xyxy'] for p in primary['predictions'] if previous.positive_box(p)]
    eligible_rows, ledger = [], []
    for index, (proposal, anchor) in enumerate(zip(alternate['predictions'], alternate['final_anchor_ids'])):
        entry = {'image': image, 'partition': partition, 'anchor': anchor,
                 'alternate_index': index, 'prediction_id': f'one2many/A{anchor}'}
        if not previous.positive_box(proposal):
            ledger.append({**entry, 'eligibility': 'invalid_geometry'})
            continue
        primary_iou = max((helper.box_iou(proposal['bbox_xyxy'], b) for b in primary_boxes), default=0.)
        if primary_iou > .5:
            ledger.append({**entry, 'eligibility': 'primary_conflict', 'primary_maximum_iou': primary_iou})
            continue
        appended = {image: {'predictions': primary['predictions'] + [proposal],
            'final_prediction_ids': baseline_output[image]['final_prediction_ids'] + [entry['prediction_id']]}}
        after = previous.measured({image: references}, appended)
        delta = previous.comparison(before, after)
        old_counts, new_counts = count_record(before['measurement']), count_record(after['measurement'])
        delta_tp, delta_fp = new_counts['tp'] - old_counts['tp'], new_counts['fp'] - old_counts['fp']
        need(delta_fp == 1 - delta_tp and delta_tp == len(delta['gained']) - len(delta['lost']),
             'Isolated-addition count identity failed')
        need(delta_tp in (0, 1) and not delta['lost'], 'Append-only matching contract failed')
        ious = [helper.box_iou(proposal['bbox_xyxy'], r['bbox_xyxy']) for r in references]
        owners = [f'{image}/R{gi + 1:03}' for gi, iou in enumerate(ious) if iou >= .5]
        maximum_iou = max(ious, default=0.)
        added_reference = next((r['reference_id'] for r in after['evaluation']['cases']
            if r['detected'] and r['anchor'] == entry['prediction_id']), None)
        useful = int(delta_tp >= 1 and not delta['lost'] and delta_fp <= 0)
        category = ('incremental_recovery' if useful else 'inadequate_localization' if maximum_iou < .5
                    else 'redundant_match_reassignment' if added_reference is not None
                    else 'adequate_but_unmatched_duplicate')
        old = original_rows.get(index)
        row = {**entry, 'detector_confidence': proposal['confidence'],
            'primary_maximum_iou': primary_iou, 'maximum_reference_iou': maximum_iou,
            'eligible_reference_ids': owners,
            'adequate_owner': 'none' if not owners else 'unique' if len(owners) == 1 else 'multiple',
            'reference_overlap_category': 'zero_intersection' if maximum_iou == 0 else
                'positive_below_matching_threshold' if maximum_iou < .5 else 'adequate_overlap',
            'before': old_counts, 'after': new_counts, 'delta_tp': delta_tp, 'delta_fp': delta_fp,
            'gained_reference_ids': delta['gained'], 'lost_reference_ids': delta['lost'],
            'matched_reference_for_added_proposal': added_reference,
            'matching_reassignments': delta['matching_reassignments'],
            'proposed_incremental_usefulness_label': useful, 'category': category,
            'original_r142_fit_label': old['label'] if old else None,
            'original_r142_fit_category': old['status'] if old else None,
            'original_r142_used_for_fit': bool(old is not None and old['label'] is not None),
            'features': features[index]['values'], 'support_anchor': features[index]['support_anchor'],
            'arm_labels': {'residual_original': old['label'] if old else None,
                           'residual_usefulness': useful if partition == 'fit' and len(owners) <= 1 else None}}
        eligible_rows.append(row)
        ledger.append({**entry, 'eligibility': 'residual_candidate',
            'primary_maximum_iou': primary_iou, 'arm_labels': row['arm_labels']})
    return eligible_rows, ledger, original


def compare_census(rows, census):
    existing = {(r['image'], r['prediction_id']): r for r in census['proposals']}
    actual = {(r['image'], r['prediction_id']): r for r in rows}
    need(len(existing) == len(census['proposals']) == len(rows) == 134 and set(existing) == set(actual),
         'Residual candidate identities differ from the authenticated TRAIN census')
    numeric = {'detector_confidence', 'primary_maximum_iou', 'maximum_reference_iou'}
    for identity, expected in existing.items():
        for key, value in expected.items():
            observed = actual[identity][key]
            need(abs(observed - value) <= 1e-12 if key in numeric else observed == value,
                 'Derived TRAIN census differs: ' + '/'.join(identity) + ' ' + key)


def example_rows(rows, arm):
    return [{'image': r['image'], 'proposal_index': r['alternate_index'], 'anchor': r['anchor'],
             'prediction_id': r['prediction_id'], 'label': r['arm_labels'][arm],
             'features': r['features'], 'support_anchor': r['support_anchor'],
             'original_r142_fit_label': r['original_r142_fit_label'],
             'original_r142_fit_category': r['original_r142_fit_category'],
             'incremental_category': r['category'], 'eligible_reference_ids': r['eligible_reference_ids'],
             'gained_reference_ids': r['gained_reference_ids']}
            for r in sorted(rows, key=lambda r: (r['image'], r['anchor']))
            if r['partition'] == 'fit' and r['arm_labels'][arm] is not None]


def qualify_cohorts(rows):
    examples = {arm: example_rows(rows, arm) for arm in ARMS}
    by_id = {arm: {(r['image'], r['anchor']): r for r in values} for arm, values in examples.items()}
    for arm in ARMS:
        need(dict(Counter(str(r['label']) for r in examples[arm])) == EXPECTED_COUNTS[arm],
             'Predeclared residual class counts differ for ' + arm)
        need(len({r['image'] for r in examples[arm]}) == 62
             and len({r['image'] for r in examples[arm] if r['label'] == 1}) == 10,
             'Contributing photograph counts differ for ' + arm)
    a, b = by_id[ARMS[0]], by_id[ARMS[1]]
    need(set(a) < set(b) and all(a[k]['label'] == b[k]['label'] for k in a),
         'The 115 inherited labels must be unchanged')
    extension = [b[k] for k in sorted(set(b) - set(a))]
    need(len(extension) == 6 and all(r['label'] == 0 and len(r['eligible_reference_ids']) == 1
         and r['original_r142_fit_label'] is None
         and r['original_r142_fit_category'] == 'duplicate_adequate_proposal' for r in extension),
         'B must add exactly six unambiguous non-useful adequate duplicates')
    ambiguous = [r for r in rows if r['partition'] == 'fit' and r['adequate_owner'] == 'multiple']
    need([(r['image'], r['anchor']) for r in ambiguous] == [('new_000006', 14854)]
         and all(all(v is None for v in r['arm_labels'].values()) for r in ambiguous),
         'The ownership-ambiguous proposal must remain excluded from both fits')
    return examples, extension


def load_train(args, protocol, old_protocol):
    inherited_sources = previous.source_hashes()
    seal = read(checked(args.r142_fitted / 'sealed-fit.json', protocol['inputs']['r142_sealed_fit_sha256']))
    need(seal['protocol_sha256'] == previous.PROTOCOL_SHA and seal['source_sha256'] == inherited_sources
         and seal['actual_helper_fit_calls'] == 1, 'R142 fitted comparator binding differs')
    for name, expected in seal['files'].items():
        checked(args.r142_fitted / name, expected)
    manifest_path = checked(args.train_data / 'train-manifest.json', protocol['inputs']['train_manifest_sha256'])
    need(sha(manifest_path) == seal['train_manifest_sha256'], 'R142 manifest binding differs')
    entries = {r['id']: r for r in read(manifest_path)['images']}
    split = read(args.r142_fitted / 'split.json')
    need(len(entries) == 143 and all(r['split'] == 'train' for r in entries.values())
         and len(split['fit']) == len(set(split['fit'])) == 113
         and len(split['calibration']) == len(set(split['calibration'])) == 30
         and not set(split['fit']) & set(split['calibration'])
         and set(split['fit']) | set(split['calibration']) == set(entries), 'Whole-photo TRAIN partition differs')
    receipt_path = checked(args.train_export / 'receipt.json', protocol['inputs']['train_export_receipt_sha256'])
    need(sha(receipt_path) == seal['train_export_receipt_sha256'], 'R142 export receipt binding differs')
    receipt = read(receipt_path)
    need(receipt['status'] == 'complete' and receipt['complete_TRAIN_export']
         and receipt['actual_forward_calls'] == receipt['completed_images'] == 143
         and receipt['model_state_unchanged'] and receipt['optimizer_updates'] == 0
         and not receipt['labels_read'] and receipt['failure'] is None, 'TRAIN export is incomplete or changed')
    for name, expected in receipt['output_sha256'].items():
        checked(args.train_export / name, expected)
    plan = read(args.train_export / 'plan.json')
    need(plan['source_split'] == 'train' and plan['manifest_sha256'] == sha(manifest_path)
         and plan['protocol_sha256'] == previous.PROTOCOL_SHA
         and plan['model_sha256'] == old_protocol['inputs']['candidate_checkpoint_sha256']
         and all(inherited_sources.get(k) == v for k, v in plan['source_sha256'].items()),
         'Frozen TRAIN export contract differs')
    proposals = read(checked(args.train_export / 'proposals.json.gz', protocol['inputs']['train_proposals_sha256']))
    frames = proposals['images']
    need(proposals['mode'] == 'train' and not proposals['reference_labels_used'] and set(frames) == set(entries),
         'Cached proposal source differs')
    gold = {image: previous.parse_pose_labels(checked(args.train_data / 'labels' / row['label_file'],
            row['label_sha256']).read_text(), 1280, 720, image) for image, row in sorted(entries.items())}
    census = read(checked(args.census, protocol['inputs']['incremental_census_sha256']))
    need(census['work']['development_images_or_labels_read'] is False
         and census['work']['helper_fits'] == census['work']['detector_forwards'] == 0,
         'The supplied census is not TRAIN-only diagnostic evidence')
    bindings = {'train_manifest': sha(manifest_path), 'train_export': sha(args.train_export / 'proposals.json.gz'),
        'train_export_receipt': sha(receipt_path), 'fit_split': sha(args.r142_fitted / 'split.json'),
        'original_fit_examples': sha(args.r142_fitted / 'fit-examples.json.gz'),
        'sealed_fit': sha(args.r142_fitted / 'sealed-fit.json')}
    need(census['input_sha256'] == bindings, 'TRAIN census source bindings differ')
    return frames, gold, split, census, read(args.r142_fitted / 'fit-examples.json.gz')


def fit_calibrate(args):
    protocol, old_protocol = authenticate_implementation(args)
    need(not args.output.exists(), 'Existing execution preserved; choose a new output directory')
    need(all(importlib.metadata.version(k) == v for k, v in old_protocol['fit']['runtime'].items()),
         'Declared R142 fitting runtime differs')
    args.output.mkdir(parents=True)
    work = {'planned_helper_fit_calls': 2, 'actual_helper_fit_calls': 0, 'completed_helper_fits': 0,
            'detector_forwards': 0, 'detector_updates': 0, 'development_features_or_labels_read': False}
    write(args.output / 'fit-start.json', {'created_at_utc': now(), 'protocol_sha256': sha(args.protocol),
        'implementation_sha256': sha(args.implementation), **work})
    try:
        frames, gold, split, census, old_examples = load_train(args, protocol, old_protocol)
        write(args.output / 'split.json', split)
        old_audit = {r['image']: r for r in old_examples['selection_audit']}
        partition = {image: name for name in ('fit', 'calibration') for image in split[name]}
        rows, ledger = [], []
        for image, frame in sorted(frames.items()):
            derived, eligibility, original = label_frame(image, frame, gold[image], partition[image])
            if original is not None:
                need({'image': image, **original} == old_audit[image],
                     'Original full-pool R142 example selection differs: ' + image)
            rows.extend(derived); ledger.extend(eligibility)
        compare_census(rows, census)
        examples, extension = qualify_cohorts(rows)
        previous_rows = {(r['image'], r['anchor']): r for r in old_examples['examples']}
        need(all(all(r[key] == previous_rows[(r['image'], r['anchor'])][key]
                     for key in ('label', 'features', 'support_anchor')) for r in examples[ARMS[0]]),
             'A must retain the exact original fitting labels and features')
        write(args.output / 'cohort.json.gz', {'schema': 'r143-residual-cohort-v1',
            'created_at_utc': now(), 'proposals': rows, 'eligibility_ledger': ledger,
            'input_sha256': protocol['inputs'], 'census_rows_recomputed': len(rows),
            'original_labels_unchanged': 115, 'additional_B_negatives': extension,
            'reference_aware_targets_are_runtime_features': False,
            'expected_class_counts': EXPECTED_COUNTS})
        calibration_frames = {i: frames[i] for i in split['calibration']}
        calibration_gold = {i: gold[i] for i in split['calibration']}
        summaries = {}
        for arm in ARMS:
            directory = args.output / arm
            directory.mkdir()
            write(directory / 'fit-examples.json.gz', {'examples': examples[arm], 'arm': arm,
                'cohort_sha256': sha(args.output / 'cohort.json.gz'), 'fit_photo_inventory': 113,
                'contributing_fit_photographs': 62, 'positive_fit_photographs': 10})
            matrix = np.asarray([r['features'] for r in examples[arm]], dtype=np.float64)
            targets = np.asarray([r['label'] for r in examples[arm]], dtype=np.int8)
            work['actual_helper_fit_calls'] += 1
            write(directory / 'fit-attempt.json', {'started_at_utc': now(), **work})
            model = helper.fit(matrix, targets)
            work['completed_helper_fits'] += 1
            model['score_meaning'] = ('regularized linear residual proposal-adequacy margin'
                if arm == ARMS[0] else 'regularized linear conditional incremental-usefulness margin') + '; not an established probability'
            model['r143_arm'] = arm
            write(directory / 'model.json', model)
            model = read(directory / 'model.json')
            scores, score_rows, timings = previous.score_frames(calibration_frames, model)
            calibration = previous.calibrate(calibration_frames, calibration_gold, scores)
            need(sum(not r['primary_conflict'] for r in calibration['candidate_rows']) == 12
                 and 1 <= calibration['candidate_thresholds'] <= 12,
                 'Fixed calibration candidate pool differs')
            need(calibration['baseline']['measurement']['detection']['fn'] == 5
                 and calibration['baseline']['measurement']['detection']['fp'] == 15,
                 'Calibration primary comparator differs')
            write(directory / 'calibration-scores.json.gz', {'rows': score_rows, 'timings_seconds': timings})
            calibration['schema'] = 'r143-calibration-v1'
            calibration['arm'] = arm
            write(directory / 'calibration.json.gz', calibration)
            policy = {'schema': 'r143-fixed-admission-policy-v1', 'arm': arm,
                'model_sha256': sha(directory / 'model.json'), 'protocol_sha256': sha(args.protocol),
                'threshold_logit': calibration['threshold_logit'], 'status': calibration['status'],
                'policy_spec': helper.POLICY_SPEC, 'calibration_sha256': sha(directory / 'calibration.json.gz'),
                'development_scoring_authorized': calibration['status'] == 'selected',
                'automatic_application_promotion': False}
            write(directory / 'policy.json', policy)
            delta = calibration['changes']
            delta['common_endpoints'].pop('rows', None)
            summary = {'schema': 'r143-arm-fit-summary-v1', 'arm': arm,
                'role': 'primary treatment' if arm == PRIMARY_ARM else 'cohort restriction ablation',
                'fit_calls': 1, 'fit_photo_inventory': 113, 'contributing_fit_photographs': 62,
                'positive_fit_photographs': 10, 'calibration_photographs': 30,
                'fit_examples': len(examples[arm]), 'class_counts': model['class_counts'],
                'fit_iterations': model['iterations'], 'feature_count': helper.FEATURE_COUNT,
                'calibration_status': calibration['status'], 'threshold_logit': calibration['threshold_logit'],
                'calibration_thresholds': calibration['candidate_thresholds'],
                'calibration_baseline': calibration['baseline']['measurement'],
                'calibration_alternate': calibration['alternate']['measurement'],
                'calibration_selected': calibration['selected']['measurement'], 'calibration_changes': delta,
                'runtime_versions': model['runtime_versions'], 'development_features_or_labels_read': False}
            write(directory / 'fit-summary.json', summary)
            summaries[arm] = summary
        need(source_hashes() == read(args.implementation)['source_sha256'], 'Source changed during fitting')
        summary = {'schema': 'r143-study-fit-summary-v1', 'created_at_utc': now(),
            'primary_arm': PRIMARY_ARM, 'arms': summaries, 'work': work,
            'python': platform.python_version(), 'cross_arm_development_selection': False,
            'limits': protocol['development']['limits'],
            'eligible_for_development': [arm for arm in ARMS if summaries[arm]['calibration_status'] == 'selected']}
        write(args.output / 'study-summary.json', summary)
        write(args.output / 'sealed-fit.json', {'schema': 'r143-fitted-study-seal-v1', 'sealed_at_utc': now(),
            'protocol_sha256': sha(args.protocol), 'implementation_sha256': sha(args.implementation),
            'source_sha256': source_hashes(), 'input_sha256': protocol['inputs'], 'work': work,
            'primary_arm': PRIMARY_ARM, 'eligible_for_development': summary['eligible_for_development'],
            'development_helper_evaluation_started': False,
            'files': {str(p.relative_to(args.output)): sha(p) for p in sorted(args.output.rglob('*')) if p.is_file()}})
        print(json.dumps({'work': work, 'arms': {arm: {key: summaries[arm][key] for key in
            ('class_counts', 'fit_iterations', 'calibration_status', 'threshold_logit', 'calibration_selected')}
            for arm in ARMS}}, indent=2))
    except BaseException as error:
        write(args.output / 'failure.json', {'failed_at_utc': now(), 'exception': type(error).__name__,
            'message': str(error), 'traceback': traceback.format_exc(), 'work': work,
            'automatic_retry': False, 'existing_partial_artifacts_preserved': True})
        raise


def load_fitted(args):
    seal = read(args.fitted / 'sealed-fit.json')
    need(seal['protocol_sha256'] == sha(args.protocol)
         and seal['implementation_sha256'] == sha(args.implementation)
         and seal['source_sha256'] == source_hashes()
         and seal['work']['actual_helper_fit_calls'] == seal['work']['completed_helper_fits'] == 2
         and not seal['development_helper_evaluation_started'], 'Completed two-arm fit seal differs')
    for name, expected in seal['files'].items():
        checked(args.fitted / name, expected)
    models, policies = {}, {}
    for arm in ARMS:
        directory = args.fitted / arm
        models[arm], policies[arm] = read(directory / 'model.json'), read(directory / 'policy.json')
        policy = policies[arm]
        need(policy['model_sha256'] == sha(directory / 'model.json')
             and policy['protocol_sha256'] == sha(args.protocol) and policy['arm'] == arm
             and policy['calibration_sha256'] == sha(directory / 'calibration.json.gz')
             and policy['policy_spec'] == helper.POLICY_SPEC,
             'Arm model, calibration or policy binding differs')
        helper.validate_model(models[arm])
        need((policy['status'] == 'selected') == (policy['threshold_logit'] is not None)
             == policy['development_scoring_authorized'], 'Calibration gate is inconsistent')
    eligible = [arm for arm in ARMS if policies[arm]['status'] == 'selected']
    need(eligible == seal['eligible_for_development'], 'Sealed development eligibility differs')
    return seal, models, policies, eligible


def evaluate_development(args):
    protocol, old_protocol = authenticate_implementation(args)
    need(not args.output.exists(), 'Existing evaluation preserved; choose a new output directory')
    seal, models, policies, eligible = load_fitted(args)
    need(not eligible or args.native is not None, 'Native saved outputs required for calibration-selected arms')
    args.output.mkdir(parents=True)
    work = {'detector_forwards': 0, 'detector_updates': 0, 'helper_fit_calls': 0,
            'development_arrays_or_labels_read': False, 'development_images_scored_by_arm': {arm: 0 for arm in ARMS}}
    write(args.output / 'evaluation-start.json', {'started_at_utc': now(),
        'protocol_sha256': sha(args.protocol), 'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'),
        'eligible_arms': eligible, 'work': work})
    results = {arm: {'status': 'skipped_calibration_abstention', 'policy': policies[arm],
        'output_identity': 'primary records exactly by null-threshold construction; no new DEV scoring or matching',
        'new_development_measurement': False} for arm in ARMS if arm not in eligible}
    try:
        if eligible:
            work['development_arrays_or_labels_read'] = True
            frames, references, recorded = previous.development_frames(args.native, old_protocol)
            baseline = {ref: {head: previous.measured(gold, previous.head_outputs(frames, head))
                for head in ('one2one', 'one2many')} for ref, gold in references.items()}
            for ref in references:
                for head in ('one2one', 'one2many'):
                    need(baseline[ref][head]['evaluation']['per_image'] ==
                         recorded['references'][ref]['candidate'][head]['per_image'],
                         'Saved R139 comparator matching differs')
            write(args.output / 'comparators.json.gz', baseline)
            for arm in eligible:
                directory = args.output / arm
                directory.mkdir()
                scores, score_rows, timings = previous.score_frames(frames, models[arm])
                work['development_images_scored_by_arm'][arm] = len(frames)
                outputs = previous.policy_outputs(frames, scores, policies[arm]['threshold_logit'])
                measured = {ref: previous.measured(gold, outputs) for ref, gold in references.items()}
                deltas = {ref: previous.comparison(baseline[ref]['one2one'], measured[ref]) for ref in references}
                write(directory / 'predictions.json.gz', {'images': outputs})
                write(directory / 'details.json.gz', measured)
                write(directory / 'scores.json.gz', {'rows': score_rows, 'timings_seconds': timings})
                for delta in deltas.values():
                    delta['common_endpoints'].pop('rows', None)
                result = {'schema': 'r143-arm-development-results-v1', 'arm': arm, 'status': 'evaluated_once',
                    'new_development_measurement': True, 'policy': policies[arm],
                    'measurements': {ref: value['measurement'] for ref, value in measured.items()},
                    'changes': deltas, 'added_outputs': sum(len(v['added']) for v in outputs.values()),
                    'all_primary_prefixes_preserved': all(v['primary_prefix_preserved'] for v in outputs.values()),
                    'model_sha256': sha(args.fitted / arm / 'model.json'),
                    'policy_sha256': sha(args.fitted / arm / 'policy.json'),
                    'output_sha256': {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()},
                    'automatic_application_promotion': False}
                write(directory / 'results.json', result)
                results[arm] = result
        need(source_hashes() == seal['source_sha256'], 'Source changed during gated evaluation')
        summary = {'schema': 'r143-development-results-v1', 'completed_at_utc': now(),
            'status': 'completed' if eligible else 'skipped_all_arms_abstained',
            'protocol_sha256': sha(args.protocol), 'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'),
            'implementation_sha256': sha(args.implementation), 'primary_arm': PRIMARY_ARM,
            'source_sha256': source_hashes(), 'work': work, 'arms': results,
            'cross_arm_development_selection': False, 'automatic_application_promotion': False,
            'limits': protocol['development']['limits'],
            'output_sha256': {str(p.relative_to(args.output)): sha(p)
                              for p in sorted(args.output.rglob('*')) if p.is_file()}}
        write(args.output / 'results.json', summary)
        print(json.dumps({'status': summary['status'], 'work': work,
            'arms': {arm: {'status': r['status'], 'detection': r.get('measurements', {}).get('r116', {}).get('detection')}
                     for arm, r in results.items()}}, indent=2))
    except BaseException as error:
        write(args.output / 'failure.json', {'failed_at_utc': now(), 'exception': type(error).__name__,
            'message': str(error), 'traceback': traceback.format_exc(), 'work': work,
            'automatic_retry': False, 'existing_partial_artifacts_preserved': True})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('seal', 'fit-calibrate', 'evaluate'))
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--implementation', type=Path)
    parser.add_argument('--train-data', type=Path)
    parser.add_argument('--train-export', type=Path)
    parser.add_argument('--r142-fitted', type=Path)
    parser.add_argument('--census', type=Path)
    parser.add_argument('--fitted', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    required = {'seal': (), 'fit-calibrate': ('implementation', 'train_data', 'train_export', 'r142_fitted', 'census'),
                'evaluate': ('implementation', 'fitted')}[args.command]
    need(all(getattr(args, key) is not None for key in required), 'Required arguments: ' + ', '.join(required))
    {'seal': make_implementation, 'fit-calibrate': fit_calibrate, 'evaluate': evaluate_development}[args.command](args)


if __name__ == '__main__':
    main()
