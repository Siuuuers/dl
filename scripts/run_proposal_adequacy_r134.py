#!/usr/bin/env python3
"""Fit one R134 supervision ablation, then evaluate its separately sealed policies.

All R133 numerical and policy code is imported unchanged. The only training
selection change is admitting its overlapping inadequate proposals as label 0.
No detector is executed, and fitting never reads DEV image/label payloads.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from analyze_training_label_return_r114 import changes, need, read, sha, write
from analyze_weak_size_r129 import load_gold, primary
from evaluate_pose import parse_pose_labels
import proposal_appearance_r133 as appearance
import run_proposal_verifier_r133 as parent


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/thesis/evidence/proposal-adequacy-r134/protocol.json'
PROTOCOL_SHA = '65996a361565273c8776b06806d5bce7039b060463d93ea32bdea0fe4c7532e7'
PARENT = ROOT / 'docs/thesis/evidence/proposal-verifier-r133'
PARENT_FILES = {
    'protocol.json': 'protocol_sha256', 'fit/sealed-fit.json': 'fit_seal_sha256',
    'fit/split.json': 'split_sha256', 'fit/fit-examples.json.gz': 'fit_examples_sha256',
}


def checked_json(path, expected, description):
    need(path.is_file() and sha(path) == expected, description + ' identity differs')
    return read(path)


def verify_sources(root, identities):
    for name, expected in identities.items():
        path = root / name
        need(path.resolve().is_relative_to(root.resolve()), 'Source path escapes repository')
        need(path.is_file() and sha(path) == expected, 'Source identity differs: ' + name)


def source_hashes():
    """Bind the actual local Python import closure without executing a scan."""
    pending, found = {Path(__file__).name}, {}
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = ROOT / 'scripts' / name
        found[name] = sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                candidate = module.split('.')[0] + '.py'
                if (ROOT / 'scripts' / candidate).is_file():
                    pending.add(candidate)
    return {'scripts/' + name: value for name, value in sorted(found.items())}


def load_protocol(path=PROTOCOL):
    return checked_json(path, PROTOCOL_SHA, 'Frozen R134 protocol')


def inputs(args):
    protocol = load_protocol()
    bound = {name: checked_json(PARENT / name, protocol['parent'][key], 'Parent ' + name)
             for name, key in PARENT_FILES.items()}
    seal = bound['fit/sealed-fit.json']
    need(seal['protocol_sha256'] == protocol['parent']['protocol_sha256'], 'Parent protocol/seal differs')
    verify_sources(ROOT, seal['source_sha256'])
    for name, expected in seal['files'].items():
        checked_json(PARENT / 'fit' / name, expected, 'Parent sealed ' + name)
    staging = checked_json(args.evidence / 'staging.json', protocol['inputs']['staging_sha256'], 'Staging')
    entries = {row['id']: row for row in staging['roles']['candidate']}
    need(len(entries) == 162 and Counter(e['split'] for e in entries.values()) == {'train': 142, 'val': 20},
         'Source cohort differs')
    manifest = checked_json(args.data / 'input-manifest.json', protocol['parent']['input_manifest_sha256'],
                            'Original data manifest')
    need(manifest['r127_staging_sha256'] == protocol['inputs']['staging_sha256']
         and manifest['r116_manifest_sha256'] == protocol['inputs']['R116_manifest_sha256'],
         'Original data manifest references differ')
    records = {r['id']: r for r in manifest['records']}
    need(set(records) == set(entries), 'Data manifest image membership differs')
    for image, entry in entries.items():
        record = records[image]
        need(record['split'] == entry['split'] and record['image_sha256'] == entry['image_sha256'],
             'Original image metadata differs: ' + image)
        if entry['split'] == 'train':
            need(record['label_sha256'] == entry['label_sha256'], 'TRAIN label metadata differs: ' + image)
    split = parent.make_split(entries)
    need(split == bound['fit/split.json'], 'Parent photograph partition differs')
    return protocol, entries, manifest, split, bound['fit/fit-examples.json.gz']


def expanded_selection(proposals, references, anchors, expected_parent=None):
    original = appearance.select_training_examples(proposals, references, anchors)
    if expected_parent is not None:
        need(original == expected_parent, 'Complete parent selection ledger differs')
    result = copy.deepcopy(original)
    for row in result['ledger']:
        row['parent_status'] = row['status']
        if row['status'] == 'ignored_partial_overlap':
            need(row['label'] is None and not row['eligible_reference_indices']
                 and 0 <= row['maximum_iou'] < .5, 'Overlapping inadequate target contract differs')
            row.update(status='inadequate_overlap', label=0)
    result['selected'] = sorted((row.copy() for row in result['ledger'] if row['label'] is not None),
                                key=lambda row: row['anchor'])
    result['counts'] = dict(sorted(Counter(row['status'] for row in result['ledger']).items()))
    result['negative_meaning'] = ('Inadequate proposal for the annotated visible-front target: '
                                 'zero intersection or overlapping with every reference IoU<0.50; '
                                 'not proof of physical absence of cassette pixels.')
    return result


def export_inputs(args, protocol, entries, split):
    need(args.train_export is not None, 'A pinned parent TRAIN export is required')
    pins = protocol['parent']
    receipt = checked_json(args.train_export / 'receipt.json', pins['export_receipt_sha256'], 'Parent export receipt')
    plan = checked_json(args.train_export / 'plan.json', pins['export_plan_sha256'], 'Parent export plan')
    proposals = checked_json(args.train_export / 'proposals.json.gz', pins['train_proposals_sha256'], 'TRAIN proposals')
    need(receipt['status'] == 'complete' and receipt['complete_TRAIN_export']
         and receipt['actual_forward_calls'] == 142 and receipt['model_state_unchanged']
         and receipt['optimizer_updates'] == receipt['detector_backwards'] == 0,
         'Parent detector export is incomplete or changed')
    need(plan['protocol_sha256'] == pins['protocol_sha256']
         and plan['model_sha256'] == protocol['inputs']['candidate_checkpoint_sha256']
         and plan['staging_sha256'] == protocol['inputs']['staging_sha256']
         and plan['mode'] == 'train' and plan['source_split'] == 'train'
         and plan['complete_TRAIN_export_requested'] and plan['requested_images'] == 142,
         'Parent detector export binding differs')
    need(plan['runtime'] == receipt['runtime']
         and receipt['output_sha256']['plan.json'] == pins['export_plan_sha256']
         and receipt['output_sha256']['proposals.json.gz'] == pins['train_proposals_sha256'],
         'Parent detector receipt/plan differs')
    expected = [{'id': i, 'file': Path(e['image']).name, 'sha256': e['image_sha256']}
                for i, e in sorted(entries.items()) if e['split'] == 'train']
    need(plan['images'] == expected, 'Parent TRAIN image identities differ')
    verify_sources(ROOT, plan['source_sha256'])
    ids = sorted(split['fit'] + split['calibration'])
    need(proposals['mode'] == 'train' and proposals['reference_labels_used'] is False
         and all(sorted(proposals[k]['images']) == ids for k in ('baseline', 'lower')),
         'Label-free TRAIN proposal membership differs')
    return proposals


def fit_calibrate(args):
    protocol, entries, _, split, old_examples = inputs(args)
    proposals = export_inputs(args, protocol, entries, split)
    ids = sorted(split['fit'] + split['calibration'])
    gold = parent.train_gold(args.data, entries, ids)
    need(sum(map(len, gold.values())) == protocol['inputs']['train_fronts'], 'TRAIN target census differs')
    sources = source_hashes()
    write(args.output / 'split.json', split)
    ledger, examples = {}, []
    for image in split['fit']:
        stage = proposals['lower']['images'][image]
        selection = expanded_selection(stage['predictions'], gold[image], stage['final_anchor_ids'],
                                       old_examples['images'][image])
        ledger[image] = selection
        examples.extend({'image': image, **row} for row in selection['selected'])
    untag = lambda row: {k: v for k, v in row.items() if k != 'parent_status'}
    retained = [untag(row) for row in examples if row['parent_status'] != 'ignored_partial_overlap']
    need(retained == old_examples['selected'], 'Existing positive/background identity or order changed')
    classes = dict(Counter(str(row['label']) for row in examples))
    corners = dict(Counter(str(row['known_corners']) for row in examples if row['label'] == 1))
    counts = dict(sum((Counter(v['counts']) for v in ledger.values()), Counter()))
    need(classes == protocol['supervision']['expected_fit_class_counts'] and len(examples) == 4005,
         'Expanded supervision class census differs')
    need(corners == protocol['supervision']['expected_positive_known_corner_counts'], 'Positive corner groups differ')
    need(counts == {'positive': 3454, 'background': 148, 'inadequate_overlap': 403,
                    'ignored_duplicate': 61, 'ignored_multiple_eligible_references': 7,
                    'ignored_invalid_geometry': 52}, 'Selection category census differs')
    write(args.output / 'fit-examples.json.gz', {'images': ledger, 'selected': examples})
    write(args.output / 'fit-input-summary.json', {
        'schema': 'r134-fit-input-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': 112, 'selected_examples': len(examples), 'class_counts': classes,
        'added_negative_rows': counts['inadequate_overlap'], 'positive_known_corner_counts': corners,
        'parent_complete_ledgers_exact': True, 'parent_selected_identities_and_order_preserved': True,
        'development_payloads_read': False, 'new_detector_forwards': 0})
    started, features, labels = time.perf_counter(), [], []
    for image in split['fit']:
        raster = parent.image_at(args.data, entries[image])
        stage = proposals['lower']['images'][image]
        for row in ledger[image]['selected']:
            prediction = stage['predictions'][row['proposal_index']]
            features.append(appearance.extract_features(raster, prediction['bbox_xyxy']))
            labels.append(row['label'])
    model = appearance.fit(np.stack(features), labels)
    model.update(protocol_sha256=PROTOCOL_SHA, fit_image_ids=split['fit'],
                 experiment_schema='proposal-adequacy-r134-fit-v1',
                 training_target=protocol['supervision']['meaning'],
                 score_meaning='Linear adequacy-ranking margin; any sigmoid is also a ranking score, '
                               'not a validated probability of adequate localization or physical cassette existence.',
                 parent_protocol_sha256=protocol['parent']['protocol_sha256'])
    write(args.output / 'model.json', model)
    cal = split['calibration']
    baseline = {i: proposals['baseline']['images'][i] for i in cal}
    lower = {i: proposals['lower']['images'][i] for i in cal}
    scores, rows, timings = parent.score_images(args.data, entries, lower, model, cal)
    targets = {i: gold[i] for i in cal}
    policies = {k: parent.select_threshold(targets, baseline, lower, scores, k)
                for k in ('admission', 'rejection')}
    write(args.output / 'calibration.json.gz', {
        'schema': 'r134-training-calibration-v1', 'protocol_sha256': PROTOCOL_SHA,
        'images': cal, 'fronts': sum(map(len, targets.values())), 'detector_in_sample': True,
        'verifier_fit_disjoint': True, 'policies': policies, 'scores': rows, 'timings': timings,
        'baseline': parent.evaluate_stages(targets, baseline), 'lower': parent.evaluate_stages(targets, lower)})
    summary = {
        'schema': 'r134-fit-summary-v1', 'protocol_sha256': PROTOCOL_SHA,
        'fit_images': len(split['fit']), 'calibration_images': len(cal),
        'fit_class_counts': model['class_counts'], 'fit_iterations': model['iterations'],
        'positive_known_corner_counts': corners, 'example_status_counts': counts,
        'parent_complete_ledgers_exact': True, 'parent_selected_identities_and_order_preserved': True,
        'fit_and_calibration_seconds': time.perf_counter() - started,
        'new_detector_forwards': 0, 'detector_updates': 0, 'verifier_fit_calls': 1,
        'development_features_or_labels_read': False,
        'policies': {k: {f: v[f] for f in ('threshold_logit', 'status', 'selection_utility')}
                     for k, v in policies.items()}}
    write(args.output / 'fit-summary.json', summary)
    need(source_hashes() == sources, 'Sources changed during fitting/calibration')
    write(args.output / 'sealed-fit.json', {
        'schema': 'r134-sealed-fit-v1', 'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': PROTOCOL_SHA, 'source_sha256': sources, 'parent_sha256': protocol['parent'],
        'input_sha256': {'staging': protocol['inputs']['staging_sha256'],
                         'data_manifest': protocol['parent']['input_manifest_sha256'],
                         'train_proposals': protocol['parent']['train_proposals_sha256'],
                         'train_export_plan': protocol['parent']['export_plan_sha256'],
                         'train_export_receipt': protocol['parent']['export_receipt_sha256']},
        'files': {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        'DEV_verifier_evaluation_started': False})
    print(json.dumps(summary, indent=2))


def validate_seal(folder, protocol, sources):
    seal = read(folder / 'sealed-fit.json')
    need(seal['schema'] == 'r134-sealed-fit-v1' and seal['protocol_sha256'] == PROTOCOL_SHA
         and seal['source_sha256'] == sources and seal['parent_sha256'] == protocol['parent'],
         'Sealed source/protocol/parent binding differs')
    need(set(seal['files']) == {'run-start.json', 'split.json', 'fit-examples.json.gz',
         'fit-input-summary.json', 'model.json', 'calibration.json.gz', 'fit-summary.json'}
         and seal['DEV_verifier_evaluation_started'] is False, 'Sealed fit inventory/state differs')
    for name, expected in seal['files'].items():
        checked_json(folder / name, expected, 'Sealed fit ' + name)
    need(seal['input_sha256'] == {
        'staging': protocol['inputs']['staging_sha256'],
        'data_manifest': protocol['parent']['input_manifest_sha256'],
        'train_proposals': protocol['parent']['train_proposals_sha256'],
        'train_export_plan': protocol['parent']['export_plan_sha256'],
        'train_export_receipt': protocol['parent']['export_receipt_sha256']}, 'Sealed inputs differ')
    return seal


def endpoint_errors(detail):
    return {f"{c['reference_id']}/K{p['slot']}": p['error_px'] for c in detail['cases']
            for p in c['known_corner_outcomes'] if p['available']}


def output_records(result):
    return {(image, anchor): prediction for image, stage in result['images'].items()
            for anchor, prediction in zip(stage['final_anchor_ids'], stage['predictions'])}


def compare(before, after, empty_images):
    old, new = before['evaluation'], after['evaluation']
    change = changes(old, new)
    left, right = endpoint_errors(old), endpoint_errors(new)
    common = sorted(set(left) & set(right))
    worsened = [{'endpoint_id': k, 'before_error_px': left[k], 'after_error_px': right[k]}
                for k in common if right[k] > left[k]]
    old_matches = {c['reference_id']: c['anchor'] for c in old['cases'] if c['detected']}
    new_matches = {c['reference_id']: c['anchor'] for c in new['cases'] if c['detected']}
    old_records, new_records = output_records(before), output_records(after)
    shared = set(old_records) & set(new_records)
    empty = {i: {'before': len(before['images'][i]['predictions']),
                 'after': len(after['images'][i]['predictions'])} for i in empty_images}
    new_empty_outputs = [list(k) for k in sorted(set(new_records) - set(old_records)) if k[0] in empty_images]
    a, b = before['measurement']['detection'], after['measurement']['detection']
    checks = {
        'no_detected_reference_lost': not change['lost'],
        'misses_no_worse': b['fn'] <= a['fn'], 'total_extras_no_worse': b['fp'] <= a['fp'],
        'one_detection_count_strictly_better': b['fn'] < a['fn'] or b['fp'] < a['fp'],
        'no_new_empty_scene_output': not new_empty_outputs,
        'no_available_endpoint_lost': not (set(left) - set(right)),
        'no_common_endpoint_error_worsened': not worsened,
        'no_five_pixel_pair_lost': not change['pair_changes']['5']['lost'],
        'no_ten_pixel_pair_lost': not change['pair_changes']['10']['lost'],
        'retained_output_records_unchanged': all(old_records[k] == new_records[k] for k in shared),
    }
    strict = all(checks.values())
    return {**change, 'new_extra_anchor_ids': [list(k) for k in sorted(parent.extra_ids(new) - parent.extra_ids(old))],
            'removed_extra_anchor_ids': [list(k) for k in sorted(parent.extra_ids(old) - parent.extra_ids(new))],
            'added_output_ids': [list(k) for k in sorted(set(new_records) - set(old_records))],
            'removed_output_ids': [list(k) for k in sorted(set(old_records) - set(new_records))],
            'retained_output_records_unchanged': all(old_records[k] == new_records[k] for k in shared),
            'matched_reference_anchor_changes': [{'reference_id': k, 'before_anchor': old_matches[k],
                                                 'after_anchor': new_matches[k]}
                for k in sorted(set(old_matches) & set(new_matches)) if old_matches[k] != new_matches[k]],
            'unchanged_matched_reference_anchor_count': sum(old_matches[k] == new_matches[k]
                for k in set(old_matches) & set(new_matches)),
            'common_endpoints': {**parent.common_endpoints(old, new), 'worsened': worsened},
            'empty_images': empty, 'new_empty_scene_output_ids': new_empty_outputs,
            'success_checks': checks, 'strict_improvement': strict,
            'interpretation': ('strict_development_improvement' if strict else 'tradeoff'
                if checks['one_detection_count_strictly_better'] else 'no_strict_improvement')}


def evaluate_dev(args):
    protocol, entries, manifest, _, _ = inputs(args)
    need(args.fitted is not None, 'A sealed R134 fit is required')
    sources = source_hashes()
    seal = validate_seal(args.fitted, protocol, sources)
    model, calibration = read(args.fitted / 'model.json'), read(args.fitted / 'calibration.json.gz')
    need(model['protocol_sha256'] == calibration['protocol_sha256'] == PROTOCOL_SHA
         and calibration['schema'] == 'r134-training-calibration-v1', 'R134 fitted artifact identity differs')
    appearance.validate_artifact(model)
    ids = sorted(i for i, e in entries.items() if e['split'] == 'val')
    raw_path = args.evidence / 'evaluation/native-stage-arrays.npz'
    need(sha(raw_path) == protocol['inputs']['DEV_raw_arrays_sha256'], 'Saved DEV arrays differ')
    with np.load(raw_path, allow_pickle=False) as raw:
        stages = {name: {i: primary(raw, i, floor) for i in ids}
                  for name, floor in (('baseline', .25), ('lower', .10))}
    gold = load_gold(args.evidence, ids)
    for row in manifest['records']:
        if row['split'] == 'val':
            path = args.data / row['label']
            need(sha(path) == row['label_sha256'], 'Staged DEV reference differs: ' + row['id'])
            need(parse_pose_labels(path.read_text(), 1280, 720, row['id']) == gold[row['id']],
                 'Staged and authenticated DEV references differ')
    prior_results = checked_json(PARENT / 'dev/results.json', protocol['parent']['dev_results_sha256'], 'Parent DEV results')
    prior = checked_json(PARENT / 'dev/details.json.gz', protocol['parent']['dev_details_sha256'], 'Parent DEV details')
    results = {k: parent.evaluate_stages(gold, v) for k, v in stages.items()}
    need(all(results[k] == prior[k] for k in results), 'Complete baseline/lower replay differs from R133')
    for kind in ('admission', 'rejection'):
        replay = parent.evaluate_stages(gold, prior[kind]['images'])
        need(replay == prior[kind] and replay['measurement'] == prior_results['measurements'][kind],
             'Frozen R133 control replay differs: ' + kind)
        results['r133_' + kind] = replay
    started = datetime.now(timezone.utc).isoformat()
    need(seal['sealed_at_utc'] < started, 'Fit was not sealed before DEV scoring')
    write(args.output / 'evaluation-start.json', {
        'schema': 'r134-evaluation-start-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'started_at_utc': started,
        'baseline_lower_and_both_R133_control_replays_exact': True})
    scores, rows, timings = parent.score_images(args.data, entries, stages['lower'], model, ids)
    empty = sorted(i for i in ids if not gold[i])
    comparisons, baseline_changes = {}, {}
    for kind in ('admission', 'rejection'):
        output = parent.policy_outputs(stages['baseline'], stages['lower'], scores,
                                       calibration['policies'][kind]['threshold_logit'], kind)
        results[kind] = parent.evaluate_stages(gold, output)
        baseline_changes[kind] = compare(results['baseline'], results[kind], empty)
        comparisons[kind] = compare(results['r133_rejection'], results[kind], empty)
    outcome = {(r['image'], r['anchor']): r['category'] + '_extra'
               for r in results['lower']['evaluation']['unmatched']}
    old_detected = parent.detection_ids(results['baseline']['evaluation'])
    for case in results['lower']['evaluation']['cases']:
        if case['detected']:
            outcome[(case['image'], case['anchor'])] = ('recovery' if case['reference_id'] not in old_detected else 'matched')
    for row in rows:
        row['lower_floor_outcome'] = outcome[(row['image'], row['anchor'])]
        row['baseline_output'] = row['anchor'] in stages['baseline'][row['image']]['final_anchor_ids']
        row['policy_outputs'] = {k: row['anchor'] in results[k]['images'][row['image']]['final_anchor_ids']
                                 for k in ('admission', 'rejection')}
    need(source_hashes() == sources, 'Sources changed during DEV evaluation')
    write(args.output / 'details.json.gz', results)
    write(args.output / 'scores.json', {'schema': 'r134-proposal-scores-v1',
                                      'model_sha256': sha(args.fitted / 'model.json'), 'rows': rows})
    summary = {
        'schema': 'r134-development-results-v1', 'protocol_sha256': PROTOCOL_SHA,
        'sealed_fit_sha256': sha(args.fitted / 'sealed-fit.json'), 'model_sha256': sha(args.fitted / 'model.json'),
        'source_sha256': sources, 'parent_sha256': protocol['parent'],
        'measurements': {k: v['measurement'] for k, v in results.items()},
        'policies': {k: {f: calibration['policies'][k][f] for f in ('threshold_logit', 'status', 'selection_utility')}
                     for k in ('admission', 'rejection')},
        'changes': baseline_changes, 'comparisons_to_r133_rejection': comparisons,
        'timings': timings, 'baseline_lower_and_both_R133_control_replays_exact': True,
        'work': {'new_detector_forwards': 0, 'development_detector_forwards': 0, 'verifier_fit_calls': 0,
                 'development_images_scored': len(ids), 'valid_proposals_scored': sum(r['status'] == 'scored' for r in rows),
                 'invalid_roi_abstentions': sum(r['status'] != 'scored' for r in rows)},
        'limits': [protocol['stop_and_deployment']['limits'], protocol['success']['seed46']],
        'automatic_promotion': False,
        'outputs_sha256': {name: sha(args.output / name) for name in ('details.json.gz', 'scores.json')}}
    write(args.output / 'results.json', summary)
    print(json.dumps({'measurements': {k: v['detection'] for k, v in summary['measurements'].items()},
                      'policies': summary['policies'], 'comparisons_to_r133_rejection': comparisons}, indent=2))


def execute(args):
    parent.fresh_directory(args.output)
    write(args.output / 'run-start.json', {'schema': 'r134-run-start-v1', 'command': args.command,
          'started_at_utc': datetime.now(timezone.utc).isoformat(), 'expected_protocol_sha256': PROTOCOL_SHA})
    try:
        (fit_calibrate if args.command == 'fit-calibrate' else evaluate_dev)(args)
    except Exception as error:
        write(args.output / 'failure.json', {'schema': 'r134-incomplete-run-v1', 'command': args.command,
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
