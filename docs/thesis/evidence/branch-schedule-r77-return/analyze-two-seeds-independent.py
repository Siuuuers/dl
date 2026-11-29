#!/usr/bin/env python3
"""Compare verified R76/R77 records without training or evaluation imports.

This is descriptive case analysis. R76 evidence is bound to the immutable
notebook-publish Git tree; R77 inputs are bound to the independent replay receipt.
No checkpoint is loaded, and no native detector forward is reconstructed here.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

ARMS = ('native_decay', 'constant_many')
VIEWS = ('original', 'two_view')
PRIOR_COMMIT = 'fb19fa16499f0eabefe54e187342b14f15e0f454'
PRIOR_DIR = 'docs/thesis/evidence/branch-schedule-r76-return'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def cid(case):
    return case['image'] + '/R' + str(case['reference_index'] + 1).zfill(3)


def area(box):
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def overlap(a, b):
    x, y = a['bbox_xyxy'], b['bbox_xyxy']
    inter = max(0., min(x[2], y[2]) - max(x[0], y[0])) * max(0., min(x[3], y[3]) - max(x[1], y[1]))
    union = area(x) + area(y) - inter
    return inter / union if union > 0 and a['class_id'] == b['class_id'] else 0.


def load_gold(evidence):
    base = evidence / 'source/data/reviews/fronts-2026-11-29-r73'
    manifest = read(base / 'manifest.json')
    gold = {}
    for image, item in manifest['files'].items():
        path = base / item['path']
        assert sha(path) == item['sha256']
        gold[image] = []
        for row in path.read_text().splitlines():
            v = [float(x) for x in row.split()]
            assert len(v) == 11
            gold[image].append({'class_id': 0,
                'bbox_xyxy': [(v[1]-v[3]/2)*1280, (v[2]-v[4]/2)*720, (v[1]+v[3]/2)*1280, (v[2]+v[4]/2)*720],
                'keypoints': [[v[5]*1280, v[6]*720, int(v[7])], [v[8]*1280, v[9]*720, int(v[10])]]})
    return gold


def group_duplicates(images, predictions, gold):
    """Attribute each duplicate once to its highest-IoU already-matched reference.

    This diagnostic owner is not a persistent prediction identity across models.
    Every eligible owner remains recorded, so ambiguous attribution is visible.
    """
    by_reference = Counter()
    records = []
    for image, scores in sorted(images.items()):
        matched_gold = {m['gold_index'] for m in scores['matches']}
        for pi in scores['duplicate_prediction_indices']:
            p = predictions[image][pi]
            eligible = sorted([(gi, overlap(p, gold[image][gi])) for gi in matched_gold
                               if overlap(p, gold[image][gi]) >= .5], key=lambda r: (-r[1], r[0]))
            assert eligible
            owner = image + '/R' + str(eligible[0][0]+1).zfill(3)
            by_reference[owner] += 1
            records.append({'image': image, 'prediction_index': pi, 'confidence': p['confidence'],
                            'owner': owner, 'eligible_owners': [{'reference_index': gi, 'iou': iou} for gi, iou in eligible]})
    return by_reference, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    old = args.repo / PRIOR_DIR
    bound = {}
    prior_files = ['source.json', 'plan.json', 'summary.json', 'predictions.json.gz', 'per-image.json.gz',
                   'associations.json.gz', 'independent-reference-cases.json.gz', 'independent-outcome-summary.json',
                   'independent-execution-contract.json', 'independent-outcome-validation.json']
    for name in prior_files:
        published = subprocess.check_output(['git', '-C', str(args.repo), 'show', PRIOR_COMMIT + ':' + PRIOR_DIR + '/' + name])
        path = old / name
        assert path.read_bytes() == published, ('Prior evidence changed', name)
        bound[str(path)] = sha(path)
    replay_receipt = read(args.replay / 'receipt.json')
    assert replay_receipt['status'] == 'passed'
    for name, expected in replay_receipt['outputs_sha256'].items():
        assert sha(args.replay / name) == expected
        bound[str(args.replay / name)] = expected
    # Exact new saved inputs are bound by the replay's input digest inventory.
    for name in ['source.json', 'plan.json', 'summary.json', 'predictions.json.gz', 'per-image.json.gz', 'associations.json.gz']:
        path = args.evidence / name
        assert sha(path) == replay_receipt['inputs_sha256'][str(path.resolve())]
        bound[str(path)] = sha(path)
    contract = read(args.contract)
    assert contract['status'] == 'passed' and contract['training_seed'] == 47
    bound[str(args.contract)] = sha(args.contract)
    bound[str(args.replay / 'receipt.json')] = sha(args.replay / 'receipt.json')

    summaries = {46: read(old / 'independent-outcome-summary.json'), 47: read(args.replay / 'summary.json')}
    cases = {46: read(old / 'independent-reference-cases.json.gz'), 47: read(args.replay / 'reconstructed-reference-cases.json.gz')}
    predictions = {46: read(old / 'predictions.json.gz'), 47: read(args.evidence / 'predictions.json.gz')}
    per_image = {46: read(old / 'per-image.json.gz'), 47: read(args.evidence / 'per-image.json.gz')}
    associations = {46: read(old / 'associations.json.gz'), 47: read(args.evidence / 'associations.json.gz')}
    new_changed = read(args.replay / 'primary-changed-cases.json')
    primary_manifest = args.evidence / 'source/data/reviews/fronts-2026-11-29-r73/manifest.json'
    assert sha(primary_manifest) == replay_receipt['inputs_sha256'][str(primary_manifest.resolve())]
    bound[str(primary_manifest)] = sha(primary_manifest)
    gold = load_gold(args.evidence)
    assert len(gold) == 20 and sum(map(len, gold.values())) == 658
    assert read(old / 'summary.json')['runtime'] == read(args.evidence / 'summary.json')['runtime']
    rows, effects, duplicate_owners, duplicate_records, duplicate_changes = [], {}, {}, {}, {}
    missed_sets = {}
    complete_box_identity = {}
    for seed in (46, 47):
        effects[seed] = {}
        duplicate_owners[seed], duplicate_records[seed] = {}, {}
        complete_box_identity[seed] = {}
        for arm in ARMS:
            for view in VIEWS:
                row = next(r for r in summaries[seed]['rows'] if r['reference'] == 'r73' and r['arm'] == arm and r['view'] == view)
                rows.append({'seed': seed, **row, 'other_extras': row['extras'] - row['duplicates'],
                             'mean_max_pair_error_px': summaries[seed]['exploratory_primary_continuous_pair_errors'][view][arm]['mean']})
            missed_sets[f'{seed}/{arm}'] = {cid(c) for c in cases[seed]['r73'][arm]['original'] if not c['detected']}
            counter, records = group_duplicates(per_image[seed]['r73'][arm]['original'], predictions[seed][arm]['original'], gold)
            duplicate_owners[seed][arm], duplicate_records[seed][arm] = dict(counter), records
        duplicate_changes[seed] = [{'reference': identity,
                'native_decay': duplicate_owners[seed]['native_decay'].get(identity, 0),
                'constant_many': duplicate_owners[seed]['constant_many'].get(identity, 0)}
            for identity in sorted(set(duplicate_owners[seed]['native_decay']) | set(duplicate_owners[seed]['constant_many']))
            if duplicate_owners[seed]['native_decay'].get(identity, 0) != duplicate_owners[seed]['constant_many'].get(identity, 0)]
        for view in VIEWS:
            pair = {arm: next(r for r in rows if r['seed'] == seed and r['arm'] == arm and r['view'] == view) for arm in ARMS}
            effects[seed][view] = {key: pair['constant_many'][key] - pair['native_decay'][key]
                                  for key in ('misses', 'extras', 'duplicates', 'other_extras', 'pair5', 'pair10', 'mean_max_pair_error_px')}
            effects[seed][view]['detection_changes'] = summaries[seed]['detection_changes']['r73'][view]
            effects[seed][view]['pair5_changes'] = summaries[seed]['paired_complete_pair_changes']['r73']['constant_many'][view]['5']
            old_cases = {cid(c): c for c in cases[seed]['r73']['native_decay'][view]}
            new_cases = {cid(c): c for c in cases[seed]['r73']['constant_many'][view]}
            violations, count = [], 0
            for identity, a in old_cases.items():
                b = new_cases[identity]
                if not a['detected'] or not b['detected'] or not a['complete_reference']:
                    continue
                count += 1
                ps, qs = predictions[seed]['native_decay'][view][a['image']], predictions[seed]['constant_many'][view][a['image']]
                pi, qi = a['prediction_index'], b['prediction_index']
                forward = max(range(len(qs)), key=lambda j: (overlap(ps[pi], qs[j]), -j))
                backward = max(range(len(ps)), key=lambda i: (overlap(qs[qi], ps[i]), -i))
                if (forward, backward) != (qi, pi):
                    violations.append({'reference': identity, 'cross_arm_iou': overlap(ps[pi], qs[qi]),
                                       'native_prediction_index': pi, 'candidate_prediction_index': qi,
                                       'forward_candidate_index': forward, 'backward_native_index': backward})
            complete_box_identity[seed][view] = {'compared_complete_reference_count': count,
                'not_mutual_best_cross_arm_boxes': violations,
                'meaning': 'Geometric correspondence, not proof of the same decoded anchor or causal training trajectory.'}

    new_threshold_details = []
    for view, records in new_changed.items():
        for record in records:
            if record['five_pixel_change'] == 'unchanged':
                continue
            entry = {'view': view, 'reference': record['id'], 'five_pixel_change': record['five_pixel_change'],
                     'cross_arm_box_iou': record['matched_boxes_cross_arm_iou'],
                     'cross_arm_boxes_mutual_best': record['matched_boxes_mutual_best_across_arms']}
            for arm in ARMS:
                state = record[arm]
                assoc = state['association']
                entry[arm] = {'maximum_corner_error_px': state['maximum_corner_error_px'],
                    'matched_box_iou': state['matched_box_iou'], 'association': assoc,
                    'unique_eligible_partner_both_directions': assoc.get('original_eligible_partners') == assoc.get('reflected_eligible_partners') == 1,
                    'other_view_error_px': next(c['maximum_corner_error_px'] for c in cases[47]['r73'][arm]['two_view' if view == 'original' else 'original'] if cid(c) == record['id'])}
            new_threshold_details.append(entry)

    case_ids = sorted(set().union(*(set(effects[s]['original']['detection_changes'][kind])
                                   for s in (46, 47) for kind in ('gained', 'lost'))))
    detection_case_matrix = []
    for identity in case_ids:
        row = {'reference': identity, 'states': {}}
        for seed in (46, 47):
            for arm in ARMS:
                state = next(c for c in cases[seed]['r73'][arm]['original'] if cid(c) == identity)
                p = predictions[seed][arm]['original'][state['image']][state['prediction_index']] if state['detected'] else None
                target = gold[state['image']][state['reference_index']]
                best = max(predictions[seed][arm]['original'][state['image']], key=lambda q: overlap(q, target))
                row['states'][f'{seed}/{arm}'] = {'detected': state['detected'], 'known_corners': sum(k[2] == 2 for k in target['keypoints']),
                    'matched_box_iou': overlap(p, target) if p else None, 'matched_confidence': p['confidence'] if p else None,
                    'best_retained_box_iou': overlap(best, target), 'best_retained_box_confidence': best['confidence'],
                    'best_retained_box': best['bbox_xyxy']}
        detection_case_matrix.append(row)
    sensitivity = []
    for reference in ('r50', 'frozen666', 'supplied664'):
        for seed in (46, 47):
            for arm in ARMS:
                row = next(r for r in summaries[seed]['rows'] if r['reference'] == reference and r['arm'] == arm and r['view'] == 'two_view')
                sensitivity.append({'seed': seed, **row})
    intersection = sorted(set.intersection(*missed_sets.values()))
    union = sorted(set.union(*missed_sets.values()))
    result = {'schema': 'branch-schedule-r77-two-seed-case-analysis-v1', 'status': 'completed',
        'script_sha256': sha(__file__), 'inputs_sha256': bound,
        'primary_rows': rows, 'within_seed_candidate_minus_native': effects,
        'new_seed_threshold_case_details': new_threshold_details,
        'detection_change_case_matrix': detection_case_matrix,
        'all_four_runs_missed': intersection, 'any_run_missed': union,
        'missed_by_run': {k: sorted(v) for k, v in missed_sets.items()},
        'duplicate_owner_count_changes': duplicate_changes,
        'duplicate_owners': duplicate_owners, 'duplicate_records': duplicate_records,
        'complete_reference_box_correspondence': complete_box_identity,
        'sensitivity_two_view_rows': sensitivity,
        'continuous_pair_errors': {seed: summaries[seed]['exploratory_primary_continuous_pair_errors'] for seed in (46, 47)},
        'runtime_equal_across_returns': True, 'training_or_inference_rerun': False,
        'development_only': True, 'automatic_promotion': False,
        'limits': ['Two paired seeds with a fixed initializer on the same repeatedly reused 20 development photographs are not a population stability estimate or independent generalization test.',
                   'Duplicate ownership is a diagnostic highest-IoU attribution of each extra to an already matched reference; prediction identities are not asserted across checkpoints.',
                   'The cached native records do not contain a complete pre-confidence/pre-NMS decoded candidate pool; no new causal confidence/NMS failure-stage claim is made.',
                   'The 583 complete-pair metric omits the 75 references with zero or one known corner; partial-front coverage is retained separately.',
                   'Geometric box correspondence does not identify a persistent decoded anchor, and error differences do not establish a gradient-conflict mechanism.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'sha256': sha(args.output),
                      'effects': effects, 'duplicate_changes': duplicate_changes,
                      'always_missed': len(intersection), 'ever_missed': len(union)}, indent=2))


if __name__ == '__main__':
    main()
