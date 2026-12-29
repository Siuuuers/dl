#!/usr/bin/env python3
"""Describe isolated alternate-proposal usefulness on existing TRAIN outputs.

This post-outcome label diagnostic performs no fit, threshold selection, model
forward or development read. Each primary-conflict-free alternate proposal is
appended separately to the unchanged primary output. The reference-aware result
is a possible future supervision target, not an inference feature or a newly
evaluated recognition policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from audit_head_selector_r142 import (
    CHECKS, checked, match, overlap, parse_labels, read, require, sha, valid_box,
)


def reference_ids(image, matched):
    return {f'{image}/R{row["gold_index"] + 1:03}' for row in matched['matches']}


def census(args):
    require(not args.output.exists(), 'Existing census preserved; choose a new path')
    seal = read(args.fitted / 'sealed-fit.json')
    manifest_path = checked(args.train_data / 'train-manifest.json', seal['train_manifest_sha256'])
    manifest = read(manifest_path)
    entries = {row['id']: row for row in manifest['images']}
    require(len(entries) == 143 and all(row['split'] == 'train' for row in entries.values()),
            'The census requires the 143-image TRAIN union')
    split = read(checked(args.fitted / 'split.json', seal['files']['split.json']))
    require(len(split['fit']) == 113 and len(split['calibration']) == 30
            and not set(split['fit']) & set(split['calibration'])
            and set(split['fit']) | set(split['calibration']) == set(entries), 'Helper photograph split differs')
    split_of = {image: partition for partition in ('fit', 'calibration') for image in split[partition]}
    fit_examples = read(checked(args.fitted / 'fit-examples.json.gz', seal['files']['fit-examples.json.gz']))
    old_fit_rows = {(block['image'], row['anchor']): row
                    for block in fit_examples['selection_audit'] for row in block['ledger']}
    receipt = read(checked(args.train_export / 'receipt.json', seal['train_export_receipt_sha256']))
    require(receipt['status'] == 'complete' and receipt['complete_TRAIN_export']
            and receipt['actual_forward_calls'] == receipt['completed_images'] == 143
            and receipt['model_state_unchanged'] and not receipt['labels_read'], 'Frozen TRAIN export incomplete')
    plan = read(checked(args.train_export / 'plan.json', receipt['output_sha256']['plan.json']))
    require(plan['source_split'] == 'train' and plan['manifest_sha256'] == sha(manifest_path), 'TRAIN plan binding differs')
    exported_path = checked(args.train_export / 'proposals.json.gz', receipt['output_sha256']['proposals.json.gz'])
    exported = read(exported_path)
    frames = exported['images']
    require(exported['mode'] == 'train' and not exported['reference_labels_used']
            and set(frames) == set(entries), 'Unexpected proposal source')
    gold = {image: parse_labels(checked(args.train_data / 'labels' / row['label_file'], row['label_sha256']))
            for image, row in sorted(entries.items())}
    rows, photos, groups, original_targets = [], [], {'fit': Counter(), 'calibration': Counter()}, Counter()
    recovered = {'fit': set(), 'calibration': set()}
    useful_photos = {'fit': set(), 'calibration': set()}
    reference_appearances = Counter()
    for image, frame in sorted(frames.items()):
        partition = split_of[image]
        primary, alternate = frame['one2one'], frame['one2many']
        require(len(primary['predictions']) == len(primary['final_anchor_ids'])
                and len(alternate['predictions']) == len(alternate['final_anchor_ids']), 'Head record identity mismatch')
        require(all(p['confidence'] > .25 and p['class_id'] == 0
                    for p in primary['predictions'] + alternate['predictions']), 'Accepted single-class score contract differs')
        before = match(gold[image], primary['predictions'])
        old_ids = reference_ids(image, before)
        old_owners = {f'{image}/R{row["gold_index"] + 1:03}':
                      f'one2one/A{primary["final_anchor_ids"][row["prediction_index"]]}'
                      for row in before['matches']}
        primary_boxes = [p['bbox_xyxy'] for p in primary['predictions'] if valid_box(p)]
        photo_counts = Counter()
        groups[partition].update({'photographs': 1, 'fronts': len(gold[image]),
            'baseline_tp': before['tp'], 'baseline_fn': before['fn'], 'baseline_fp': before['fp'],
            'accepted_alternate_proposals': len(alternate['predictions'])})
        for index, (proposal, anchor) in enumerate(zip(alternate['predictions'], alternate['final_anchor_ids'])):
            if not valid_box(proposal):
                photo_counts['invalid_alternate_proposals'] += 1
                continue
            primary_iou = max((overlap(proposal['bbox_xyxy'], box) for box in primary_boxes), default=0.)
            if primary_iou > .5:
                photo_counts['primary_conflicting_proposals'] += 1
                continue
            photo_counts['eligible_isolated_additions'] += 1
            predictions = primary['predictions'] + [proposal]
            after = match(gold[image], predictions)
            new_ids = reference_ids(image, after)
            gained, lost = sorted(new_ids - old_ids), sorted(old_ids - new_ids)
            delta_tp, delta_fp = after['tp'] - before['tp'], after['fp'] - before['fp']
            require(delta_fp == 1 - delta_tp, 'Isolated addition violates delta FP = 1 - delta TP', 'count_identity')
            require(delta_tp == len(gained) - len(lost), 'TP change differs from gain/loss identities', 'count_identity')
            require(after['tp'] + after['fp'] == len(primary['predictions']) + 1, 'Append output count differs', 'count_identity')
            target_ious = [overlap(proposal['bbox_xyxy'], target['bbox_xyxy']) for target in gold[image]]
            maximum_iou = max(target_ious, default=0.)
            eligible_owners = [f'{image}/R{gi + 1:03}' for gi, value in enumerate(target_ious) if value >= .5]
            added_final_index = len(primary['predictions'])
            added_match = next((row['gold_index'] for row in after['matches'] if row['prediction_index'] == added_final_index), None)
            added_reference = f'{image}/R{added_match + 1:03}' if added_match is not None else None
            useful = delta_tp >= 1 and not lost and delta_fp <= 0
            if useful:
                category = 'incremental_recovery'
            elif lost:
                category = 'matched_reference_loss'
            elif delta_tp < 0:
                category = 'net_detection_loss'
            elif maximum_iou < .5:
                category = 'inadequate_localization'
            elif added_match is not None:
                category = 'redundant_match_reassignment'
            else:
                category = 'adequate_but_unmatched_duplicate'
            identities = [f'one2one/A{a}' for a in primary['final_anchor_ids']] + [f'one2many/A{anchor}']
            new_owners = {f'{image}/R{row["gold_index"] + 1:03}': identities[row['prediction_index']]
                          for row in after['matches']}
            reassignments = [{'reference_id': identity, 'before_prediction_id': old_owners[identity],
                              'after_prediction_id': new_owners[identity]}
                             for identity in sorted(old_ids & new_ids) if old_owners[identity] != new_owners[identity]]
            original = old_fit_rows.get((image, int(anchor)))
            require((original is not None) == (partition == 'fit'), 'Original fit ledger membership differs')
            record = {'image': image, 'partition': partition, 'prediction_id': f'one2many/A{anchor}',
                'alternate_index': index, 'detector_confidence': proposal['confidence'],
                'primary_maximum_iou': primary_iou, 'maximum_reference_iou': maximum_iou,
                'eligible_reference_ids': eligible_owners,
                'adequate_owner': 'none' if not eligible_owners else 'unique' if len(eligible_owners) == 1 else 'multiple',
                'reference_overlap_category': 'zero_intersection' if maximum_iou == 0 else
                    'positive_below_matching_threshold' if maximum_iou < .5 else 'adequate_overlap',
                'before': {key: before[key] for key in ('tp', 'fn', 'fp', 'duplicates', 'other')},
                'after': {key: after[key] for key in ('tp', 'fn', 'fp', 'duplicates', 'other')},
                'delta_tp': delta_tp, 'delta_fp': delta_fp,
                'gained_reference_ids': gained, 'lost_reference_ids': lost,
                'matched_reference_for_added_proposal': added_reference,
                'matching_reassignments': reassignments,
                'proposed_incremental_usefulness_label': int(useful), 'category': category,
                'original_r142_fit_label': original['label'] if original is not None else None,
                'original_r142_fit_category': original['status'] if original is not None else None,
                'original_r142_used_for_fit': bool(original is not None and original['label'] is not None)}
            rows.append(record)
            groups[partition]['category:' + category] += 1
            original_targets[(partition, record['original_r142_fit_label'], record['original_r142_fit_category'],
                              record['proposed_incremental_usefulness_label'], category)] += 1
            if useful:
                recovered[partition].update(gained)
                useful_photos[partition].add(image)
                reference_appearances.update((partition, identity) for identity in gained)
            groups[partition]['observed_lost_reference_events'] += len(lost)
            groups[partition]['observed_delta_tp_not_zero_or_one'] += delta_tp not in (0, 1)
        groups[partition].update(photo_counts)
        photos.append({'image': image, 'partition': partition, 'fronts': len(gold[image]),
            'baseline': {key: before[key] for key in ('tp', 'fn', 'fp', 'duplicates', 'other')},
            'accepted_alternate_proposals': len(alternate['predictions']), **dict(photo_counts)})
    for partition in groups:
        groups[partition]['unique_recoverable_reference_ids'] = len(recovered[partition])
        groups[partition]['photographs_with_incrementally_useful_proposals'] = len(useful_photos[partition])
    source = Path(__file__).resolve()
    return {'schema': 'r142-post-outcome-incremental-admission-census-v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'completed', 'source_sha256': sha(source),
        'independent_audit_source_sha256': sha(source.with_name('audit_head_selector_r142.py')),
        'input_sha256': {'train_manifest': sha(manifest_path), 'train_export': sha(exported_path),
            'train_export_receipt': sha(args.train_export / 'receipt.json'), 'fit_split': sha(args.fitted / 'split.json'),
            'original_fit_examples': sha(args.fitted / 'fit-examples.json.gz'), 'sealed_fit': sha(args.fitted / 'sealed-fit.json')},
        'work': {'detector_forwards': 0, 'helper_fits': 0, 'threshold_selection': False,
                 'development_images_or_labels_read': False, 'single_proposal_counterfactuals': len(rows)},
        'interpretation': 'Post-outcome TRAIN-only supervision diagnostic. It neither trains the proposed usefulness label nor changes any reported recognition result.',
        'candidate_rule': 'Valid already accepted alternate output, original detector confidence >0.25, no IoU>0.50 conflict with any protected primary output.',
        'counterfactual': 'Append exactly this one alternate record to the unchanged primary records and rerun independent fixed greedy matching.',
        'proposed_positive_definition': 'delta_TP>=1, no lost baseline matched reference ID, delta_FP<=0.',
        'count_identity': 'delta_FP = 1 - delta_TP because exactly one prediction is appended.',
        'target_is_reference_aware': True, 'target_is_available_at_inference': False,
        'learned_selector_for_this_target_tested': False,
        'summary_by_partition': {k: dict(v) for k, v in groups.items()},
        'unique_recoverable_references': {k: sorted(v) for k, v in recovered.items()},
        'reference_opportunity_multiplicity': [{'partition': p, 'reference_id': r, 'useful_proposals': n}
            for (p, r), n in sorted(reference_appearances.items())],
        'original_label_cross_table': [{'partition': key[0], 'original_r142_fit_label': key[1],
            'original_r142_fit_category': key[2], 'proposed_incremental_usefulness_label': key[3],
            'incremental_category': key[4], 'proposals': n}
            for key, n in sorted(original_targets.items(), key=lambda item: str(item[0]))],
        'per_photo': photos, 'proposals': rows,
        'checks': dict(CHECKS), 'total_assertions': sum(CHECKS.values()),
        'limits': ['All 143 photographs trained the detector; the 30 calibration photographs were held out only from the helper.',
                   'Isolated usefulness does not guarantee that several additions remain useful when combined.',
                   'Different proposals can recover the same reference; proposal and unique-reference counts are separate.',
                   'Reference geometry and matching do not establish physical background or annotation truth.',
                   'This census cannot establish a cause of the DEV tradeoff or unseen-recording performance.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--train-export', type=Path, required=True)
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = census(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'counterfactuals': result['work']['single_proposal_counterfactuals'],
                      'summary': result['summary_by_partition'], 'total_assertions': result['total_assertions']}, indent=2))


if __name__ == '__main__':
    main()
