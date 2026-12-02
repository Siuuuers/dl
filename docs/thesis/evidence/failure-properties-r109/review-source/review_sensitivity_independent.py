#!/usr/bin/env python3
"""Independent mapping, stored-state accounting and bounded matcher review."""
import collections
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np

from review_inventory_independent import ROOT, RETURNED, digest, read, require, load_references, iou_matrix, independent_match

SENS = ROOT / 'sensitivity'
COUNT_KEYS = ['tp', 'fn', 'fp', 'duplicate_fp', 'other_fp', 'gold_count', 'prediction_count']
SELECTED = ['new_000089/R041', 'new_000089/R049', 'new_000007/R007',
            'new_000008/R001', 'new_000008/R007', 'new_000008/R033',
            'new_000011/R055', 'new_000011/R060', 'new_000053/R022', 'new_000087/R048']


def equal(actual, expected, path=''):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), path + ' keys')
        for key in expected:
            equal(actual[key], expected[key], path + '/' + str(key))
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), path + ' length')
        for index, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, path + '/' + str(index))
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and math.isclose(actual, expected, abs_tol=2e-13, rel_tol=2e-13), path + ' float')
    else:
        require(actual == expected, path + ' value')


def state_from_saved(details, image):
    saved = details['references']['r102']['reference']['one2one']
    result = saved['per_image'][image]
    matches = {r['gold_index']: r['prediction_index'] for r in result['matches']}
    cats = ['matched' if j in matches.values() else 'other' for j in range(result['prediction_count'])]
    owners = {}
    for item in saved['duplicate_owners']:
        if item['image'] == image:
            cats[item['prediction_index']] = 'duplicate'
            owners[str(item['prediction_index'])] = [int(rid.split('/R')[1]) - 1 for rid in item['matched_reference_owners']]
    return {'matches': sorted([list(x) for x in matches.items()]), 'categories': cats,
            'duplicate_owners': owners, 'unmatched_gold_indices': result['unmatched_gold_indices']}


def main():
    plan = read(ROOT / 'sensitivity-independent-review-plan.json')
    require(plan['selected_reference_ids'] == SELECTED, 'frozen review selection')
    require(plan['maximum_new_matching_replays'] == 675, 'new replay cap')
    details = read(RETURNED / 'evaluation/details.json.gz')
    refs = load_references(read(RETURNED / 'references/r102/manifest.json'))
    nominal_file = read(SENS / 'sensitivity-nominal.json')
    summary = read(SENS / 'sensitivity-summary.json')
    summaries = {r['reference_id']: r for r in read(SENS / 'sensitivity-reference-summary.json')['references']}
    nominal_states = {image: state_from_saved(details, image) for image in refs}
    for image, state in nominal_states.items():
        equal({k: nominal_file['per_image'][image][k] for k in state}, state, 'nominal saved identity ' + image)
    expected_counts = summary['nominal_counts']
    require(expected_counts == {'duplicate_fp': 2, 'fn': 8, 'fp': 28, 'gold_count': 658, 'other_fp': 26, 'prediction_count': 678, 'tp': 650}, 'nominal totals')
    predictions = details['predictions']['reference']['one2one']
    anchors = details['final_anchor_ids']['reference']['one2one']
    base_iou = {im: iou_matrix(predictions[im], refs[im]) for im in refs}
    offsets = list(itertools.product([-1, 0, 1], repeat=4))
    extras = {(r['image'], r['prediction_index']): r for r in details['references']['r102']['reference']['one2one']['unmatched']}
    extra_stats = {key: {'weighted': collections.Counter(), 'unique': collections.Counter(), 'changed': set()} for key in extras}
    aggregate = collections.Counter()
    global_ranges = {k: [v, v] for k, v in expected_counts.items()}
    selected_replay_counts, rows_checked, changed_sets = {}, [], collections.defaultdict(list)
    replay_count = 0
    max_iou_difference = 0.
    with gzip.open(SENS / 'sensitivity-all-cases.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            rid, image, gi = row['reference_id'], row['image'], row['reference_index']
            gold, pred = refs[image], predictions[image]
            original, baseline = gold[gi], nominal_states[image]
            original_matches = dict(baseline['matches'])
            require(original['id'] == rid and original['bbox_xyxy'] == row['nominal_bbox_xyxy'], 'reference identity')
            require(len(row['grid_mappings']) == 81, 'grid size')
            expected_variants, lookup = [], {}
            clipped_count = valid_count = 0
            for k, delta in enumerate(offsets):
                displaced = [v + change for v, change in zip(original['bbox_xyxy'], delta)]
                box = [min(max(v, 0.), limit) for v, limit in zip(displaced, [1280., 720., 1280., 720.])]
                clipped = box != displaced
                valid = box[2] > box[0] and box[3] > box[1]
                mapping = row['grid_mappings'][k]
                require(mapping['grid_index'] == k and mapping['offsets_px'] == list(delta), 'grid order')
                require(mapping['bbox_xyxy'] == box and mapping['was_clipped'] == clipped and mapping['valid'] == valid, 'grid geometry')
                clipped_count += clipped
                valid_count += valid
                if valid:
                    key = tuple(box)
                    if key not in lookup:
                        lookup[key] = len(expected_variants)
                        expected_variants.append({'bbox_xyxy': box, 'grid_indices': []})
                    vi = lookup[key]
                    expected_variants[vi]['grid_indices'].append(k)
                    require(mapping['variant_index'] == vi and mapping['invalid_reason'] is None, 'dedup mapping')
                else:
                    require(mapping['variant_index'] is None, 'invalid mapping')
            variants = row['unique_valid_variants']
            require(len(variants) == len(expected_variants), 'dedup count')
            aggregate.update(gridpoints=81, valid=valid_count, clipped=clipped_count, variants=len(variants), references=1)
            state_hist, unique_hist = collections.Counter(), collections.Counter()
            category_hist = [collections.Counter() for _ in pred]
            overlap_min, overlap_max = np.ones(len(pred)), np.zeros(len(pred))
            eligible = np.zeros(len(pred), dtype=np.int64)
            altered_refs, altered_outputs = set(), set()
            any_detection = False
            selected_detection = selected_rep = selected_switch = False
            ranges = {k: [v, v] for k, v in expected_counts.items()}
            zero_same = None
            local_replays = 0
            for vi, (variant, expected_variant) in enumerate(zip(variants, expected_variants)):
                require(variant['variant_index'] == vi and variant['bbox_xyxy'] == expected_variant['bbox_xyxy'] and variant['grid_indices'] == expected_variant['grid_indices'], 'unique variant mapping')
                count = len(variant['grid_indices'])
                modified = dict(original, bbox_xyxy=variant['bbox_xyxy'])
                overlap = iou_matrix(pred, [modified])[:, 0]
                require(np.allclose(overlap, variant['selected_reference_prediction_ious'], atol=2e-13, rtol=2e-13), 'all selected IoUs')
                max_iou_difference = max(max_iou_difference, float(np.max(np.abs(overlap - variant['selected_reference_prediction_ious']), initial=0)))
                matrix = base_iou[image].copy()
                matrix[:, gi] = overlap
                state = variant['matching']
                matches = dict(state['matches'])
                require(len(matches) == len(state['matches']) == len(set(matches.values())), 'injective matches')
                require(all(0 <= j < len(gold) and 0 <= pi < len(pred) and matrix[pi, j] >= .5 and pred[pi]['class_id'] == gold[j]['class_id'] for j, pi in matches.items()), 'matched-edge validity')
                cats = ['matched' if pi in matches.values() else 'other' for pi in range(len(pred))]
                owners = {}
                for pi in range(len(pred)):
                    if cats[pi] == 'matched':
                        continue
                    own = [j for j in sorted(matches) if matrix[pi, j] >= .5 and pred[pi]['class_id'] == gold[j]['class_id']]
                    if own:
                        cats[pi] = 'duplicate'
                        owners[str(pi)] = own
                equal(state['categories'], cats, 'category support')
                equal(state['duplicate_owners'], owners, 'duplicate owners')
                equal(state['unmatched_gold_indices'], [j for j in range(len(gold)) if j not in matches], 'missing complement')
                expected_order = sorted(matches.values(), key=lambda pi: (-pred[pi]['confidence'], pi))
                equal(variant['match_iou_prediction_order'], expected_order, 'match order')
                inverse = {pi: j for j, pi in matches.items()}
                equal(variant['match_ious'], [float(matrix[pi, inverse[pi]]) for pi in expected_order], 'all match IoUs')
                if rid in SELECTED:
                    require(replay_count < 675, 'independent replay budget')
                    varied = gold[:gi] + [modified] + gold[gi + 1:]
                    independent, independent_cats, independent_owners, _ = independent_match(pred, varied)
                    replay_count += 1
                    local_replays += 1
                    equal(state['matches'], sorted([list(x) for x in independent.items()]), 'independent greedy matches')
                    equal(cats, independent_cats, 'independent greedy categories')
                    equal(owners, {str(k): v for k, v in independent_owners.items()}, 'independent owners')
                selected_pi = matches.get(gi)
                require(variant['selected_reference_prediction_index'] == selected_pi, 'selected index')
                require(variant['selected_reference_anchor'] == (anchors[image][selected_pi] if selected_pi is not None else None), 'selected anchor')
                label = 'missed' if selected_pi is None else f'A{anchors[image][selected_pi]}:P{selected_pi}'
                state_hist[label] += count
                unique_hist[label] += 1
                selected_detection |= (selected_pi is None) != (gi not in original_matches)
                selected_rep |= selected_pi != original_matches.get(gi)
                selected_switch |= selected_pi is not None and gi in original_matches and selected_pi != original_matches[gi]
                changes = [j for j in range(len(gold)) if matches.get(j) != original_matches.get(j)]
                changed_cats = [pi for pi in range(len(pred)) if cats[pi] != baseline['categories'][pi]]
                equal(variant['changed_reference_indices'], changes, 'changed references')
                equal(variant['changed_output_category_indices'], changed_cats, 'changed output categories')
                altered_refs.update(changes)
                altered_outputs.update(changed_cats)
                any_detection |= any((j in matches) != (j in original_matches) for j in changes)
                image_counts = {'tp': len(matches), 'fn': len(gold) - len(matches), 'fp': len(pred) - len(matches),
                                'duplicate_fp': cats.count('duplicate'), 'other_fp': cats.count('other'),
                                'gold_count': len(gold), 'prediction_count': len(pred)}
                equal(variant['image_counts'], image_counts, 'image counts')
                base_counts = nominal_file['per_image'][image]['counts']
                whole = {k: expected_counts[k] - base_counts[k] + image_counts[k] for k in COUNT_KEYS}
                equal(variant['whole_cohort_counts'], whole, 'whole counts')
                for key, value in whole.items():
                    ranges[key] = [min(ranges[key][0], value), max(ranges[key][1], value)]
                    global_ranges[key] = [min(global_ranges[key][0], value), max(global_ranges[key][1], value)]
                for pi, category in enumerate(cats):
                    category_hist[pi][category] += count
                    if (image, pi) in extras:
                        extra_stats[image, pi]['weighted'][category] += count
                        extra_stats[image, pi]['unique'][category] += 1
                        if category != extras[image, pi]['category']:
                            extra_stats[image, pi]['changed'].add(rid)
                overlap_min = np.minimum(overlap_min, overlap)
                overlap_max = np.maximum(overlap_max, overlap)
                eligible += count * (overlap >= .5)
                if 40 in variant['grid_indices']:
                    zero_same = state == baseline
            expected_summary = {'reference_id': rid, 'image': image, 'reference_index': gi,
                'known_corners': original['known_corners'], 'nominal_bbox_xyxy': original['bbox_xyxy'],
                'nominal_detected': gi in original_matches, 'nominal_prediction_index': original_matches.get(gi),
                'nominal_anchor': anchors[image][original_matches[gi]] if gi in original_matches else None,
                'nominal_box_outside_image': row['grid_mappings'][40]['bbox_xyxy'] != original['bbox_xyxy'],
                'clipped_zero_offset_matching_equals_nominal': zero_same,
                'valid_gridpoints': valid_count, 'invalid_gridpoints': 81 - valid_count, 'unique_valid_variants': len(variants),
                'clipped_gridpoints': clipped_count, 'selected_reference_state_grid_counts': dict(state_hist),
                'selected_reference_state_unique_counts': dict(unique_hist),
                'selected_detection_stable': not selected_detection,
                'selected_representative_stable_including_missing': not selected_rep,
                'selected_matched_to_matched_representative_switch': selected_switch,
                'any_image_reference_detection_changed': any_detection,
                'any_image_reference_representative_changed': bool(altered_refs),
                'any_image_output_category_changed': bool(altered_outputs),
                'affected_reference_ids': [f'{image}/R{j + 1:03d}' for j in sorted(altered_refs)],
                'affected_output_category_indices': sorted(altered_outputs),
                'whole_cohort_count_ranges_including_nominal': ranges,
                'all_image_prediction_overlap_and_category_summaries': [
                    {'prediction_index': pi, 'anchor': anchors[image][pi], 'nominal_category': baseline['categories'][pi],
                     'category_grid_counts': dict(category_hist[pi]), 'nominal_reference_iou': float(base_iou[image][pi, gi]),
                     'grid_reference_iou_range': [float(overlap_min[pi]), float(overlap_max[pi])],
                     'eligible_gridpoints': int(eligible[pi])} for pi in range(len(pred))]}
            equal(summaries[rid], expected_summary, 'entire per-reference summary ' + rid)
            for key, flag in [('selected_detection', selected_detection), ('selected_rep', selected_rep), ('selected_switch', selected_switch),
                              ('any_detection', any_detection), ('any_rep', bool(altered_refs)), ('any_category', bool(altered_outputs))]:
                if flag:
                    changed_sets[key].append(rid)
            if local_replays:
                selected_replay_counts[rid] = local_replays
                (ROOT / 'sensitivity-independent-review-progress.json').write_text(json.dumps({'new_matching_calls': replay_count, 'completed_selected_references': selected_replay_counts}, indent=2) + '\n')
            rows_checked.append(rid)
    require(replay_count == 675 and set(selected_replay_counts) == set(SELECTED), 'declared rematching selection')
    require(aggregate == {'gridpoints': 53298, 'valid': 53298, 'clipped': 1143, 'variants': 52515, 'references': 658}, 'all grid aggregate')
    for key, changed_key in [('selected_reference_detection_changes', 'selected_detection'),
                             ('selected_reference_representative_changes_including_missing', 'selected_rep'),
                             ('selected_matched_to_matched_representative_switches', 'selected_switch'),
                             ('perturbation_reference_ids_causing_any_image_detection_change', 'any_detection'),
                             ('perturbation_reference_ids_causing_any_image_representative_change', 'any_rep'),
                             ('perturbation_reference_ids_causing_any_output_category_change', 'any_category')]:
        equal(summary[key], changed_sets[changed_key], key)
    equal(summary['whole_cohort_counts_ranges_across_separate_one_reference_scenarios'], global_ranges, 'global ranges')
    for row in summary['all_28_original_extras']:
        stats = extra_stats[row['image'], row['prediction_index']]
        equal(row['category_grid_counts'], dict(stats['weighted']), 'all extras weighted')
        equal(row['category_unique_variant_counts'], dict(stats['unique']), 'all extras unique')
        equal(row['changed_by_reference_ids'], sorted(stats['changed']), 'all extras affected refs')
        require(row['gridpoint_denominator'] == sum(stats['weighted'].values()), 'extra denominator')
        require(row['category_stable_under_any_one_reference_grid'] == (not stats['changed']), 'extra stability')
    for focus in summary['original_duplicate_owner_focus']:
        rid = focus['reference_id']
        refsummary = summaries[rid]
        duplicate = next(r for r in refsummary['all_image_prediction_overlap_and_category_summaries'] if r['anchor'] == focus['nominal_duplicate_anchor'])
        equal(focus['duplicate'], duplicate, 'duplicate focus join')
        require(focus['reference_detected_every_valid_gridpoint'] and focus['matched_representative_stable'], 'duplicate owner stability')
        image = refsummary['image']
        a = anchors[image].index(focus['nominal_duplicate_anchor'])
        b = anchors[image].index(focus['nominal_matched_anchor'])
        equal(focus['unchanged_mutual_prediction_iou'], float(iou_matrix([predictions[image][a]], [predictions[image][b]])[0, 0]), 'unchanged mutual IoU')
    receipt = {'schema': 'r109-independent-sensitivity-review-v1', 'status': 'pass',
        'reviewer_script_sha256': digest(__file__), 'plan_sha256': digest(ROOT / 'sensitivity-independent-review-plan.json'),
        'source_protocol_sha256': digest(SENS / 'sensitivity-protocol.json'),
        'source_archive_sha256': digest(SENS / 'sensitivity-all-cases.jsonl.gz'),
        'source_reference_summary_sha256': digest(SENS / 'sensitivity-reference-summary.json'),
        'source_summary_sha256': digest(SENS / 'sensitivity-summary.json'),
        'all_reference_rows_checked': len(rows_checked), 'all_gridpoint_mappings_checked': aggregate['gridpoints'],
        'all_unique_stored_state_invariants_and_IoUs_checked': aggregate['variants'],
        'all_per_reference_summaries_reconstructed': len(rows_checked), 'all_original_extra_histograms_reconstructed': len(extra_stats),
        'independent_greedy_matching_replays': replay_count, 'replayed_unique_states_by_reference': selected_replay_counts,
        'maximum_IoU_absolute_difference': max_iou_difference,
        'budget': {'production': 52535, 'inventory_including_failed_attempt': 75, 'independent_grid': replay_count,
                   'combined': 52535 + 75 + replay_count, 'maximum': 53318, 'unused': 53318 - 52535 - 75 - replay_count},
        'findings': [], 'confirmed_detection_sensitive_references': changed_sets['selected_detection'],
        'confirmed_duplicate_focus': summary['original_duplicate_owner_focus'],
        'limitations': ['Full greedy matching was independently rerun only for the675 predeclared unique grid states; all other stored states received invariant, IoU and accounting verification.',
                       'The selected reference IDs were fixed for this verification after production results were available; this is an audit, not a blinded discovery experiment.',
                       'One-pixel perturbations are sensitivity scenarios, not measured annotation uncertainty or permission to change reference boxes.',
                       'Changing duplicate versus other categories does not remove an output. Changing match eligibility does not create a new prediction.',
                       'No model calls, suppression runs, changed predictions or changed saved reference labels.']}
    output = ROOT / 'sensitivity-independent-review.json'
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(output), 'sha256': digest(output), 'grid_mappings': aggregate['gridpoints'],
                      'stored_states': aggregate['variants'], 'independent_replays': replay_count, 'combined_budget_used': 52535 + 75 + replay_count}))


if __name__ == '__main__':
    main()
