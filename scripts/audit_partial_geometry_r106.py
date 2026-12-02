#!/usr/bin/env python3
"""Describe R104 dense geometry and scores for the entire fixed R102 cohort.

This is a saved-array diagnostic, not a new prediction rule or training study.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from audit_initialization_cases_r105 import (
    box_iou_many, dense_boxes, identity, load, parse_pose_labels, report, sha,
)
from pose_scoring import _box_iou

RESULT = 'e6a08a907bf674f25ede7ee793621e5311230297'
SOURCE = '007cecb6e3918b1a1299c31a647648915aa2f0e0'
AUDIT_SOURCE = '3d22a96d4764469fa3b712519e717a374642239a'
ROLES = ('reference', 'candidate')
HEADS = ('one2one', 'one2many')
INPUTS = {
    'staging.json': '0dc05dc79a7b877cbb26925067fd95db5fad00d9ad758a060292fc056565edca',
    'evaluation/summary.json': '94add1259a806f81939fca7ba1e29c115a9cac49073e707f38fee5e8fb3e2226',
    'evaluation/native-stage-arrays.npz': 'c4c260a06f042aab9e6eaefe8ce92055d96437397c0c3a972e6c37e2ae6a5270',
    'evaluation/details.json.gz': '1d07bb3aec86c9b4e39730fcbf4a3f9fb563b24a8036100a14e9a37cf5d5acac',
    'evaluation/traces.json': '550ab3eb87d5be07ad0d9a252b5ded29d823dce7de1655fbb7e6586af3e8c7cf',
    'references/r102/manifest.json': 'd3d5c1b57cda17f6d39564c2d86daef6c8432f1bfd7e8d093c4813294a093d00',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def save_packed(path, value):
    data = json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    path.write_bytes(gzip.compress(data, mtime=0))


def protocol():
    return {
        'schema': 'r106-full-cohort-geometry-protocol-v1',
        'reference': 'R102; 658 references on the same 20 development images',
        'groups': {
            'corner_availability': '0 known, 1 known, 2 known; partial means fewer than 2 known',
            'partial_short_box_side_px': ['<16', '[16,32)', '>=32'],
            'size_bin_rounding': 'Round the short box side to 0.001px only for bin membership, so normalized-label rounding does not put nominal 16px/32px boxes below their boundary; raw dimensions remain in the ledger',
            'partial_boundary': 'Any reference box side within 0.001px of an image boundary, allowing normalized-label rounding',
        },
        'fixed_eligible_score_bands': ['[0,0.01]', '(0.01,0.05]', '(0.05,0.20]', '(0.20,0.25]', '(0.25,1]'],
        'geometry_eligibility': 'Mapped/clipped box IoU >= 0.50 with the reference; all 19320 dense boxes inspected',
        'operating_score': 'Strictly > 0.25; never varied',
        'local_inadequate_box': 'IoU >=0.25 and <0.50; this reference is its maximum-IoU reference in the same image; ties use the lowest reference index',
        'rank_comparison': 'Compare the highest score among local inadequate boxes with the highest score among eligible boxes; no correction to outputs',
        'retained_association': 'A final unmatched nonduplicate box with this reference as maximum-overlap reference and IoU in [0.25,0.50)',
        'controls': 'All 583 complete-corner and all detected partial references remain in the cohort; no hand-picked control exclusion',
        'paired_comparisons': ['Generic minus supplied at each head', 'One-to-many minus one-to-one within each initializer'],
        'selection_ties': 'Highest value, then lowest dense anchor index',
        'scope': 'Retrospective descriptive development analysis; definitions written before computing this full-cohort profile',
        'no_threshold_sweep': True,
        'no_model_calls': True,
        'no_annotation_edits': True,
        'no_operational_rule_change': True,
    }


def score_band(value):
    if value is None:
        return 'no_eligible_geometry'
    for edge, label in ((.01, '[0,0.01]'), (.05, '(0.01,0.05]'), (.20, '(0.05,0.20]'), (.25, '(0.20,0.25]')):
        if value <= edge:
            return label
    return '(0.25,1]'


def describe(values):
    array = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(array):
        return {'count': 0}
    return {'count': len(array), 'minimum': float(array.min()),
            'p10': float(np.quantile(array, .1)), 'median': float(np.median(array)),
            'p90': float(np.quantile(array, .9)), 'maximum': float(array.max())}


def select_max(indices, values):
    return int(indices[np.argmax(values[indices])]) if len(indices) else None


def descriptor(index, boxes, scores, overlaps, target_area, eligible_box=None):
    if index is None:
        return None
    box = boxes[index]
    result = {'anchor': int(index), 'score': float(scores[index]), 'reference_iou': float(overlaps[index]),
              'box_area_over_reference_area': float(np.maximum(0, box[2:] - box[:2]).prod() / target_area)}
    if eligible_box is not None:
        result['iou_with_highest_score_eligible_box'] = _box_iou(box.tolist(), eligible_box.tolist())
    return result


def summarize(records, role, head):
    observations = [r['outputs'][role][head] for r in records]
    scores = [r['highest_score_eligible']['score'] if r['highest_score_eligible'] else None for r in observations]
    return {
        'references': len(records),
        'detected': sum(r['detected'] for r in observations),
        'missed': sum(not r['detected'] for r in observations),
        'no_eligible_dense_box': sum(r['highest_score_eligible'] is None for r in observations),
        'eligible_score_bands': dict(Counter(score_band(v) for v in scores)),
        'highest_eligible_score': describe(scores),
        'maximum_dense_iou': describe([r['maximum_iou_dense']['reference_iou'] for r in observations]),
        'local_inadequate_box_outranks_all_eligible': sum(r['local_inadequate_outranks_all_eligible'] for r in observations),
        'retained_associated_inadequate_output': sum(bool(r['retained_associated_inadequate_outputs']) for r in observations),
        'missed_with_retained_associated_inadequate_output': sum(not r['detected'] and bool(r['retained_associated_inadequate_outputs']) for r in observations),
        'missed_reference_ids': [r['reference_id'] for r in records if not r['outputs'][role][head]['detected']],
    }


def comparison(records, left, right):
    a = {r['reference_id']: r['outputs'][left[0]][left[1]] for r in records}
    b = {r['reference_id']: r['outputs'][right[0]][right[1]] for r in records}
    changes = []
    for key in a:
        av, bv = a[key]['highest_score_eligible'], b[key]['highest_score_eligible']
        changes.append({'reference_id': key,
            'maximum_eligible_score_delta': None if av is None or bv is None else bv['score'] - av['score'],
            'maximum_dense_iou_delta': b[key]['maximum_iou_dense']['reference_iou'] - a[key]['maximum_iou_dense']['reference_iou'],
            'left_detected': a[key]['detected'], 'right_detected': b[key]['detected']})
    return {'left': list(left), 'right': list(right), 'references': len(records),
        'gained': [k for k in a if not a[k]['detected'] and b[k]['detected']],
        'lost': [k for k in a if a[k]['detected'] and not b[k]['detected']],
        'maximum_eligible_score_delta': describe([r['maximum_eligible_score_delta'] for r in changes]),
        'maximum_dense_iou_delta': describe([r['maximum_dense_iou_delta'] for r in changes]),
        'score_increases': sum(r['maximum_eligible_score_delta'] is not None and r['maximum_eligible_score_delta'] > 0 for r in changes),
        'score_decreases': sum(r['maximum_eligible_score_delta'] is not None and r['maximum_eligible_score_delta'] < 0 for r in changes)}


def plot_head_scores(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.6, 5.5), dpi=160)
    figure.subplots_adjust(left=.08, right=.98, top=.82, bottom=.24, wspace=.26)
    figure.suptitle('Supplied start: eligible-box scores differ between output heads', fontsize=14, y=.96)
    for axis, complete in zip(axes, (False, True)):
        group = [r for r in records if (r['known_corners'] == 2) == complete]
        x = [r['outputs']['reference']['one2one']['highest_score_eligible']['score'] for r in group]
        y = [r['outputs']['reference']['one2many']['highest_score_eligible']['score'] for r in group]
        increases = sum(b > a for a, b in zip(x, y))
        decreases = sum(b < a for a, b in zip(x, y))
        axis.scatter(x, y, s=17 if complete else 25, c='0.25', alpha=.50 if complete else .7,
                     edgecolors='none', zorder=3)
        axis.plot([0, 1], [0, 1], linestyle='--', color='0.45', linewidth=1)
        axis.axvline(.25, color='0.65', linestyle=':', linewidth=1)
        axis.axhline(.25, color='0.65', linestyle=':', linewidth=1)
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel='One-to-one highest eligible score',
                 ylabel='One-to-many highest eligible score', aspect='equal')
        axis.grid(alpha=.12)
        label = '2 known corners' if complete else 'Fewer than 2 known corners'
        axis.set_title(f'{label}: {len(group)} fronts\n{increases} increase; {decreases} decrease', fontsize=11)
    figure.text(.5, .10, 'Each point is the same reference in both heads. Dashed: equal scores. Dotted: score cutoff 0.25.',
                ha='center', fontsize=9)
    figure.text(.5, .055, 'Eligibility uses reference IoU >= 0.50 over all saved dense boxes; this is a diagnostic, not an output rule.',
                ha='center', fontsize=9)
    figure.savefig(output / 'geometry-head-score-comparison.png', facecolor='white')
    plt.close(figure)


def training_visibility(returned):
    """Count annotation flags only, without pixels, image-size or material-area assumptions."""
    staging = load(returned / 'staging.json')
    for relative, expected in staging['provenance_sha256'].items():
        require(sha(returned / 'inputs' / relative) == expected, 'Training provenance differs: ' + relative)
    by_role, hashes = {}, {}
    for role in ROLES:
        rows = [r for r in staging['roles'][role] if r['split'] == 'train']
        require(len(rows) == 142 and len({r['id'] for r in rows}) == 142, 'Training cohort size differs')
        counts, images_by_count, partial_images, empty = Counter(), {i: [] for i in range(3)}, [], []
        hashes[role] = {}
        for item in rows:
            path = returned / 'datasets' / role / item['label']
            require(sha(path) == item['label_sha256'], 'Training label differs: ' + role + '/' + item['id'])
            hashes[role][item['id']] = item['label_sha256']
            present = set()
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                values = [float(v) for v in line.split()]
                require(len(values) == 11 and values[7] in (0, 2) and values[10] in (0, 2), 'Training visibility format differs')
                known = int(values[7] == 2) + int(values[10] == 2)
                counts[known] += 1
                present.add(known)
            if not present:
                empty.append(item['id'])
            for known in present:
                images_by_count[known].append(item['id'])
            if 0 in present or 1 in present:
                partial_images.append(item['id'])
        by_role[role] = {'images': len(rows), 'fronts': sum(counts.values()),
            'fronts_by_known_corner_count': {str(k): counts[k] for k in range(3)},
            'known_corners': counts[1] + 2 * counts[2], 'partial_fronts': counts[0] + counts[1],
            'empty_images': len(empty), 'images_with_at_least_one_partial_front': len(partial_images),
            'images_with_at_least_one_front_by_known_corner_count': {str(k): len(images_by_count[k]) for k in range(3)}}
    require(by_role['reference'] == by_role['candidate'] and hashes['reference'] == hashes['candidate'], 'Training arms have different visibility cohorts')
    require(by_role['reference']['fronts'] == 3999 and by_role['reference']['known_corners'] == 7259, 'Training totals differ')
    record = {**by_role['reference'], 'scope': 'One shared training cohort; two byte-identical arm copies verified',
        'limits': 'Annotation-flag counts do not prove sufficient independent captures or coverage of the development failures\' visual and occlusion patterns.'}
    validation = {'staging_sha256': INPUTS['staging.json'], 'provenance_sha256': staging['provenance_sha256'],
        'label_files_verified': 284, 'roles_verified': list(ROLES), 'shared_training_label_sha256': hashes['reference']}
    return record, validation


def audit(root, returned, output):
    output.mkdir(parents=True, exist_ok=True)
    save(output / 'geometry-protocol.json', protocol())
    for path, expected in INPUTS.items():
        require(sha(returned / path) == expected, 'Returned input hash differs: ' + path)
    helper = root / 'scripts/audit_initialization_cases_r105.py'
    expected_helper = hashlib.sha256(subprocess.check_output(['git', 'show', AUDIT_SOURCE + ':scripts/audit_initialization_cases_r105.py'], cwd=root)).hexdigest()
    require(sha(helper) == expected_helper, 'Inherited audited geometry helper changed')
    summary = load(returned / 'evaluation/summary.json')
    require(summary['staging_sha256'] == INPUTS['staging.json'], 'Summary staging binding differs')
    train_visibility, train_validation = training_visibility(returned)
    details = load(returned / 'evaluation/details.json.gz')
    traces = load(returned / 'evaluation/traces.json')
    manifest = load(returned / 'references/r102/manifest.json')
    require(summary['source'] == SOURCE, 'Executed source differs')
    gold, label_hashes = {}, {}
    for image, item in sorted(manifest['files'].items()):
        path = returned / 'references/r102' / item['path']
        require(sha(path) == item['sha256'], 'Reference label differs: ' + image)
        label_hashes[image] = item['sha256']
        gold[image] = parse_pose_labels(path.read_text(), 1280, 720, image)

    records = {}
    for image, targets in gold.items():
        for index, target in enumerate(targets):
            box = target['bbox_xyxy']
            width, height = box[2] - box[0], box[3] - box[1]
            short_side = min(width, height)
            bin_side = round(short_side, 3)
            known = [i for i, p in enumerate(target['keypoints']) if p[2] == 2]
            edges = [name for name, value in (('left', box[0] <= .001), ('top', box[1] <= .001),
                     ('right', box[2] >= 1280 - .001), ('bottom', box[3] >= 720 - .001)) if value]
            key = identity(image, index)
            records[key] = {'reference_id': key, 'image': image, 'known_corners': len(known), 'known_slots': known,
                'box_xyxy': box, 'box_width_px': width, 'box_height_px': height, 'box_short_side_px': short_side,
                'box_area_px2': width * height, 'boundary_edges': edges,
                'short_side_for_grouping_px': bin_side,
                'short_side_group': '<16' if bin_side < 16 else '[16,32)' if bin_side < 32 else '>=32',
                'outputs': {role: {} for role in ROLES}}
    require(len(records) == 658, 'Reference count differs')
    require(Counter(r['known_corners'] for r in records.values()) == {0: 17, 1: 58, 2: 583}, 'Corner group counts differ')

    replayed = []
    for role in ROLES:
        for head in HEADS:
            values, images, cases = report(gold, details['predictions'][role][head])
            values['detection'].pop('endpoint_errors_px', None)
            recorded = summary['measurement']['references']['r102'][role][head]
            require(values['detection'] == recorded['detection'] and values['pairs'] == recorded['pairs'], 'Baseline aggregate scoring differs')
            require(images == details['references']['r102'][role][head]['per_image'], 'Baseline image scoring differs')
            replayed.append({'role': role, 'head': head, 'detection': values['detection'], 'pairs': values['pairs']})
    cases = {(role, head): {r['reference_id']: r for r in details['references']['r102'][role][head]['cases']}
             for role in ROLES for head in HEADS}

    with np.load(returned / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        require(len(arrays.files) == 400 and len(traces) == 80, 'Native stage inventory differs')
        for trace in traces:
            role, head, image = trace['role'], trace['head'], trace['image_id']
            decoded = arrays[trace['array_prefix'] + '/decoded']
            require(hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256'], 'Decoded array hash differs')
            require(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(), 'Dense array contract differs')
            if not gold[image]:
                continue
            _, boxes = dense_boxes(decoded, head)
            scores = decoded[0, 4]
            require(bool(((scores >= 0) & (scores <= 1)).all()), 'Dense score range differs')
            overlaps = np.stack([box_iou_many(boxes, target['bbox_xyxy']) for target in gold[image]])
            nearest = overlaps.argmax(axis=0)
            associated = {i: [] for i in range(len(gold[image]))}
            for extra in details['references']['r102'][role][head]['unmatched']:
                if extra['image'] != image or extra['category'] != 'other':
                    continue
                candidate = extra['prediction']
                ivals = [_box_iou(candidate['bbox_xyxy'], g['bbox_xyxy']) for g in gold[image]]
                owner = int(np.argmax(ivals))
                if .25 <= ivals[owner] < .5:
                    associated[owner].append({'anchor': extra['anchor'], 'score': candidate['confidence'],
                        'reference_iou': ivals[owner], 'box_xyxy': candidate['bbox_xyxy']})
            for index, target in enumerate(gold[image]):
                key = identity(image, index)
                row = records[key]
                ious = overlaps[index]
                eligible = np.flatnonzero(ious >= .5)
                best = select_max(eligible, scores)
                maximum_iou = int(np.argmax(ious))
                local = np.flatnonzero((ious >= .25) & (ious < .5) & (nearest == index))
                inadequate = select_max(local, scores)
                case = cases[(role, head)][key]
                eligible_desc = descriptor(best, boxes, scores, ious, row['box_area_px2'])
                inadequate_desc = descriptor(inadequate, boxes, scores, ious, row['box_area_px2'], boxes[best] if best is not None else None)
                if best is not None:
                    require(abs(_box_iou(boxes[best].tolist(), target['bbox_xyxy']) - float(ious[best])) < 1e-12, 'Independent scalar overlap differs')
                row['outputs'][role][head] = {
                    'detected': case['detected'], 'matched_anchor': case['anchor'],
                    'eligible_dense_boxes': len(eligible),
                    'eligible_dense_boxes_above_cutoff': int(np.count_nonzero(scores[eligible] > .25)),
                    'highest_score_eligible': eligible_desc,
                    'maximum_iou_dense': descriptor(maximum_iou, boxes, scores, ious, row['box_area_px2']),
                    'highest_score_local_inadequate': inadequate_desc,
                    'local_inadequate_outranks_all_eligible': bool(inadequate is not None and best is not None and scores[inadequate] > scores[best]),
                    'retained_associated_inadequate_outputs': associated[index],
                }

    ordered = [records[k] for k in sorted(records)]
    require(all(len(r['outputs'][role]) == 2 for r in ordered for role in ROLES), 'Output cohort incomplete')
    cohorts = {'all': ordered,
        'partial': [r for r in ordered if r['known_corners'] < 2],
        'known0': [r for r in ordered if r['known_corners'] == 0],
        'known1': [r for r in ordered if r['known_corners'] == 1],
        'complete': [r for r in ordered if r['known_corners'] == 2]}
    for group in ('<16', '[16,32)', '>=32'):
        cohorts['partial_short_side_' + group] = [r for r in cohorts['partial'] if r['short_side_group'] == group]
    for boundary in (False, True):
        cohorts['partial_boundary_' + str(boundary).lower()] = [r for r in cohorts['partial'] if bool(r['boundary_edges']) == boundary]
    result = {'schema': 'r106-full-cohort-geometry-summary-v1', 'status': 'completed',
        'training_visibility': train_visibility,
        'groups': {group: {role: {head: summarize(rows, role, head) for head in HEADS} for role in ROLES}
                   for group, rows in cohorts.items()},
        'paired': {group: {
            'initialization_one2one': comparison(rows, ('reference', 'one2one'), ('candidate', 'one2one')),
            'initialization_one2many': comparison(rows, ('reference', 'one2many'), ('candidate', 'one2many')),
            'supplied_head': comparison(rows, ('reference', 'one2one'), ('reference', 'one2many')),
            'generic_head': comparison(rows, ('candidate', 'one2one'), ('candidate', 'one2many'))}
            for group, rows in cohorts.items() if group in ('partial', 'complete')},
        'partial_reference_ids': [r['reference_id'] for r in cohorts['partial']],
        'limits': ['Reference-box dimensions are not measured visible-material area or occlusion fraction.',
                   'Maximum-IoU association is not physical ownership; low-IoU predictions may concern neighboring material.',
                   'All size, corner and boundary comparisons are descriptive and confounded; no causal or independent-image claim.',
                   'Dense score bands are not calibrated existence probabilities or operational threshold proposals.',
                   'The same 20 development photographs and one seed underlie every comparison.'],
        'new_model_deserializations': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'annotation_edits': 0, 'operational_rule_changes': 0}
    # Cross-check every prior missed-reference score against the published R105 ledger.
    old = load(root / 'docs/thesis/evidence/initialization-return-r105/cases-stage-ledger.json')
    prior_comparisons = 0
    for entry in old:
        row = records[entry['reference_id']]['outputs'][entry['role']][entry['head']]
        require(row['detected'] == entry['detected'], 'Prior detected identity differs')
        require(abs(row['highest_score_eligible']['score'] - entry['maximum_eligible_score']) < 1e-12, 'Prior eligible score differs')
        prior_comparisons += 1
    save_packed(output / 'geometry-ledger.json.gz', {'schema': 'r106-full-cohort-geometry-ledger-v1', 'references': ordered})
    save(output / 'geometry-summary.json', result)
    plot_head_scores(ordered, output)
    validation = {'schema': 'r106-full-cohort-geometry-validation-v1', 'status': 'passed',
        'script_sha256': sha(Path(__file__)), 'result_commit': RESULT, 'executed_source': SOURCE,
        'inherited_audit_commit': AUDIT_SOURCE, 'inherited_helper_sha256': expected_helper,
        'inputs_sha256': INPUTS, 'reference_label_sha256': label_hashes,
        'training_visibility_validation': train_validation,
        'decoded_arrays_verified': 80, 'references': 658, 'reference_output_observations': 2632,
        'corner_groups': {'known0': 17, 'known1': 58, 'known2': 583},
        'baseline_replay': replayed, 'published_r105_case_rows_cross_checked': prior_comparisons,
        'scalar_overlap_cross_checks': 2632, 'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
        'new_model_deserializations': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'artifacts': {name: sha(output / name) for name in ('geometry-protocol.json', 'geometry-ledger.json.gz', 'geometry-summary.json', 'geometry-head-score-comparison.png')}}
    save(output / 'geometry-validation.json', validation)
    print(json.dumps({'status': 'passed', 'references': 658, 'observations': 2632,
                      'partial_supplied_one2one': result['groups']['partial']['reference']['one2one']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--return-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = args.output or args.root / 'docs/thesis/evidence/quality-extent-r106'
    audit(args.root.resolve(), args.return_root.resolve(), out.resolve())


if __name__ == '__main__':
    main()
