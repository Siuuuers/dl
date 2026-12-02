#!/usr/bin/env python3
"""Replay R104 saved detections and localize missed-reference stages without inference."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import report
from run_one2one_background_r94 import fixed_suppression
from run_current_heads_r75 import mapped_records

ROLES = ('reference', 'candidate')
HEADS = ('one2one', 'one2many')
REFERENCE = 'r102'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def box_iou_many(boxes, target):
    # Original-image mapped coordinates are float32, reference coordinates float64.
    boxes = np.asarray(boxes, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    inter = np.maximum(0, np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2])).prod(axis=1)
    area = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    other = np.maximum(0, target[2:] - target[:2]).prod()
    return np.divide(inter, area + other - inter, out=np.zeros_like(inter), where=area + other - inter > 0)


def dense_boxes(decoded, head):
    boxes = np.asarray(decoded[0, :4].T, dtype=np.float32).copy()
    if head == 'one2many':
        center, extent = boxes[:, :2].copy(), boxes[:, 2:].copy()
        boxes[:, :2] = center - extent / np.float32(2)
        boxes[:, 2:] = center + extent / np.float32(2)
    original = boxes.copy()
    original[:, [1, 3]] -= np.float32(8)
    original[:, [0, 2]] = np.clip(original[:, [0, 2]], 0, 1280)
    original[:, [1, 3]] = np.clip(original[:, [1, 3]], 0, 720)
    return boxes, original


def native_nms_numpy(boxes, scores):
    """Float32 .001/.70 native one-class NMS reconstruction, checked against saved IDs."""
    pool = np.flatnonzero(scores > np.float32(.001))
    order = pool[np.argsort(-scores[pool], kind='stable')]
    kept, suppressors = [], {}
    while len(order) and len(kept) < 300:
        anchor = int(order[0])
        kept.append(anchor)
        remaining = order[1:]
        if not len(remaining):
            break
        a, b = boxes[anchor], boxes[remaining]
        inter = np.maximum(np.float32(0), np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])).prod(axis=1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area_a + area_b - inter)
        removed = iou > np.float32(.70)
        suppressors.update({int(i): {'anchor': anchor, 'preclip_iou': float(v)}
                            for i, v in zip(remaining[removed], iou[removed])})
        order = remaining[~removed]
    return kept, suppressors, order.tolist() if len(kept) == 300 else []


def identity(image, index):
    return image + '/R' + str(index + 1).zfill(3)


def count_metrics(value):
    d = value['detection']
    return {'misses': d['fn'], 'duplicates': d['duplicate_fp'], 'other_extras': d['other_fp'],
            'all_extras': d['fp'], 'matched': d['tp'], 'fronts': d['gold_count'],
            'within5': value['pairs']['within5'], 'within10': value['pairs']['within10'],
            'complete_pairs': value['pairs']['eligible']}


def linear_soft_nms(records, anchors):
    """One fixed linear rule: decay by 1-IoU above .50 and retain score>.25."""
    scores = [float(r['confidence']) for r in records]
    pending = list(range(len(records)))
    selected, updates = [], []
    while pending:
        best = min(pending, key=lambda i: (-scores[i], i))
        if scores[best] <= .25:
            break
        pending.remove(best)
        selected.append(best)
        for index in pending:
            overlap = _box_iou(records[index]['bbox_xyxy'], records[best]['bbox_xyxy'])
            if overlap > .50:
                before = scores[index]
                scores[index] *= 1 - overlap
                updates.append({'anchor': anchors[index], 'suppressor_anchor': anchors[best],
                    'iou': overlap, 'score_before': before, 'score_after': scores[index]})
    rows = [{**records[i], 'confidence': scores[i]} for i in selected]
    trace = {'selected_native_indices': selected, 'selected_anchor_ids': [anchors[i] for i in selected],
        'all_final_scores': [{'native_index': i, 'anchor': anchors[i], 'original_score': r['confidence'],
                             'decayed_score': scores[i], 'selected': i in selected}
                            for i, r in enumerate(records)], 'decay_updates': updates}
    return rows, trace


def output_diagnostics(gold, native, details, by_case, out):
    protocol = {'schema': 'r105-fixed-output-diagnostics-v1', 'declared_before_execution': True,
        'primary_head': 'one2one', 'roles': list(ROLES), 'reference': 'r102', 'fronts': 658,
        'operating_score_strictly_above': .25, 'matching_iou_inclusive': .50,
        'point_confidence_inclusive': .50, 'complete_pair_denominator': 583,
        'methods': {
            'baseline': 'Original native one2one output plus existing hard postclip NMS IoU>.50.',
            'no_extra_nms': 'Use original native one2one outputs with the extra hard postclip NMS omitted.',
            'linear_soft_nms': 'Replace only the extra hard postclip .50 stage by linear Soft-NMS. Repeatedly select the highest current score, breaking ties by original native index. For remaining boxes with IoU>.50, multiply their score by 1-IoU. Retain selected rows only while current score>.25.',
            'positive_area_only': 'Filter nonpositive-area boxes from the original baseline final outputs. Do not rerun suppression or change scores.',
        },
        'no_threshold_sweep': True, 'no_reference_guided_selection': True,
        'no_cross_head_fusion': True, 'no_model_calls_or_updates': True,
        'motivation': 'The stage audit identifies a genuine supplied-start one2one suppression miss at new_000089/R048. Separately, generic one2one returns two invalid nonpositive-area boxes.'}
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'cases-diagnostic-protocol.json', protocol)
    result = {'schema': 'r105-fixed-output-diagnostics-result-v1', 'protocol': protocol,
              'by_role': {}, 'model_forwards': 0, 'optimizer_updates': 0,
              'annotation_edits': 0, 'automatic_promotion': False}
    soft_traces, invalid_rows = {}, []
    for role in ROLES:
        source = native['predictions'][role]['one2one']
        source_anchors = native['anchor_ids'][role]['one2one']
        baseline = details['predictions'][role]['one2one']
        baseline_anchors = details['final_anchor_ids'][role]['one2one']
        variants = {'baseline': baseline, 'no_extra_nms': source, 'linear_soft_nms': {}, 'positive_area_only': {}}
        maps = {'baseline': baseline_anchors, 'no_extra_nms': source_anchors,
                'linear_soft_nms': {}, 'positive_area_only': {}}
        soft_traces[role] = {}
        for image in gold:
            rows, trace = linear_soft_nms(source[image], source_anchors[image])
            variants['linear_soft_nms'][image] = rows
            maps['linear_soft_nms'][image] = trace['selected_anchor_ids']
            soft_traces[role][image] = trace
            keep = [i for i, p in enumerate(baseline[image])
                    if p['bbox_xyxy'][2] > p['bbox_xyxy'][0] and p['bbox_xyxy'][3] > p['bbox_xyxy'][1]]
            variants['positive_area_only'][image] = [baseline[image][i] for i in keep]
            maps['positive_area_only'][image] = [baseline_anchors[image][i] for i in keep]
            invalid_rows.extend({'role': role, 'image': image, 'final_prediction_index': i,
                                 'anchor': baseline_anchors[image][i], 'prediction': p}
                                for i, p in enumerate(baseline[image]) if i not in keep)
        result['by_role'][role] = {}
        reference_cases = by_case[role]['one2one']
        for name, predictions in variants.items():
            metrics, images, cases = report(gold, predictions)
            index = {identity(r['image'], r['reference_index']): {**r,
                     'anchor': maps[name][r['image']][r['prediction_index']] if r['prediction_index'] is not None else None}
                     for r in cases}
            assert set(index) == set(reference_cases)
            comparison = {'gained_reference_ids': sorted(k for k in index if not reference_cases[k]['detected'] and index[k]['detected']),
                'lost_reference_ids': sorted(k for k in index if reference_cases[k]['detected'] and not index[k]['detected']),
                'complete_pair_changes': {str(n): {
                    'gained': sorted(k for k in index if not reference_cases[k]['within' + str(n)] and index[k]['within' + str(n)]),
                    'lost': sorted(k for k in index if reference_cases[k]['within' + str(n)] and not index[k]['within' + str(n)])} for n in (5, 10)},
                'matched_anchor_changes': [k for k in sorted(index) if reference_cases[k]['anchor'] != index[k]['anchor']]}
            if name in ('positive_area_only', 'linear_soft_nms'):
                assert not comparison['gained_reference_ids'] and not comparison['lost_reference_ids']
                assert not comparison['matched_anchor_changes']
                assert not any(v for changes in comparison['complete_pair_changes'].values() for v in changes.values())
                if name == 'linear_soft_nms':
                    # Frozen-return result assertion, not a general property of Soft-NMS.
                    assert predictions == baseline
            result['by_role'][role][name] = {'metrics': count_metrics(metrics), 'versus_baseline': comparison,
                'exact_output_records_equal_baseline': predictions == baseline,
                'missed_reference_ids': sorted(k for k in index if not index[k]['detected']),
                'unmatched_outputs': [{'image': image, 'anchor': maps[name][image][pi],
                    'category': 'duplicate' if pi in values['duplicate_prediction_indices'] else 'other',
                    'confidence': predictions[image][pi]['confidence']}
                    for image, values in images.items() for pi in values['unmatched_prediction_indices']]}
    result['positive_area_removed'] = invalid_rows
    save(out / 'cases-diagnostics.json', result)
    save(out / 'cases-soft-nms-trace.json', soft_traces)
    return result


def suppression_figure(returned, image_root, out):
    """Show original pixels and unchanged reference/prediction coordinates."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from PIL import Image

    image_id, ref_id = 'new_000089', 'new_000089/R048'
    path = image_root / (image_id + '.png')
    staged = next(r for r in load(returned / 'staging.json')['roles']['reference'] if r['id'] == image_id)
    assert sha(path) == staged['image_sha256']
    raster = np.asarray(Image.open(path).convert('RGB'))
    assert raster.shape == (720, 1280, 3)
    row = next(r for r in load(out / 'cases-stage-ledger.json')
               if r['role'] == 'reference' and r['head'] == 'one2one' and r['reference_id'] == ref_id)
    eligible = next(r for r in row['selected_candidates'] if r['anchor'] == 9381)
    suppressor = next(r for r in eligible['blockers'] if r.get('anchor') == 17089)
    target = row['reference']
    crop = [730, 400, 880, 500]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=160)
    fig.subplots_adjust(left=.06, right=.98, top=.82, bottom=.24, wspace=.16)
    fig.suptitle('An eligible front box is removed by the higher-scoring broad box', fontsize=15, y=.97)
    titles = ['Original pixels: new_000089 / R048', 'Current R102 reference and supplied-start one-to-one predictions']
    for ax, title in zip(axes, titles):
        ax.imshow(raster, interpolation='nearest', origin='upper')
        ax.set_xlim(crop[0], crop[2])
        ax.set_ylim(crop[3], crop[1])
        ax.set_title(title, fontsize=10.5, pad=12)
        ax.set_xlabel('Original x (px)', fontsize=10)
        ax.set_ylabel('Original y (px)', fontsize=10)
        ax.tick_params(labelsize=9)
    ax = axes[1]
    colors = {'reference': '#1b7f43', 'eligible': '#0072b2', 'suppressor': '#d55e00', 'corner': '#9b2c9b'}
    for box, color, style in [(target['bbox_xyxy'], colors['reference'], '-'),
                               (eligible['bbox_xyxy'], colors['eligible'], '--'),
                               (suppressor['bbox_xyxy'], colors['suppressor'], ':')]:
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                              fill=False, edgecolor=color, linewidth=2, linestyle=style))
    for x, y, visible in target['keypoints']:
        if visible == 2:
            ax.scatter([x], [y], color=colors['corner'], edgecolor='white', linewidth=.7,
                       s=42, marker='o', zorder=10)
    handles = [Line2D([0], [0], color=colors['reference'], lw=2, label='R102 reference'),
               Line2D([0], [0], color=colors['eligible'], lw=2, ls='--', label='Eligible A9381 (removed)'),
               Line2D([0], [0], color=colors['suppressor'], lw=2, ls=':', label='Broad A17089 (retained)'),
               Line2D([0], [0], color=colors['corner'], marker='o', ls='', label='Known reference corner')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .13), ncol=4, frameon=False, fontsize=10)
    fig.text(.5, .095,
        'A9381: score 0.37715, reference IoU 0.59103     |     A17089: score 0.49628, reference IoU 0.41975',
        ha='center', fontsize=10.5)
    fig.text(.5, .055, 'Box-to-box IoU 0.66444 exceeds the hard-NMS limit 0.50. The retained broad box is an unmatched extra.',
             ha='center', fontsize=10)
    fig.text(.5, .018, 'Original image pixels without enhancement. Reference coordinates and corner availability are unchanged.',
             ha='center', fontsize=9, color='#444444')
    destination = out / 'cases-suppression-example.png'
    fig.savefig(destination, dpi=160, facecolor='white')
    plt.close(fig)
    save(out / 'cases-suppression-example-source.json', {
        'schema': 'r105-original-pixel-figure-v1', 'image_id': image_id,
        'image_sha256': staged['image_sha256'], 'image_source': staged['image_source'],
        'image_source_commit': 'ea4ac955f2dfaf1add24c243599715f802eb41a7',
        'crop_xyxy': crop, 'reference_id': ref_id, 'reference': target,
        'role': 'reference', 'head': 'one2one', 'eligible_prediction': eligible,
        'suppressor_prediction': suppressor, 'pixel_enhancement': False,
        'model_inference': False, 'annotation_edit': False,
        'figure_sha256': sha(destination), 'generator_sha256': sha(Path(__file__))})


def analyze(root, returned, out):
    summary = load(returned / 'evaluation/summary.json')
    details = load(returned / 'evaluation/details.json.gz')
    native = load(returned / 'evaluation/native-predictions.json.gz')
    traces = load(returned / 'evaluation/traces.json')
    assert summary['source'] == '007cecb6e3918b1a1299c31a647648915aa2f0e0'
    for name, digest in summary['evidence_sha256'].items():
        assert sha(returned / 'evaluation' / name) == digest
    manifest = load(returned / 'references/r102/manifest.json')
    gold = {}
    for image, item in sorted(manifest['files'].items()):
        path = returned / 'references/r102' / item['path']
        assert sha(path) == item['sha256']
        gold[image] = parse_pose_labels(path.read_text(), 1280, 720, image)
    assert sum(map(len, gold.values())) == 658
    by_case, metrics, extras = {}, {}, []
    for role in ROLES:
        by_case[role], metrics[role] = {}, {}
        for head in HEADS:
            predictions = {}
            for image in gold:
                rows, audit = fixed_suppression(native['predictions'][role][head][image], head)
                assert rows == details['predictions'][role][head][image]
                assert audit == details['suppression'][role][head][image]
                predictions[image] = rows
            scored, images, cases = report(gold, predictions)
            scored['detection'].pop('endpoint_errors_px', None)
            assert scored['detection'] == summary['measurement']['references'][REFERENCE][role][head]['detection']
            assert scored['pairs'] == summary['measurement']['references'][REFERENCE][role][head]['pairs']
            assert images == details['references'][REFERENCE][role][head]['per_image']
            saved_cases = details['references'][REFERENCE][role][head]['cases']
            for actual, saved in zip(cases, saved_cases):
                assert all(saved[k] == v for k, v in actual.items())
            by_case[role][head] = {r['reference_id']: r for r in saved_cases}
            metrics[role][head] = count_metrics(scored)
            for row in details['references'][REFERENCE][role][head]['unmatched']:
                prediction = row['prediction']
                box = prediction['bbox_xyxy']
                overlaps = [_box_iou(box, g['bbox_xyxy']) for g in gold[row['image']]]
                maximum_overlap = max(overlaps, default=0)
                best = max(range(len(overlaps)), key=overlaps.__getitem__) if maximum_overlap > 0 else None
                extras.append({**row, 'role': role, 'head': head,
                    'invalid_nonpositive_area': box[2] <= box[0] or box[3] <= box[1],
                    'maximum_overlap_reference_id': identity(row['image'], best) if best is not None else None,
                    'maximum_reference_iou': maximum_overlap,
                    'duplicate_owners': [identity(row['image'], i) for i, value in enumerate(overlaps) if value >= .5]})
    head_changes = {}
    for role in ROLES:
        a, b = by_case[role]['one2one'], by_case[role]['one2many']
        head_changes[role] = {
            'direction': 'one2one to one2many',
            'gained_reference_ids': sorted(k for k in a if not a[k]['detected'] and b[k]['detected']),
            'lost_reference_ids': sorted(k for k in a if a[k]['detected'] and not b[k]['detected']),
            'complete_pair_changes': {str(n): {
                'gained': sorted(k for k in a if not a[k]['within' + str(n)] and b[k]['within' + str(n)]),
                'lost': sorted(k for k in a if a[k]['within' + str(n)] and not b[k]['within' + str(n)])} for n in (5, 10)},
        }
    duplicate_owner_transitions = []
    for role in ROLES:
        for head in HEADS:
            for row in details['references'][REFERENCE][role][head]['duplicate_owners']:
                duplicate_owner_transitions.append({**row, 'role': role, 'head': head,
                    'owner_outcomes': {owner: {r: {h: by_case[r][h][owner]['detected'] for h in HEADS}
                                               for r in ROLES} for owner in row['matched_reference_owners']}})
    def overlap_bin(value):
        return ('zero' if value == 0 else '(0,0.10)' if value < .10 else '[0.10,0.25)'
                if value < .25 else '[0.25,0.50)' if value < .50 else '[0.50,1]')
    other_profiles = {}
    for role in ROLES:
        other_profiles[role] = {}
        for head in HEADS:
            rows = [r for r in extras if r['role'] == role and r['head'] == head and r['category'] == 'other']
            other_profiles[role][head] = {
                'count': len(rows), 'nonpositive_area': sum(r['invalid_nonpositive_area'] for r in rows),
                'on_empty_reference_images': sum(not gold[r['image']] for r in rows),
                'maximum_reference_iou_bins': dict(Counter(overlap_bin(r['maximum_reference_iou']) for r in rows)),
                'image_boundary_touching': sum(r['prediction']['bbox_xyxy'][0] == 0 or r['prediction']['bbox_xyxy'][1] == 0
                    or r['prediction']['bbox_xyxy'][2] == 1280 or r['prediction']['bbox_xyxy'][3] == 720 for r in rows),
                'image_counts': dict(Counter(r['image'] for r in rows)),
                'missed_references_with_other_extra_maximum_iou_at_least_025': [
                    {'reference_id': r['maximum_overlap_reference_id'], 'image': r['image'], 'anchor': r['anchor'],
                     'maximum_reference_iou': r['maximum_reference_iou'], 'confidence': r['prediction']['confidence']}
                    for r in rows if r['maximum_reference_iou'] >= .25
                    and not by_case[role][head][r['maximum_overlap_reference_id']]['detected']],
                'interpretation': 'Maximum box overlap is a descriptor, not established physical ownership or a semantic error type. Equal-IoU ties use the lowest reference index, and zero overlap receives no reference identity.'}
    relevant = sorted({k for role in ROLES for head in HEADS
                       for k, case in by_case[role][head].items() if not case['detected']})
    ledger, replay = [], []
    with np.load(returned / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        for trace in traces:
            role, head, image, key = [trace[k] for k in ('role', 'head', 'image_id', 'array_prefix')]
            decoded = arrays[key + '/decoded']
            assert decoded.shape == (1, 11, 19320)
            assert hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256']
            scores = decoded[0, 4]
            preclip, boxes = dense_boxes(decoded, head)
            selected = arrays[key + '/selected_anchor_ids'].tolist()
            pool = arrays[key + '/pool_anchor_ids'].tolist()
            assert selected == native['anchor_ids'][role][head][image]
            assert mapped_records(arrays[key + '/preclip_rows']) == native['predictions'][role][head][image]
            native_suppressors, capped = {}, []
            if head == 'one2many':
                all_kept, native_suppressors, capped = native_nms_numpy(preclip, scores)
                reconstructed = [i for i in all_kept if scores[i] > .25]
                assert reconstructed == selected, (role, head, image, 'native NMS IDs differ')
                assert len(all_kept) == trace['native_low_floor_outputs']
            else:
                reconstructed = [i for i in pool if scores[i] > .25]
                assert reconstructed == selected
            replay.append({'role': role, 'head': head, 'image': image,
                           'exact_selected_anchor_order': True,
                           'native_numpy_nms_replayed': head == 'one2many'})
            final = details['final_anchor_ids'][role][head][image]
            audit = details['suppression'][role][head][image]
            post_suppressors = {selected[r['native_prediction_index']]: {
                'anchor': selected[r['suppressor_native_prediction_index']], 'iou': r['iou'], 'stage': 'postclip_050'}
                for r in audit['postclip_050_suppressed']}
            if audit['postclip_070_prepass']:
                first = audit['postclip_070_prepass']
                # The prepass's retained list is sufficient to distinguish it from .50 suppression.
                first_kept = {selected[i - 1] for i in first['retained_primary_prediction_ids']}
            else:
                first_kept = set(selected)
            for ref_id in relevant:
                if not ref_id.startswith(image + '/'):
                    continue
                gi = int(ref_id.rsplit('R', 1)[1]) - 1
                target = gold[image][gi]
                ious = box_iou_many(boxes, target['bbox_xyxy'])
                # Check numerical agreement with the scalar official evaluator around eligibility.
                near = np.flatnonzero(np.abs(ious - .5) < 1e-5)
                assert all((float(ious[i]) >= .5) == (_box_iou(boxes[i].tolist(), target['bbox_xyxy']) >= .5) for i in near)
                eligible = np.flatnonzero(ious >= .5).tolist()
                above = [i for i in eligible if scores[i] > .25]
                pooled = [i for i in above if i in pool]
                native_eligible = [i for i in above if i in selected]
                final_eligible = [i for i in above if i in final]
                case = by_case[role][head][ref_id]
                if case['detected']:
                    stage = 'matched'
                    assert case['anchor'] in final_eligible
                elif not eligible:
                    stage = 'no_eligible_dense_geometry'
                elif not above:
                    stage = 'eligible_geometry_below_score_cutoff'
                elif not pooled:
                    stage = 'top300_truncation'
                elif not native_eligible:
                    stage = ('native_preclip_suppression' if all(i in native_suppressors for i in pooled)
                             else 'native_output_cap')
                elif not final_eligible:
                    stage = 'postclip_suppression'
                else:
                    stage = 'final_matching_conflict'
                best_geometry = sorted(range(len(ious)), key=lambda i: (-ious[i], -float(scores[i]), i))[:3]
                best_eligible = sorted(eligible, key=lambda i: (-float(scores[i]), -ious[i], i))[:3]
                candidates = sorted(set(best_geometry + best_eligible + above), key=lambda i: (-float(scores[i]), i))
                rows = []
                for i in candidates:
                    blockers = []
                    if i in native_suppressors:
                        blockers.append({'stage': 'native_preclip_070', **native_suppressors[i]})
                    if i in selected and i not in first_kept:
                        blockers.append({'stage': 'postclip_070'})
                    if i in post_suppressors:
                        blockers.append(post_suppressors[i])
                    if i in capped:
                        blockers.append({'stage': 'native_output_cap'})
                    for blocker in blockers:
                        if 'anchor' in blocker:
                            other = blocker['anchor']
                            blocker.update(score=float(scores[other]), bbox_xyxy=boxes[other].tolist(),
                                reference_iou=float(ious[other]), final_selected=other in final,
                                assigned_reference_ids=[r['reference_id'] for r in by_case[role][head].values()
                                    if r['image'] == image and r['anchor'] == other and r['detected']])
                    rows.append({'anchor': i, 'score': float(scores[i]), 'reference_iou': float(ious[i]),
                        'bbox_xyxy': boxes[i].tolist(), 'eligible': i in eligible, 'above_score_cutoff': bool(scores[i] > .25),
                        'in_pool': i in pool, 'native_selected': i in selected, 'final_selected': i in final,
                        'blockers': blockers})
                ledger.append({'role': role, 'head': head, 'reference_id': ref_id,
                    'reference': target, 'known_corners': sum(p[2] == 2 for p in target['keypoints']),
                    'reference_width_px': target['bbox_xyxy'][2] - target['bbox_xyxy'][0],
                    'reference_height_px': target['bbox_xyxy'][3] - target['bbox_xyxy'][1],
                    'detected': case['detected'], 'matched_anchor': case['anchor'], 'diagnostic_stage': stage,
                    'eligible_dense_count': len(eligible), 'eligible_above_cutoff_count': len(above),
                    'eligible_in_pool_count': len(pooled), 'eligible_native_selected_count': len(native_eligible),
                    'eligible_final_selected_count': len(final_eligible),
                    'maximum_dense_iou': float(ious.max()),
                    'maximum_eligible_score': float(max(scores[eligible])) if eligible else None,
                    'selected_candidates': rows,
                    'final_eligible_assigned_owners': {
                        str(i): [r['reference_id'] for r in by_case[role][head].values()
                                 if r['image'] == image and r['anchor'] == i and r['detected']]
                        for i in final_eligible}})
    stage_counts = {role: {head: dict(Counter(r['diagnostic_stage'] for r in ledger
                          if r['role'] == role and r['head'] == head and not r['detected']))
                         for head in HEADS} for role in ROLES}
    result = {'schema': 'r105-initialization-case-audit-v1', 'status': 'completed',
        'result_commit': 'e6a08a907bf674f25ede7ee793621e5311230297',
        'executed_source': summary['source'], 'reference': REFERENCE,
        'metrics': metrics, 'miss_stage_counts': stage_counts,
        'other_extras_profiles': other_profiles,
        'relevant_reference_ids': relevant, 'head_changes': head_changes,
        'duplicate_owner_transitions': duplicate_owner_transitions,
        'replayed_native_arrays': len(replay), 'native_numpy_nms_replayed': sum(r['native_numpy_nms_replayed'] for r in replay),
        'model_forwards': 0, 'model_backwards': 0, 'optimizer_updates': 0,
        'label_changes': 0, 'automatic_promotion': False,
        'limits': [
            'Stages describe fixed saved predictions, not causes of historical learning.',
            'Eligible geometry below the operating score does not imply that lowering the cutoff alone recovers a match.',
            'All results use familiar development images. No independent-scene claim.',
            'A head comparison changes decoded predictions and native output paths, not only NMS.',
        ]}
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'cases-summary.json', result)
    save(out / 'cases-stage-ledger.json', ledger)
    save(out / 'cases-extra-ledger.json', extras)
    diagnostics = output_diagnostics(gold, native, details, by_case, out)
    save(out / 'cases-source-validation.json', {
        'status': 'passed', 'script_sha256': sha(Path(__file__)),
        'inputs_sha256': {name: sha(returned / name) for name in
            ['evaluation/summary.json', 'evaluation/details.json.gz', 'evaluation/native-predictions.json.gz',
             'evaluation/native-stage-arrays.npz', 'evaluation/traces.json', 'references/r102/manifest.json']},
        'all_saved_detection_matches_pairs_and_suppression_reproduced': True,
        'soft_nms_exact_baseline_output_records_anchors_and_corners_preserved': True,
        'positive_area_only_matched_reference_ids_anchors_and_corner_outcomes_preserved': True,
        'native_stage_replay': replay, 'model_forwards': 0, 'training_updates': 0})
    print(json.dumps({'metrics': metrics, 'miss_stage_counts': stage_counts, 'head_changes': head_changes,
                      'fixed_output_diagnostics': {role: {name: value['metrics'] for name, value in results.items()}
                                                   for role, results in diagnostics['by_role'].items()},
                      'relevant_reference_count': len(relevant)}, indent=2))
    return result, ledger, extras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--return-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--image-root', type=Path, help='Optional verified originals for the exact source-pixel figure')
    args = parser.parse_args()
    output = args.output or args.root / 'docs/thesis/evidence/initialization-return-r105'
    analyze(args.root.resolve(), args.return_root.resolve(),
            output)
    if args.image_root:
        suppression_figure(args.return_root.resolve(), args.image_root.resolve(), output)


if __name__ == '__main__':
    main()
