#!/usr/bin/env python3
"""Audit saved PR158/R69 proposals under the adopted R73 reference.

No repository inference, matching, scoring or analysis implementation is imported.
No detector forward pass, training, threshold search or annotation edit is made.
The original R69 FP32 arrays and native retained identities remain the evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import zipfile

import numpy as np


REPO = Path(__file__).resolve().parents[1]
W, H = 1280, 720
BOX_CONF, MATCH_IOU, POINT_CONF = .25, .50, .50


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Inputs:
    def __init__(self):
        self.records = {}

    def bytes(self, path):
        path = Path(path).resolve()
        data = path.read_bytes()
        try:
            name = path.relative_to(REPO).as_posix()
        except ValueError:
            name = str(path)
        self.records[name] = {'bytes': len(data), 'sha256': digest(data)}
        return data

    def json(self, path):
        data = self.bytes(path)
        return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def save(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if path.suffix == '.gz':
        raw = gzip.compress(raw, compresslevel=9, mtime=0)
    path.write_bytes(raw)
    return {'bytes': len(raw), 'sha256': digest(raw)}


def parse_labels(text):
    objects = []
    for row, line in enumerate(text.splitlines(), 1):
        v = list(map(float, line.split()))
        assert len(v) == 11 and v[0] == 0
        assert v[7] in [0, 2] and v[10] in [0, 2]
        _, x, y, w, h = v[:5]
        points = [[v[5] * W, v[6] * H, int(v[7])], [v[8] * W, v[9] * H, int(v[10])]]
        objects.append({'row_one_based': row, 'class_id': 0,
                        'bbox_xyxy': [(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H],
                        'keypoints': points, 'known_corners': sum(p[2] == 2 for p in points)})
    return objects


def iou(a, b):
    iw, ih = max(0., min(a[2], b[2])-max(a[0], b[0])), max(0., min(a[3], b[3])-max(a[1], b[1]))
    intersection = iw * ih
    aa, ab = max(0., a[2]-a[0])*max(0., a[3]-a[1]), max(0., b[2]-b[0])*max(0., b[3]-b[1])
    scale = max(aa, ab)
    return (intersection/scale)/(aa/scale+ab/scale-intersection/scale) if intersection and scale else 0.


def overlaps(boxes, target):
    wh = np.maximum(0., np.minimum(boxes[:, 2:], target[2:])-np.maximum(boxes[:, :2], target[:2]))
    intersection = np.prod(wh, axis=1)
    area = np.prod(np.maximum(0., boxes[:, 2:]-boxes[:, :2]), axis=1)
    ta = (target[2]-target[0])*(target[3]-target[1])
    return np.divide(intersection, area+ta-intersection, out=np.zeros(len(boxes)), where=area+ta-intersection > 0)


def point_outcomes(prediction, target):
    results = []
    for k, (p, t) in enumerate(zip(prediction['keypoints'], target['keypoints'])):
        finite = p[0] is not None and p[1] is not None and math.isfinite(p[0]) and math.isfinite(p[1])
        in_frame = finite and 0 <= p[0] < W and 0 <= p[1] < H
        accepted = bool(in_frame and p[2] >= POINT_CONF)
        known = t[2] == 2
        distance = math.hypot(p[0]-t[0], p[1]-t[1]) if finite and known else None
        results.append({'slot': k, 'slot_name': ['left', 'right'][k], 'reference_known': known,
                        'reference_xy': t[:2] if known else None, 'prediction': p,
                        'finite': finite, 'inside_image': bool(in_frame), 'accepted': accepted,
                        'coordinate_distance_px_before_acceptance': distance,
                        'accepted_error_px': distance if accepted and known else None,
                        'known_within5': bool(known and accepted and distance <= 5),
                        'known_within10': bool(known and accepted and distance <= 10)})
    return results


def geometry(prediction, target):
    p, t = prediction['bbox_xyxy'], target['bbox_xyxy']
    pw, ph, tw, th = p[2]-p[0], p[3]-p[1], t[2]-t[0], t[3]-t[1]
    intersection = max(0., min(p[2], t[2])-max(p[0], t[0]))*max(0., min(p[3], t[3])-max(p[1], t[1]))
    offsets = [a-b for a, b in zip(p, t)]
    points = point_outcomes(prediction, target)
    known = [x for x in points if x['reference_known']]
    return {'reference_iou': iou(p, t), 'reference_wh_px': [tw, th], 'prediction_wh_px': [pw, ph],
            'width_ratio': pw/tw, 'height_ratio': ph/th, 'area_ratio': pw*ph/(tw*th),
            'edge_offsets_ltrb_px': offsets,
            'edge_offsets_ltrb_normalized': [offsets[0]/tw, offsets[1]/th, offsets[2]/tw, offsets[3]/th],
            'reference_area_covered': intersection/(tw*th),
            'prediction_area_supported': intersection/(pw*ph) if pw*ph else 0.,
            'corner_outcomes': points, 'accepted_prediction_slots': sum(x['accepted'] for x in points),
            'known_corner_count': len(known), 'accepted_known_corners': sum(x['accepted'] for x in known),
            'all_known_corners_within5': all(x['known_within5'] for x in known) if known else None,
            'all_known_corners_within10': all(x['known_within10'] for x in known) if known else None}


def score(gold, predictions):
    available = set(range(len(gold)))
    matched = {}
    pair_iou = [[iou(p['bbox_xyxy'], t['bbox_xyxy']) for t in gold] for p in predictions]
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i)):
        eligible = [gi for gi in available if pair_iou[pi][gi] >= MATCH_IOU]
        if eligible:
            gi = min(eligible, key=lambda i: (-pair_iou[pi][i], i))
            matched[gi] = pi
            available.remove(gi)
    matched_predictions = set(matched.values())
    extras = [pi for pi in range(len(predictions)) if pi not in matched_predictions]
    duplicates = [pi for pi in extras if any(pair_iou[pi][gi] >= MATCH_IOU for gi in matched)]
    return {'matches': matched, 'missed': sorted(available), 'extras': extras, 'duplicates': duplicates,
            'ious': pair_iou}


def maximum_matches(adjacency):
    owners = {}
    def visit(target, seen):
        for proposal in adjacency[target]:
            if proposal in seen:
                continue
            seen.add(proposal)
            if proposal not in owners or visit(owners[proposal], seen):
                owners[proposal] = target
                return True
        return False
    return sum(visit(target, set()) for target in range(len(adjacency)))


def decode(raw, trace, view):
    assert raw.dtype == np.float32 and list(raw.shape) == trace['decoded_shape'] == [1, 11, 19320]
    assert digest(raw.tobytes()) == trace['decoded_tensor_sha256']
    assert trace['preprocess']['scale'] == 1 and trace['preprocess']['pad_left_top_right_bottom'] == [0, 8, 0, 8]
    xywh = raw[0, :4].T
    box = np.concatenate((xywh[:, :2]-xywh[:, 2:]/np.float32(2), xywh[:, :2]+xywh[:, 2:]/np.float32(2)), axis=1)
    box[:, [1, 3]] -= np.float32(8)
    box[:, [0, 2]] = np.clip(box[:, [0, 2]], 0, W)
    box[:, [1, 3]] = np.clip(box[:, [1, 3]], 0, H)
    point = raw[0, 5:].T.copy().reshape(-1, 2, 3)
    point[:, :, 1] -= np.float32(8)
    point[:, :, 0] = np.clip(point[:, :, 0], 0, W)
    point[:, :, 1] = np.clip(point[:, :, 1], 0, H)
    if view == 'reflected':
        box = box.astype(np.float64)
        point = point.astype(np.float64)
        box[:, [0, 2]] = W-box[:, [2, 0]]
        point = point[:, [1, 0], :]
        point[:, :, 0] = W-point[:, :, 0]
    return box.astype(np.float64), raw[0, 4].astype(np.float64), point.astype(np.float64)


def prediction(boxes, scores, points, anchor):
    return {'bbox_xyxy': boxes[anchor].tolist(), 'confidence': float(scores[anchor]),
            'class_id': 0, 'keypoints': points[anchor].tolist()}


def stats(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {'n': 0}
    return {'n': len(values), 'min': min(values), 'q25': float(np.quantile(values, .25)),
            'median': float(np.median(values)), 'q75': float(np.quantile(values, .75)), 'max': max(values)}


def read_decoded(args, inputs, expected):
    if args.decoded_npz:
        raw = inputs.bytes(args.decoded_npz)
    else:
        storage = inputs.json(args.r69_evidence/'repository-storage.json')
        parts = []
        for part in storage['parts']:
            value = inputs.bytes(args.r69_evidence/part['path'])
            assert len(value) == part['bytes'] and digest(value) == part['sha256']
            parts.append(value)
        zipped = b''.join(parts)
        assert digest(zipped) == storage['original_archive']['sha256']
        with zipfile.ZipFile(io.BytesIO(zipped)) as package:
            raw = package.read('decoded-proposals.npz')
    assert len(raw) == expected['bytes'] and digest(raw) == expected['sha256']
    return zipfile.ZipFile(io.BytesIO(raw))


def findings_text(summary, misses, extras):
    b, c, g = summary['baseline'], summary['confidence_misses'], summary['geometry_misses']
    o, one, d = summary['other_extras'], summary['one_corner_other_extras'], summary['duplicates']
    lines = ['# R74: partial-front scores and visible box extent', '',
        'The remaining misses separate into low-score candidates and unsuitable box extent. Many unmatched outputs already locate the surviving known corner accurately, while their boxes disagree with the visible extent.', '',
        f"This independent replay uses the saved PR158 reviewed-label checkpoint outputs and all decoded R69 proposals under the adopted R73 reference. The completed output has {b['matches']}/{b['reference_fronts']} matches, {b['misses']} misses, {b['extras']} unmatched outputs including {b['duplicates_in_extras']} reference-based duplicates, and {b['complete_pairs_within5']}/{b['complete_reference_pairs']} complete pairs within five pixels. No detector inference, optimizer update, label amendment or threshold search is performed.", '',
        '## 1. The 18 original-view misses', '',
        f"The fixed original-view candidate pool gives {c['count']} confidence failures and {g['count']} geometry failures. Above the existing score cutoff of 0.25, its maximum one-to-one match count is already 640. Reordering suppression alone therefore has an additional-match upper bound of zero. Across all decoded candidates, the bound rises to 653. Changing scores while retaining those boxes could recover at most 13 fronts, before considering unwanted outputs and corner quality.", '',
        f"The 13 confidence cases contain nine one-corner fronts and four fronts with no known corners. Their highest eligible scores range from {c['highest_eligible_score']['min']:.8f} to {c['highest_eligible_score']['max']:.8f}, with median {c['highest_eligible_score']['median']:.8f}. All nine known corners are accepted on the highest-score eligible candidate, but only {c['highest_eligible_all_known_within5_targets']}/9 are within five pixels. Each of the nine has some eligible candidate with its accepted known corner within five pixels. A score change must therefore distinguish candidate quality as well as raise detection scores.", '',
        '| Reference | Known corners | First barrier | Greatest raw IoU | Score of greatest-IoU box | Highest eligible score | IoU at that score | Accepted known-corner error at that score |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in misses:
        v = row['views']['original']
        best, high = v['best_iou_candidate'], v['highest_score_eligible_candidate']
        if high:
            hs, hi = f"{high['prediction']['confidence']:.8f}", f"{high['geometry']['reference_iou']:.6f}"
            errors = [p['accepted_error_px'] for p in high['geometry']['corner_outcomes'] if p['reference_known']]
            error = ', '.join(f'{x:.2f} px' if x is not None else 'unavailable' for x in errors) if errors else 'No known corner'
        else:
            hs, hi, error = 'No eligible box', '—', '—'
        lines.append(f"| {row['reference_id']} | {row['reference']['known_corners']} | {'Confidence' if high else 'Geometry'} | {best['geometry']['reference_iou']:.6f} | {best['prediction']['confidence']:.8f} | {hs} | {hi} | {error} |")
    lines += ['',
        f"The five geometry failures have greatest raw IoU from {g['best_raw_iou']['min']:.6f} to {g['best_raw_iou']['max']:.6f}. All five greatest-overlap boxes are wider and taller than their references. Median width and height ratios are {g['best_raw_box_width_ratio']['median']:.2f} and {g['best_raw_box_height_ratio']['median']:.2f}. Lowering a score cutoff cannot create an eligible box for these fronts. The nearly eligible new_000011/R055 box still has IoU below the fixed 0.50 rule, and its score is also low.", '',
        '## 2. The 50 unmatched outputs', '',
        f"Of the {o['count']} nonduplicate unmatched outputs, {o['positive_overlap_count']} overlap at least one reference and {o['zero_overlap_count']} have zero overlap with every reference. Zero-overlap outputs have no designated reference association in the assignment-join file. The greatest-overlap reference is a descriptive geometric relation for the remaining outputs, not evidence of physical ownership or the native assignment owner.", '',
        f"The clearest concentration is {one['outputs']} nonduplicate outputs whose greatest positive overlap is with a one-corner reference. These concern {one['distinct_nearest_references']} distinct reference fronts across {one['photographs']} photographs. In {one['completed_known_corner_within5']}/{one['outputs']}, the accepted known corner is within five pixels. The same {one['native_original_known_corner_within5']}/{one['outputs']} count holds before two-view corner averaging. Their median box width is {one['width_ratio']['median']:.2f} times the reference width. Every one has greater horizontal side error opposite the known corner than on its known-corner side, with median absolute errors {one['absolute_opposite_horizontal_side_error_px']['median']:.2f} and {one['absolute_horizontal_side_error_at_known_corner_px']['median']:.2f} pixels respectively. Seven of the 16 associated reference fronts are currently missed. These repeated outputs are not 29 independent fronts.", '',
        f"All {d['count']} duplicates overlap a reference already assigned to another prediction. Their mutual overlap with the matched output ranges from {d['mutual_prediction_iou']['min']:.6f} to {d['mutual_prediction_iou']['max']:.6f}, below the unchanged suppression threshold above 0.70. In {d['duplicate_better_box_iou_than_winner']}/{d['count']}, the lower-score duplicate has better box IoU to the shared reference. The duplicate label alone therefore does not establish that the higher-score record has better localization.", '',
        '## 3. The next diagnostic', '',
        'The smallest useful next step is the frozen current-checkpoint assignment replay on its exact training set, with a separate diagnostic replay of the development photographs. For each selected output anchor, record the actual assigned owner, foreground status, predicted score, constructed target, box-quality component and known-corner component. Keep these native assignments separate from the greatest-overlap reference used above. This distinguishes poor assignment, a low supervision target, underprediction of a useful target, and a quality target that rewards an accurate surviving corner despite poor visible box extent.', '',
        'A subsequent training change should follow that distinction. The present evidence does not choose a new loss or a new confidence threshold. Preserve misses, total unmatched outputs, their duplicate subset and known-corner outcomes together when comparing an intervention. The same fixed 20 photographs can support this bounded development comparison. They cannot establish generalization to new captures.', '',
        '## Evidence and reproduction', '',
        'The [summary](summary.json), [all 18 misses](misses.json.gz), [all 50 unmatched outputs](unmatched.json.gz), [all target traces](targets.json.gz) and [native-anchor join cases](development-join-cases.json) retain exact values. The [validation receipt](validation.json) binds every input and generated numerical artifact. All 40 FP32 arrays pass member and tensor hash checks, and all 1390 native output records reconstruct exactly. Final matching identities, misses, extras and duplicates also reproduce the saved baseline.', '',
        'From the repository root:', '', '```bash',
        'python scripts/analyze_partial_front_r74.py', '```', '',
        'The script reconstructs the verified original NPZ member from the repository archive parts. An optional `--decoded-npz` path can supply the identical saved member directly. It imports NumPy and Python standard-library modules, with independent decoding, matching and geometry arithmetic.', '']
    return '\n'.join(lines)


def run(args):
    inputs = Inputs()
    summary69 = inputs.json(args.r69_evidence/'summary.json')
    package = inputs.json(args.r69_evidence/'package-manifest.json')
    predictions_all = inputs.json(args.r69_evidence/'predictions.json.gz')
    saved_predictions = predictions_all['fresh_cpu']
    native = inputs.json(args.r69_evidence/'native-predictions.json.gz')['fresh_cpu']
    traces = inputs.json(args.r69_evidence/'traces.json.gz')
    old_per_image = inputs.json(args.r69_evidence/'per-image.json.gz')['fresh_cpu']
    manifest = inputs.json(args.reference/'manifest.json')
    gold = {}
    for path in sorted((args.reference/'labels').glob('*.txt')):
        raw = inputs.bytes(path)
        assert digest(raw) == manifest['files'][path.stem]['sha256']
        gold[path.stem] = parse_labels(raw.decode())
    assert len(gold) == 20 and sum(map(len, gold.values())) == 658
    assert Counter(t['known_corners'] for rows in gold.values() for t in rows) == {0: 18, 1: 57, 2: 583}
    npz = read_decoded(args, inputs, summary69['decoded_archive'])
    targets, final_rows, misses, extras, per_image, join_cases = [], [], [], [], [], []
    stage_counts = {v: Counter() for v in traces}
    coverage = {v: Counter() for v in traces}
    matching = {v: Counter() for v in traces}
    reproduced_native = Counter()
    for image, references in gold.items():
        final = saved_predictions['two_view'][image]
        scored = score(references, final)
        old = old_per_image['two_view']['r67'][image]
        assert scored['missed'] == old['unmatched_gold_indices']
        assert scored['extras'] == old['unmatched_prediction_indices']
        assert scored['duplicates'] == old['duplicate_prediction_indices']
        assert scored['matches'] == {m['gold_index']: m['prediction_index'] for m in old['matches']}
        assert all(p['bbox_xyxy'] == q['bbox_xyxy'] and p['confidence'] == q['confidence']
                   for p, q in zip(final, saved_predictions['postclip_original'][image]))
        image_targets = []
        for gi, target in enumerate(references):
            image_targets.append({'image': image, 'reference_id': f'{image}/R{gi+1:03d}',
                                 'reference_index': gi, 'reference': target,
                                 'matched_final_prediction_index': scored['matches'].get(gi), 'views': {}})
        for view in ['original', 'reflected']:
            trace = traces[view][image]
            member = npz.read(trace['decoded_member'])
            assert digest(member) == trace['decoded_member_sha256']
            raw = np.load(io.BytesIO(member), allow_pickle=False)
            boxes, scores, points = decode(raw, trace, view)
            confident = set(np.flatnonzero(scores > BOX_CONF).tolist())
            native_ids, postclip_ids = set(trace['native_anchor_indices']), set(trace['postclip_anchor_indices'])
            assert len(confident) == trace['above_confidence_count']
            # Native reflected records are stored in reflected-image coordinates.
            unflipped = decode(raw, trace, 'original') if view == 'reflected' else (boxes, scores, points)
            for a, row in zip(trace['native_anchor_indices'], native[view][image]):
                assert prediction(*unflipped, a) == row, (image, view, a)
                reproduced_native[view] += 1
            adjacency = {s: [] for s in ['decoded', 'above_confidence', 'native', 'postclip']}
            for gi, target in enumerate(references):
                ovs = overlaps(boxes, np.array(target['bbox_xyxy']))
                eligible = set(np.flatnonzero(ovs >= MATCH_IOU).tolist())
                pools = {'decoded': eligible, 'above_confidence': eligible & confident,
                         'native': eligible & native_ids, 'postclip': eligible & postclip_ids}
                for stage, ids in pools.items():
                    coverage[view][stage] += bool(ids)
                    adjacency[stage].append(sorted(ids))
                stage = ('no_iou_eligible_decoded_box' if not pools['decoded'] else
                         'confidence_gate' if not pools['above_confidence'] else
                         'native_nms' if not pools['native'] else
                         'postclip_suppression' if not pools['postclip'] else 'supported')
                stage_counts[view][stage] += 1
                def detail(anchor):
                    if anchor is None:
                        return None
                    p = prediction(boxes, scores, points, anchor)
                    geom = geometry(p, target)
                    nearest = sorted(range(len(references)), key=lambda j: (-iou(p['bbox_xyxy'], references[j]['bbox_xyxy']), j))[:2]
                    return {'anchor_index': anchor, 'candidate_id': f'{view}/{image}/A{anchor:05d}',
                            'prediction': p, 'geometry': geom,
                            'above_confidence': anchor in confident, 'retained_native': anchor in native_ids,
                            'retained_postclip': anchor in postclip_ids,
                            'nearest_references': [{'reference_id': f'{image}/R{j+1:03d}',
                                                    'iou': iou(p['bbox_xyxy'], references[j]['bbox_xyxy']),
                                                    'known_corners': references[j]['known_corners']} for j in nearest]}
                best = min(range(len(boxes)), key=lambda a: (-ovs[a], -scores[a], a))
                best_confident = min(confident, key=lambda a: (-ovs[a], -scores[a], a)) if confident else None
                highest = min(eligible, key=lambda a: (-scores[a], -ovs[a], a)) if eligible else None
                eligible_known = Counter()
                eligible_good5 = []
                for a in eligible:
                    outcomes = point_outcomes(prediction(boxes, scores, points, a), target)
                    known = [v for v in outcomes if v['reference_known']]
                    if known:
                        eligible_known['all_known_accepted'] += all(v['accepted'] for v in known)
                        eligible_known['all_known_within5'] += all(v['known_within5'] for v in known)
                        eligible_known['all_known_within10'] += all(v['known_within10'] for v in known)
                        if all(v['known_within5'] for v in known):
                            eligible_good5.append(a)
                highest_good5 = min(eligible_good5, key=lambda a: (-scores[a], -ovs[a], a)) if eligible_good5 else None
                image_targets[gi]['views'][view] = {'stage': stage,
                    'eligible_counts': {s: len(ids) for s, ids in pools.items()},
                    'eligible_decoded_anchor_indices': sorted(eligible),
                    'best_iou_candidate': detail(best),
                    'highest_score_eligible_candidate': detail(highest),
                    'highest_score_eligible_with_all_known_corners_within5': detail(highest_good5),
                    'best_iou_above_confidence_candidate': detail(best_confident),
                    'eligible_known_corner_candidate_counts': dict(eligible_known)}
            for stage, graph in adjacency.items():
                matching[view][stage] += maximum_matches(graph)
        targets.extend(image_targets)
        for gi in scored['missed']:
            row = image_targets[gi]
            nearest = sorted(range(len(final)), key=lambda pi: (-scored['ious'][pi][gi], -final[pi]['confidence'], pi))[:3]
            row['nearest_final_predictions'] = [{'prediction_id': f'{image}/P{pi+1:03d}',
                'prediction_index': pi, 'primary_prediction_id': final[pi]['primary_prediction_id'],
                'positive_overlap': scored['ious'][pi][gi] > 0,
                'prediction': final[pi], 'geometry': geometry(final[pi], references[gi]),
                'final_status': 'duplicate' if pi in scored['duplicates'] else 'other_extra' if pi in scored['extras'] else 'matched'} for pi in nearest]
            row['nearest_final_selection'] = 'Greatest IoU, then descending score, then output index. Zero IoU is no geometric association.'
            misses.append(row)
        for pi, p in enumerate(final):
            nearest = sorted(range(len(references)), key=lambda gi: (-scored['ious'][pi][gi], gi))[:3]
            status = 'duplicate' if pi in scored['duplicates'] else 'other_extra' if pi in scored['extras'] else 'matched'
            anchor = traces['original'][image]['postclip_anchor_indices'][pi]
            native_index = traces['original'][image]['native_anchor_indices'].index(anchor)
            native_prediction = native['original'][image][native_index]
            assert p['primary_prediction_id'] == native_index + 1
            assert native_prediction['bbox_xyxy'] == p['bbox_xyxy'] and native_prediction['confidence'] == p['confidence']
            record = {'image': image, 'prediction_id': f'{image}/P{pi+1:03d}', 'prediction_index': pi,
                      'primary_prediction_id': p['primary_prediction_id'], 'prediction': p, 'status': status,
                      'native_original_anchor_index': anchor, 'native_prediction_index': native_index,
                      'native_candidate_id': f'original/{image}/A{anchor:05d}', 'native_prediction': native_prediction,
                      'nearest_references': [{'reference_id': f'{image}/R{gi+1:03d}', 'reference_index': gi,
                         'reference': references[gi], 'is_missed': gi in scored['missed'],
                         'positive_overlap': scored['ious'][pi][gi] > 0,
                         'geometry': geometry(p, references[gi]),
                         'native_original_geometry': geometry(native_prediction, references[gi])} for gi in nearest],
                      'nearest_reference_selection': 'Greatest IoU, then reference index. Positive overlap is a descriptive relation, not physical ownership or assignment ownership. Zero-overlap ties carry no association.'}
            record['greatest_positive_overlap_reference_id'] = record['nearest_references'][0]['reference_id'] if nearest and scored['ious'][pi][nearest[0]] > 0 else None
            if status == 'duplicate':
                record['competitors'] = []
                for gi, winner in scored['matches'].items():
                    if scored['ious'][pi][gi] < MATCH_IOU:
                        continue
                    record['competitors'].append({'reference_id': f'{image}/R{gi+1:03d}',
                        'matched_prediction_id': f'{image}/P{winner+1:03d}',
                        'matched_prediction': final[winner], 'matched_geometry': geometry(final[winner], references[gi]),
                        'duplicate_geometry': geometry(p, references[gi]),
                        'mutual_prediction_iou': iou(p['bbox_xyxy'], final[winner]['bbox_xyxy']),
                        'duplicate_minus_matched_score': p['confidence']-final[winner]['confidence'],
                        'corresponding_corner_distances_px': [math.dist(a[:2], b[:2]) for a, b in zip(p['keypoints'], final[winner]['keypoints'])]})
            final_rows.append(record)
            if status != 'matched':
                extras.append(record)
                near = record['nearest_references'][0] if record['greatest_positive_overlap_reference_id'] else None
                join_cases.append({'image': image, 'final_prediction_id': record['prediction_id'],
                    'final_prediction_index': pi, 'native_prediction_id': native_index+1,
                    'native_prediction_index': native_index, 'native_original_anchor_index': anchor,
                    'native_candidate_id': record['native_candidate_id'], 'status': status,
                    'native_prediction': native_prediction, 'completed_two_view_prediction': p,
                    'descriptive_reference_id': near['reference_id'] if near else None,
                    'descriptive_reference_iou': near['geometry']['reference_iou'] if near else 0.,
                    'descriptive_relation': 'greatest positive box IoU, not physical ownership and not the training assignment owner',
                    'r73_reference': near['reference'] if near else None})
        per_image.append({'image': image, 'reference_fronts': len(references), 'predictions': len(final),
                          'matches': len(scored['matches']), 'misses': len(scored['missed']),
                          'extras': len(scored['extras']), 'duplicates': len(scored['duplicates'])})
    assert len(misses) == 18 and len(extras) == 50
    assert sum(e['status'] == 'duplicate' for e in extras) == 14
    assert stage_counts['original'] == {'supported': 640, 'confidence_gate': 13, 'no_iou_eligible_decoded_box': 5}
    assert coverage['original'] == matching['original'] == {'decoded': 653, 'above_confidence': 640, 'native': 640, 'postclip': 640}
    order = sorted(extras, key=lambda x: (-x['prediction']['confidence'], x['image'], x['prediction_index']))
    for rank, row in enumerate(order, 1):
        row['unmatched_global_confidence_rank'] = rank
    confidence = [t for t in misses if t['views']['original']['stage'] == 'confidence_gate']
    geometry_misses = [t for t in misses if t['views']['original']['stage'] == 'no_iou_eligible_decoded_box']
    duplicates = [e for e in extras if e['status'] == 'duplicate']
    other = [e for e in extras if e['status'] == 'other_extra']
    other_overlapping = [e for e in other if e['greatest_positive_overlap_reference_id']]
    one_corner_other = [e for e in other_overlapping if e['nearest_references'][0]['reference']['known_corners'] == 1]
    own_side, opposite_side, opposite_outward = [], [], []
    for e in one_corner_other:
        g = e['nearest_references'][0]['geometry']
        slot = next(p['slot'] for p in g['corner_outcomes'] if p['reference_known'])
        offsets = g['edge_offsets_ltrb_px']
        own_side.append(abs(offsets[0 if slot == 0 else 2]))
        opposite_side.append(abs(offsets[2 if slot == 0 else 0]))
        opposite_outward.append(offsets[2] if slot == 0 else -offsets[0])
    complete_pairs = Counter()
    for image, rows in gold.items():
        p = saved_predictions['two_view'][image]
        matched = score(rows, p)['matches']
        for gi, pi in matched.items():
            if rows[gi]['known_corners'] == 2:
                g = geometry(p[pi], rows[gi])
                complete_pairs['within5'] += g['all_known_corners_within5']
                complete_pairs['within10'] += g['all_known_corners_within10']
    assert complete_pairs == {'within5': 572, 'within10': 583}
    strata = []
    for k in [0, 1, 2]:
        for missed in [False, True]:
            rows = [t for t in targets if t['reference']['known_corners'] == k and (t['matched_final_prediction_index'] is None) == missed]
            strata.append({'known_corners': k, 'missed': missed, 'count': len(rows),
                           'reference_width': stats(t['reference']['bbox_xyxy'][2]-t['reference']['bbox_xyxy'][0] for t in rows),
                           'reference_height': stats(t['reference']['bbox_xyxy'][3]-t['reference']['bbox_xyxy'][1] for t in rows),
                           'highest_eligible_score': stats(t['views']['original']['highest_score_eligible_candidate']['prediction']['confidence'] if t['views']['original']['highest_score_eligible_candidate'] else None for t in rows)})
    output = {'schema': 'partial-front-r74-summary-v1', 'status': 'passed',
        'checkpoint': summary69['checkpoint'], 'r69_source_commit': package['source_commit'],
        'reference_manifest_sha256': digest((args.reference/'manifest.json').read_bytes()),
        'reference': 'r73', 'model_inference': False, 'optimizer_updates': 0, 'labels_changed': False,
        'threshold_search': False, 'repository_implementations_imported': False,
        'fixed_thresholds': {'object_confidence_strictly_greater': BOX_CONF, 'reference_iou_inclusive': MATCH_IOU, 'corner_confidence_inclusive': POINT_CONF},
        'baseline': {'images': 20, 'reference_fronts': 658, 'complete_reference_pairs': 583, 'outputs': len(final_rows), 'matches': 640, 'misses': len(misses), 'extras': len(extras), 'duplicates_in_extras': len(duplicates),
                     'complete_pairs_within5': complete_pairs['within5'], 'complete_pairs_within10': complete_pairs['within10']},
        'raw_pool_stage_counts': {v: dict(c) for v,c in stage_counts.items()},
        'raw_pool_target_coverage': {v: dict(c) for v,c in coverage.items()},
        'raw_pool_maximum_one_to_one_matches': {v: dict(c) for v,c in matching.items()},
        'independent_native_records_reconstructed_exactly': dict(reproduced_native),
        'suppression_only_additional_match_upper_bound': matching['original']['above_confidence']-matching['original']['postclip'],
        'score_change_only_additional_original_view_match_upper_bound': matching['original']['decoded']-matching['original']['postclip'],
        'misses_by_known_corners': dict(Counter(t['reference']['known_corners'] for t in misses)),
        'confidence_misses': {'count': len(confidence), 'known_corner_counts': dict(Counter(t['reference']['known_corners'] for t in confidence)),
            'highest_eligible_score': stats(t['views']['original']['highest_score_eligible_candidate']['prediction']['confidence'] for t in confidence),
            'highest_eligible_iou': stats(t['views']['original']['highest_score_eligible_candidate']['geometry']['reference_iou'] for t in confidence),
            'highest_eligible_known_corners_accepted': sum(t['views']['original']['highest_score_eligible_candidate']['geometry']['accepted_known_corners'] for t in confidence),
            'highest_eligible_all_known_within5_targets': sum(t['views']['original']['highest_score_eligible_candidate']['geometry']['all_known_corners_within5'] is True for t in confidence),
            'any_eligible_all_known_within5_targets': sum(t['views']['original']['eligible_known_corner_candidate_counts'].get('all_known_within5', 0) > 0 for t in confidence)},
        'geometry_misses': {'count': len(geometry_misses), 'known_corner_counts': dict(Counter(t['reference']['known_corners'] for t in geometry_misses)),
            'best_raw_iou': stats(t['views']['original']['best_iou_candidate']['geometry']['reference_iou'] for t in geometry_misses),
            'best_raw_box_width_ratio': stats(t['views']['original']['best_iou_candidate']['geometry']['width_ratio'] for t in geometry_misses),
            'best_raw_box_height_ratio': stats(t['views']['original']['best_iou_candidate']['geometry']['height_ratio'] for t in geometry_misses)},
        'other_extras': {'count': len(other), 'score': stats(e['prediction']['confidence'] for e in other),
            'nearest_reference_iou': stats(e['nearest_references'][0]['geometry']['reference_iou'] for e in other),
            'positive_overlap_count': len(other_overlapping), 'zero_overlap_count': len(other)-len(other_overlapping),
            'positive_overlap_nearest_reference_known_corners': dict(Counter(e['nearest_references'][0]['reference']['known_corners'] for e in other_overlapping)),
            'nearest_reference_is_missed': sum(e['nearest_references'][0]['is_missed'] for e in other),
            'all_known_positive_overlap_nearest_corners_within5': sum(e['nearest_references'][0]['geometry']['all_known_corners_within5'] is True for e in other_overlapping)},
        'one_corner_other_extras': {'outputs': len(one_corner_other),
            'photographs': len(set(e['image'] for e in one_corner_other)),
            'distinct_nearest_references': len(set(e['greatest_positive_overlap_reference_id'] for e in one_corner_other)),
            'distinct_missed_nearest_references': sorted(set(e['greatest_positive_overlap_reference_id'] for e in one_corner_other if e['nearest_references'][0]['is_missed'])),
            'completed_known_corner_within5': sum(e['nearest_references'][0]['geometry']['all_known_corners_within5'] is True for e in one_corner_other),
            'native_original_known_corner_within5': sum(e['nearest_references'][0]['native_original_geometry']['all_known_corners_within5'] is True for e in one_corner_other),
            'width_ratio': stats(e['nearest_references'][0]['geometry']['width_ratio'] for e in one_corner_other),
            'width_ratio_greater_than_1p5_descriptive_count': sum(e['nearest_references'][0]['geometry']['width_ratio'] > 1.5 for e in one_corner_other),
            'absolute_horizontal_side_error_at_known_corner_px': stats(own_side),
            'absolute_opposite_horizontal_side_error_px': stats(opposite_side),
            'signed_opposite_side_outward_error_px': stats(opposite_outward),
            'opposite_side_absolute_error_larger_count': sum(a > b for a, b in zip(opposite_side, own_side))},
        'duplicates': {'count': len(duplicates), 'score': stats(e['prediction']['confidence'] for e in duplicates),
            'nearest_reference_known_corners': dict(Counter(e['nearest_references'][0]['reference']['known_corners'] for e in duplicates)),
            'mutual_prediction_iou': stats(c['mutual_prediction_iou'] for e in duplicates for c in e['competitors']),
            'duplicate_better_box_iou_than_winner': sum(any(c['duplicate_geometry']['reference_iou'] > c['matched_geometry']['reference_iou'] for c in e['competitors']) for e in duplicates)},
        'reference_strata': strata,
        'reflected_view_context': {'original_misses_supported_after_reflected_postclip': sum(t['views']['reflected']['stage'] == 'supported' for t in misses),
            'original_matches_without_reflected_postclip_support': sum(t['matched_final_prediction_index'] is not None and t['views']['reflected']['stage'] != 'supported' for t in targets),
            'use': 'Descriptive existing-view comparison only, not a new output-selection experiment.'},
        'interpretation': ['A reference-guided candidate selection diagnoses available evidence. It is not an inference policy.',
            'Bounds keep decoded boxes fixed and do not establish which candidates a changed model would return.',
            'Missed and unmatched refer to R73 at fixed thresholds. Unmatched does not establish physical absence.',
            'The 20 photographs are reused development evidence, not independent observations of all 658 fronts.',
            'Training assignments and supervision targets cannot be inferred from final inference scores.',
            'The reflected view is another network response to the same photograph, not an independent observation.',
            'Coordinate distances before acceptance are descriptive. Scored corner errors require an accepted known slot.']}
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for name, value in [('targets.json.gz', targets), ('misses.json.gz', misses), ('unmatched.json.gz', extras),
                        ('final-predictions.json.gz', final_rows), ('per-image.json', per_image), ('summary.json', output),
                        ('development-join-cases.json', {'schema': 'r74-development-output-join-cases-v1', 'reference': 'r73',
                            'checkpoint_sha256': summary69['checkpoint']['sha256'], 'rows': join_cases})]:
        inventory[name] = save(args.output/name, value)
    prose = findings_text(output, misses, extras).encode()
    (args.output/'findings.md').write_bytes(prose)
    inventory['findings.md'] = {'bytes': len(prose), 'sha256': digest(prose)}
    receipt = {'schema': 'partial-front-r74-reconstruction-receipt-v1', 'status': 'passed',
               'script_sha256': digest(Path(__file__).read_bytes()), 'python': platform.python_version(),
               'numpy': np.__version__, 'model_inference': False, 'repository_implementations_imported': False,
               'native_record_count': dict(reproduced_native), 'all_final_match_miss_extra_duplicate_identities_reproduced': True,
               'all_40_raw_array_member_and_tensor_hashes_verified': True,
               'r73_manifest_and_all_20_reference_files_verified': True,
               'outputs': inventory, 'inputs': inputs.records}
    save(args.output/'validation.json', receipt)
    print(json.dumps(output, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r69-evidence', type=Path, default=REPO/'docs/thesis/evidence/current-proposals-r69')
    parser.add_argument('--reference', type=Path, default=REPO/'data/reviews/fronts-2026-11-29-r73')
    parser.add_argument('--decoded-npz', type=Path, help='Optional original decoded-proposals.npz. Otherwise reconstruct its verified archived member from repository parts.')
    parser.add_argument('--output', type=Path, default=REPO/'docs/thesis/evidence/partial-front-r74')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
