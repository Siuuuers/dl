#!/usr/bin/env python3
"""Independent R73 crop-margin replay. No repository implementation is imported.

Arithmetic helpers are carried forward from the independent R72 verifier.
All R73 windows, mappings, confirmation decisions and evaluation are rebuilt
from archived native records. No detector inference or optimizer update occurs.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(root, name):
    data = (root / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith('.gz') else data)


def equivalent(first, second, label='value'):
    if isinstance(first, dict) and isinstance(second, dict):
        assert set(first) == set(second), (label, 'keys', set(first) ^ set(second))
        for key in first:
            equivalent(first[key], second[key], label + '/' + str(key))
    elif isinstance(first, (tuple, list)) and isinstance(second, (tuple, list)):
        assert len(first) == len(second), (label, 'length', len(first), len(second))
        for index, (a, b) in enumerate(zip(first, second)):
            equivalent(a, b, label + '/' + str(index))
    elif isinstance(first, float) or isinstance(second, float):
        if first is None or second is None:
            assert first is second, (label, first, second)
        else:
            assert math.isclose(first, second, rel_tol=0., abs_tol=1e-10), (label, first, second)
    else:
        assert first == second, (label, first, second)


def iou(a, b):
    intersect = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    if not intersect:
        return 0.
    aa, ba = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    scale = max(aa, ba)
    return (intersect / scale) / (aa / scale + ba / scale - intersect / scale)


def pose_overlap(a, b):
    if a['class_id'] != b['class_id']:
        return 0.
    a, b = a['bbox_xyxy'], b['bbox_xyxy']
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def point_ok(point):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in point) and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5


def suppress(pool):
    kept, removed = [], []
    for index in sorted(range(len(pool)), key=lambda i: (-pool[i]['confidence'], i)):
        partner = None
        for other in kept:
            if pool[index]['class_id'] == pool[other]['class_id'] and iou(pool[index]['bbox_xyxy'], pool[other]['bbox_xyxy']) > .70:
                partner = other
                break
        if partner is None:
            kept.append(index)
        else:
            removed.append({'primary_prediction_id': index+1, 'suppressor_primary_prediction_id': partner+1,
                            'postclip_prediction_iou': iou(pool[index]['bbox_xyxy'], pool[partner]['bbox_xyxy']),
                            'prediction': pool[index]})
    return [{**deepcopy(pool[i]), 'primary_prediction_id': i+1} for i in kept], kept, removed


def complete_baseline(native):
    out = {}
    for image, records in native['original'].items():
        original = suppress(records)[0]
        reflected = deepcopy(native['reflected'][image])
        for p in reflected:
            x0, y0, x1, y1 = p['bbox_xyxy']
            p['bbox_xyxy'] = [1280-x1, y0, 1280-x0, y1]
            p['keypoints'] = [[1280-k[0] if k[0] is not None else None, k[1], k[2]] for k in p['keypoints'][::-1]]
        reflected = suppress(reflected)[0]
        matrix = [[pose_overlap(a, b) for b in reflected] for a in original]
        merged = deepcopy(original)
        for i, a in enumerate(original):
            if not reflected:
                continue
            j = max(range(len(reflected)), key=lambda k: (matrix[i][k], -k))
            reverse = max(range(len(original)), key=lambda k: (matrix[k][j], -k))
            if reverse == i and matrix[i][j] >= .50 and all(point_ok(k) for k in a['keypoints']) and all(point_ok(k) for k in reflected[j]['keypoints']):
                for corner in (0, 1):
                    for axis in (0, 1):
                        merged[i]['keypoints'][corner][axis] = (a['keypoints'][corner][axis] + reflected[j]['keypoints'][corner][axis])/2
        out[image] = merged
    return out


def parse_labels(text):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        v = list(map(float, line.split()))
        assert len(v) == 11
        # Keep the specified normalized-coordinate subtraction before scaling.
        # Reassociating these operations changes exact crop-edge containment.
        x, y, w, h = v[1:5]
        rows.append({'class_id': int(v[0]), 'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
                     'keypoints': [[v[5]*1280, v[6]*720, int(v[7])], [v[8]*1280, v[9]*720, int(v[10])]]})
    return rows


def corners(target, prediction):
    result = []
    for i, gt in enumerate(target['keypoints']):
        if gt[2] != 2:
            continue
        p = prediction['keypoints'][i] if prediction is not None else None
        valid = p is not None and point_ok(p)
        err = math.hypot(p[0]-gt[0], p[1]-gt[1]) if valid else None
        result.append({'corner_index': i, 'reference_xy': gt[:2], 'prediction': p, 'available': valid,
                       'error_px': err, 'within5': err is not None and err <= 5., 'within10': err is not None and err <= 10.})
    return result


def percentile(values, q):
    if not values:
        return None
    seq = sorted(values)
    pos = q*(len(seq)-1)
    lower, upper = math.floor(pos), math.ceil(pos)
    return seq[lower]+(seq[upper]-seq[lower])*(pos-lower)


def score(targets, predictions, image):
    remaining = set(range(len(targets)))
    matches = []
    overlaps = [[iou(p['bbox_xyxy'], gt['bbox_xyxy']) for gt in targets] for p in predictions]
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i)):
        candidates = [gi for gi in remaining if targets[gi]['class_id'] == predictions[pi]['class_id'] and overlaps[pi][gi] >= .5]
        if candidates:
            gi = max(candidates, key=lambda j: (overlaps[pi][j], -j))
            remaining.remove(gi)
            matches.append({'gold_index': gi, 'prediction_index': pi, 'iou': overlaps[pi][gi]})
    matched_pi, matched_gt = {m['prediction_index'] for m in matches}, {m['gold_index'] for m in matches}
    extras = [i for i in range(len(predictions)) if i not in matched_pi]
    dups = [i for i in extras if any(targets[j]['class_id'] == predictions[i]['class_id'] and overlaps[i][j] >= .5 for j in matched_gt)]
    by_gt = {m['gold_index']: m['prediction_index'] for m in matches}
    errors = []
    for m in matches:
        errors.extend(k['error_px'] for k in corners(targets[m['gold_index']], predictions[m['prediction_index']]) if k['available'])
    visible = sum(k[2] == 2 for gt in targets for k in gt['keypoints'])
    measurement = {'gold_count': len(targets), 'prediction_count': len(predictions), 'tp': len(matches), 'fn': len(remaining),
                   'fp': len(extras), 'duplicate_fp': len(dups), 'other_fp': len(extras)-len(dups), 'visible_endpoints': visible,
                   'returned_endpoints': len(errors), 'missing_endpoints': visible-len(errors),
                   'endpoint_coverage': len(errors)/visible if visible else None,
                   'conditional_median_error_px': percentile(errors, .5), 'conditional_p95_error_px': percentile(errors, .95),
                   'endpoint_errors_px': errors, 'matches': matches, 'unmatched_gold_indices': sorted(remaining),
                   'unmatched_prediction_indices': extras, 'duplicate_prediction_indices': dups,
                   'other_fp_prediction_indices': [i for i in extras if i not in dups]}
    states = []
    for gi, gt in enumerate(targets):
        pi = by_gt.get(gi)
        pred = predictions[pi] if pi is not None else None
        cc = corners(gt, pred)
        complete = len(cc) == 2
        maximum = max(c['error_px'] for c in cc) if complete and all(c['available'] for c in cc) else None
        states.append({'image': image, 'reference_index': gi, 'prediction_index': pi,
                       'complete_reference': complete, 'detected': pi is not None, 'maximum_corner_error_px': maximum,
                       'within5': maximum is not None and maximum <= 5., 'within10': maximum is not None and maximum <= 10.})
    return measurement, states


ROLES = ('reviewed_labels', 'original_labels')
ARMS = ('baseline', 'corner_qualified_suppression', 'crop_confirmed_suppression')
REFERENCES = ('r50', 'r67', 'supplied664', 'frozen666')


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def agreement(first, second):
    available = all(point_ok(p) for p in first['keypoints'] + second['keypoints'])
    distances = [math.hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(first['keypoints'], second['keypoints'])] if available else None
    return {'both_pairs_accepted': available, 'corresponding_distances_px': distances,
            'both_distances_within5': available and max(distances) <= 5.}


def qualified_selection(records):
    ranked = sorted(range(len(records)), key=lambda i: (-records[i]['confidence'], i))
    keep, removals = [], []
    for pi in ranked:
        eligible = [wi for wi in keep if records[wi]['class_id'] == records[pi]['class_id']
                    and iou(records[wi]['bbox_xyxy'], records[pi]['bbox_xyxy']) > .60
                    and agreement(records[pi], records[wi])['both_distances_within5']]
        if eligible:
            wi = eligible[0]
            removals.append({'original_index': pi, 'suppressor_original_index': wi,
                             'prediction_pair_iou': iou(records[pi]['bbox_xyxy'], records[wi]['bbox_xyxy']),
                             **agreement(records[pi], records[wi])})
        else:
            keep.append(pi)
    return sorted(keep), removals


def independent_groups(records, narrow=False):
    parent = list(range(len(records)))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    edges, members = [], set()
    for first in range(len(records)):
        for second in range(first + 1, len(records)):
            a, b = records[first], records[second]
            overlap = iou(a['bbox_xyxy'], b['bbox_xyxy'])
            if a['class_id'] != b['class_id'] or overlap <= .60:
                continue
            ag = agreement(a, b)
            if narrow and not ag['both_distances_within5']:
                continue
            parent[root(second)] = root(first)
            members.update((first, second))
            edges.append({'first_index': first, 'second_index': second, 'box_iou': overlap, **ag})
    components = {}
    for i in sorted(members):
        components.setdefault(root(i), []).append(i)
    groups = []
    for component in sorted(components.values(), key=min):
        boxes = [records[i]['bbox_xyxy'] for i in component]
        union = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        side = math.ceil(max(256., 3*(union[2]-union[0]), 3*(union[3]-union[1])))
        width, height = min(1280, side), min(720, side)
        left = min(1280-width, max(0, math.floor((union[0]+union[2]-width)/2)))
        top = min(720-height, max(0, math.floor((union[1]+union[3]-height)/2)))
        groups.append({'group_id': f'G{len(groups)+1:03d}', 'prediction_indices': component,
                       'prediction_ids': [f'P{i+1:03d}' for i in component], 'union_bbox_xyxy': union,
                       'desired_square_side_px': side, 'crop_xyxy': [left, top, left+width, top+height],
                       'edges': [e for e in edges if e['first_index'] in component]})
    return groups


def confirm(records, removal, rows):
    pair = [records[removal['suppressor_original_index']], records[removal['original_index']]]
    candidates = []
    for row in rows:
        p = row['mapped_prediction']
        if not row['retained_for_pool'] or p['class_id'] != pair[0]['class_id']:
            continue
        overlaps = [iou(p['bbox_xyxy'], q['bbox_xyxy']) for q in pair]
        if not any(v >= .50 for v in overlaps):
            continue
        ags = [agreement(p, q) for q in pair]
        candidates.append({'native_index': row['native_index'], 'iou_to_winner_loser': overlaps,
                           'corner_agreement_to_winner_loser': ags,
                           'has_both_accepted_valid_corners': all(point_ok(k) for k in p['keypoints']),
                           'both_boxes_eligible': all(v >= .50 for v in overlaps),
                           'both_corner_agreements': all(a['both_distances_within5'] for a in ags)})
    sole = candidates[0] if len(candidates) == 1 else None
    confirmed = sole is not None and sole['both_boxes_eligible'] and sole['has_both_accepted_valid_corners'] and sole['both_corner_agreements']
    reasons = []
    if len(candidates) != 1:
        reasons.append('crop_overlap_candidate_count_is_not_one')
    elif not sole['both_boxes_eligible']:
        reasons.append('sole_crop_record_does_not_match_both_boxes')
    if sole is not None and not sole['has_both_accepted_valid_corners']:
        reasons.append('sole_crop_record_has_unavailable_corner')
    if sole is not None and not sole['both_corner_agreements']:
        reasons.append('sole_crop_record_corners_do_not_agree_with_both_baseline_records')
    return {**removal, 'confirmed': confirmed, 'unconfirmed_reasons': reasons,
            'overlap_candidate_count': len(candidates), 'crop_candidates': candidates}


def check_crop_row(row, call, index, group):
    x0, y0, x1, y1 = group['crop_xyxy']
    width, height = x1-x0, y1-y0
    assert row['native_index'] == index and row['crop'] == group['group_id'] and row['crop_xyxy'] == group['crop_xyxy']
    p = row['native_prediction']
    b = p['bbox_xyxy']
    assert .25 < p['confidence'] <= 1 and p['class_id'] == 0
    assert all(isinstance(v, (int,float)) and math.isfinite(v) for v in b)
    assert 0 <= b[0] <= b[2] <= width and 0 <= b[1] <= b[3] <= height
    reasons = []
    for active, hit, name in ((x0>0, b[0]<=1., 'left'), (x1<1280, b[2]>=width-1., 'right'),
                              (y0>0, b[1]<=1., 'top'), (y1<720, b[3]>=height-1., 'bottom')):
        if active and hit:
            reasons.append('box_touches_artificial_' + name + '_edge')
    assert row['boundary_rejection_reasons'] == reasons and row['retained_for_pool'] == (not reasons)
    mapped = deepcopy(p)
    mapped['bbox_xyxy'] = [b[0]+x0,b[1]+y0,b[2]+x0,b[3]+y0]
    invalid_total = 0
    assert len(call['unclipped_keypoints'][index]) == len(p['keypoints']) == len(row['point_mapping']) == 2
    for k, (up, np, pm) in enumerate(zip(call['unclipped_keypoints'][index], p['keypoints'], row['point_mapping'])):
        x,y,q = up
        assert pm['corner_index'] == k and pm['unclipped_crop_xy'] == [x,y] and pm['native_clipped_crop_xy'] == np[:2]
        assert q == np[2] == pm['confidence']
        finite = all(isinstance(v,(int,float)) and math.isfinite(v) for v in (x,y))
        invalid = ['nonfinite_unclipped_crop_coordinate'] if not finite else ['unclipped_coordinate_outside_crop'] if not (0<=x<width and 0<=y<height) else []
        assert pm['invalid_reasons'] == invalid
        if finite:
            equivalent(np, [min(width,max(0,x)),min(height,max(0,y)),q], 'native_point_clip')
        mp = [None,None,q] if invalid else [x+x0,y+y0,q]
        equivalent(mp, pm['mapped_keypoint'], 'mapped_point')
        mapped['keypoints'][k] = mp
        invalid_total += bool(invalid)
    equivalent(mapped, row['mapped_prediction'], 'mapped_pose')
    return bool(reasons), invalid_total


def check_transform(call, size, width, height):
    ratio = min(size/width, size/height)
    resized_w, resized_h = round(width*ratio), round(height*ratio)
    expected_w, expected_h = math.ceil(resized_w/32)*32, math.ceil(resized_h/32)*32
    assert call['input_tensor_shape'] == [1,3,expected_h,expected_w]
    assert call['image_size'] == size and call['native_point_reconstruction_exact']
    native_gain = min(expected_w/width, expected_h/height)
    rw,rh = round(width*native_gain),round(height*native_gain)
    pad_left,pad_top = round((expected_w-rw)/2-.1), round((expected_h-rh)/2-.1)
    expected = {'original_size_wh':[width,height], 'input_size_wh':[expected_w,expected_h],
                'resized_size_wh':[rw,rh], 'gain_xy':[rw/width,rh/height],
                'pad_left_top_right_bottom':[pad_left,pad_top,expected_w-rw-pad_left,expected_h-rh-pad_top]}
    equivalent(expected, call['transform'], 'native_transform')


def aggregate(scores, states):
    count_keys = ('gold_count','prediction_count','tp','fn','fp','duplicate_fp','other_fp',
                  'visible_endpoints','returned_endpoints','missing_endpoints')
    total = {k:sum(sc[k] for sc in scores.values()) for k in count_keys}
    errors = [e for image in sorted(scores) for e in scores[image]['endpoint_errors_px']]
    total.update(endpoint_coverage=len(errors)/total['visible_endpoints'] if total['visible_endpoints'] else None,
                 conditional_median_error_px=percentile(errors,.50),conditional_p95_error_px=percentile(errors,.95),
                 endpoint_errors_px=errors,image_count=len(scores))
    complete = [s for s in states if s['complete_reference']]
    pairs = {'eligible':len(complete),'missed_box':sum(not s['detected'] for s in complete),
             'returned_pairs':sum(s['maximum_corner_error_px'] is not None for s in complete),
             'matched_pair_unavailable':sum(s['detected'] and s['maximum_corner_error_px'] is None for s in complete),
             'within5':sum(s['within5'] for s in complete),'within10':sum(s['within10'] for s in complete)}
    pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
    return {'detection':total,'pairs':pairs}


SOURCE_COMMIT = 'f6c5728afa2ee13ed07e123fce87b0263ba71e14'
PROTOCOL_SHA = 'f73785c0a406377f1e4005b84ad59355d3653b458c453dfa25d9c3638b6ca44e'
PRIOR_ARCHIVE_SHA = 'f3f3bf227d186f78277808a19cc0249113824d2728021dcb51c3d516d106d2a1'
RESULT_ARCHIVE_SHA = '5638270144047d753472aff24f6fa09c7f83ec87e600d5619d8b5ab92c0bc816'
VARIANTS = ('baseline', 'corner_qualified_suppression',
            'r72_context_confirmation', 'ten_percent_min256_confirmation')
REFERENCES = ('r67', 'r73')


def checked_archive(path, digest):
    data = path.read_bytes()
    assert sha(data) == digest, (str(path), 'archive digest')
    with ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert len(names) == len(set(names))
        members = {name: archive.read(name) for name in names}
    inventory = json.loads(members['inventory.json'])
    assert set(members) == set(inventory) | {'inventory.json'}
    for name, spec in inventory.items():
        assert spec == {'bytes': len(members[name]), 'sha256': sha(members[name])}, name
    return members


def decoded(members, name):
    data = members[name]
    return json.loads(gzip.decompress(data) if name.endswith('.gz') else data)


def pinned_bytes(repo, path):
    return subprocess.check_output(['git', 'show', SOURCE_COMMIT + ':' + path], cwd=repo)


def new_window(group):
    x0, y0, x1, y1 = group['union_bbox_xyxy']
    # Add one tenth of the extent at each side, then apply the common square
    # and minimum-size constraints before translating into the photograph.
    desired_width = (x1 - x0) * 1.2
    desired_height = (y1 - y0) * 1.2
    side = math.ceil(max(256., desired_width, desired_height))
    width, height = min(1280, side), min(720, side)
    left = max(0, min(1280 - width, math.floor((x0 + x1 - width) / 2)))
    top = max(0, min(720 - height, math.floor((y0 + y1 - height) / 2)))
    result = deepcopy(group)
    result.update(desired_square_side_px=side,
                  crop_xyxy=[left, top, left + width, top + height])
    assert left <= x0 <= x1 <= left + width
    assert top <= y0 <= y1 <= top + height
    return result


def reconstruct_crop(rows, call, group):
    """Recreate every mapped field using native outputs and pre-clamp points."""
    x0, y0, x1, y1 = group['crop_xyxy']
    width, height = x1 - x0, y1 - y0
    assert len(rows) == call['native_output_count'] == len(call['unclipped_keypoints'])
    assert len(rows) <= 300
    rebuilt = []
    for index, saved in enumerate(rows):
        native = deepcopy(saved['native_prediction'])
        assert .25 < native['confidence'] <= 1 and native['class_id'] == 0
        b = native['bbox_xyxy']
        assert all(math.isfinite(v) for v in b)
        assert 0 <= b[0] <= b[2] <= width and 0 <= b[1] <= b[3] <= height
        reasons = []
        for artificial, touching, side in (
                (x0 > 0, b[0] <= 1., 'left'),
                (x1 < 1280, b[2] >= width - 1., 'right'),
                (y0 > 0, b[1] <= 1., 'top'),
                (y1 < 720, b[3] >= height - 1., 'bottom')):
            if artificial and touching:
                reasons.append('box_touches_artificial_' + side + '_edge')
        mapped = deepcopy(native)
        mapped['bbox_xyxy'] = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        point_rows = []
        for corner, (point, uncut) in enumerate(zip(native['keypoints'], call['unclipped_keypoints'][index])):
            x, y, q = uncut
            assert q == point[2] and math.isfinite(q)
            finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y))
            if not finite:
                invalid = ['nonfinite_unclipped_crop_coordinate']
            elif not (0 <= x < width and 0 <= y < height):
                invalid = ['unclipped_coordinate_outside_crop']
            else:
                invalid = []
            if finite:
                equivalent(point, [min(width, max(0, x)), min(height, max(0, y)), q], 'native_clip')
            final_point = [None, None, q] if invalid else [x + x0, y + y0, q]
            mapped['keypoints'][corner] = final_point
            point_rows.append({'corner_index': corner,
                               'unclipped_crop_xy': [x, y],
                               'native_clipped_crop_xy': point[:2],
                               'confidence': q,
                               'invalid_reasons': invalid,
                               'mapped_keypoint': final_point})
        rebuilt.append({'native_index': index, 'crop': group['group_id'],
                        'crop_xyxy': group['crop_xyxy'],
                        'native_prediction': native, 'mapped_prediction': mapped,
                        'boundary_rejection_reasons': reasons,
                        'retained_for_pool': not reasons, 'point_mapping': point_rows})
    equivalent(rebuilt, rows, 'mapped_crop_records')
    return rebuilt


def verify_raster(call, image_path):
    """Rebuild letterbox input bytes without loading a model or Torch."""
    import cv2
    import numpy as np
    image = cv2.imread(str(image_path))
    assert image is not None and image.shape == (720, 1280, 3)
    left, top, right, bottom = call['crop_xyxy']
    crop = np.ascontiguousarray(image[top:bottom, left:right])
    assert sha(crop.tobytes()) == call['view_bgr_pixel_sha256']
    transform = call['transform']
    resized_w, resized_h = transform['resized_size_wh']
    resized = cv2.resize(crop, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pl, pt, pr, pb = transform['pad_left_top_right_bottom']
    padded = cv2.copyMakeBorder(resized, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32)
    tensor /= np.float32(255.)
    assert list(tensor.shape) == call['input_tensor_shape']
    assert sha(tensor.tobytes()) == call['input_tensor_sha256'], call['call_id']


def verify_execution(root, repo, execution, source, summary, archive_path):
    assert execution['status'] == 'passed' and execution['source_commit'] == SOURCE_COMMIT
    assert execution['source_sha256'] == summary['analysis_source_sha256']
    assert execution['protocol_sha256'] == PROTOCOL_SHA
    assert execution['package'] == {'filename': archive_path.name,
                                   'bytes': archive_path.stat().st_size,
                                   'sha256': sha(archive_path.read_bytes())}
    notebook_path = repo / execution['notebook']['path']
    notebook_bytes = notebook_path.read_bytes()
    assert len(notebook_bytes) == execution['notebook']['bytes']
    assert sha(notebook_bytes) == execution['notebook']['sha256']
    notebook = json.loads(notebook_bytes)
    assert notebook['metadata']['source_commit'] == SOURCE_COMMIT
    executed_path = root / execution['executed_notebook']['path']
    executed_bytes = executed_path.read_bytes()
    assert len(executed_bytes) == execution['executed_notebook']['bytes']
    assert sha(executed_bytes) == execution['executed_notebook']['sha256']
    executed = json.loads(executed_bytes)
    assert len(notebook['cells']) == len(executed['cells'])
    indices = [i for i, c in enumerate(notebook['cells']) if c['cell_type'] == 'code']
    assert len(indices) == len(execution['cells']) == 4
    cells = []
    for number, (index, receipt) in enumerate(zip(indices, execution['cells']), 1):
        assert receipt['code_cell'] == number and receipt['notebook_cell_index'] == index
        assert receipt['status'] == 'passed' and receipt['source_unchanged']
        original, actual = notebook['cells'][index], executed['cells'][index]
        assert original['source'] == actual['source']
        assert actual['execution_count'] == number
        assert sha(''.join(original['source']).encode()) == receipt['source_sha256']
        assert all(o['output_type'] != 'error' for o in actual['outputs'])
        log_path = root / receipt['log']
        assert sha(log_path.read_bytes()) == receipt['log_sha256']
        streams = ''.join(''.join(o['text']) for o in actual['outputs'] if o['output_type'] == 'stream')
        assert streams.encode() == log_path.read_bytes()
        cells.append({key: receipt[key] for key in ('code_cell', 'source_sha256', 'status', 'log', 'log_sha256')})
    runner = root.parent / 'execute_notebook.py'
    assert sha(runner.read_bytes()) == execution['runner_sha256']
    assert execution['runtime'] == summary['runtime']
    assert execution['checkpoints'] == summary['checkpoints']
    assert execution['reference_input_sha256'] == summary['reference_input_sha256']
    assert execution['image_inputs'] == summary['image_inputs']
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--prior-archive', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    root, repo = args.results, args.source_root
    archive_path = args.archive or root / 'baomai-crop-margin-r73-results.zip'
    old_path = args.prior_archive or repo / 'docs/thesis/evidence/targeted-crop-r72/baomai-targeted-crop-r72-results.zip'
    members = checked_archive(archive_path, RESULT_ARCHIVE_SHA)
    old_members = checked_archive(old_path, PRIOR_ARCHIVE_SHA)
    source = decoded(members, 'source.json')
    summary = decoded(members, 'summary.json')
    protocol = decoded(members, 'protocol.json')
    old_summary = decoded(old_members, 'summary.json')
    assert source['source_commit'] == SOURCE_COMMIT
    assert summary['status'] == 'completed'
    assert sha(members['protocol.json']) == summary['protocol_sha256'] == PROTOCOL_SHA
    assert protocol['frozen_before_inference']
    assert summary['contract'] == protocol['contract']
    assert source['analysis_source_sha256'] == summary['analysis_source_sha256']
    assert summary['r72_archive_sha256'] == PRIOR_ARCHIVE_SHA
    assert protocol['r72_archive']['bytes'] == old_path.stat().st_size
    assert protocol['r72_archive']['sha256'] == PRIOR_ARCHIVE_SHA
    assert pinned_bytes(repo, 'docs/thesis/evidence/boundary-context-r73/crop-protocol.json') == members['protocol.json']
    for path, digest in summary['analysis_source_sha256'].items():
        assert sha(pinned_bytes(repo, path)) == digest, path
    for path, digest in summary['reference_input_sha256'].items():
        assert sha(pinned_bytes(repo, path)) == digest, path
    # The extracted inventory is intentionally the pre-package inventory.
    extracted_inventory = read(root, 'inventory.json')
    assert set(extracted_inventory) == set(members) - {'inventory.json', 'source.json'}
    for name, spec in extracted_inventory.items():
        data = (root / name).read_bytes()
        assert data == members[name]
        assert spec == {'bytes': len(data), 'sha256': sha(data)}

    old_outputs = decoded(old_members, 'predictions.json.gz')
    old_selected = decoded(old_members, 'selected-indices.json.gz')
    old_groups = decoded(old_members, 'trigger-groups.json.gz')
    old_rows = decoded(old_members, 'crop-lineage.json.gz')
    old_decisions = decoded(old_members, 'confirmation-decisions.json.gz')
    old_native = decoded(old_members, 'native-baseline.json.gz')
    old_calls = decoded(old_members, 'inference-calls.json.gz')
    outputs = decoded(members, 'predictions.json.gz')
    selected = decoded(members, 'selected-indices.json.gz')
    saved_groups = decoded(members, 'trigger-groups.json.gz')
    saved_rows = decoded(members, 'crop-lineage.json.gz')
    saved_decisions = decoded(members, 'confirmation-decisions.json.gz')
    calls = decoded(members, 'inference-calls.json.gz')
    controls = decoded(members, 'runtime-controls.json.gz')
    assert summary['r72_baseline_records_sha256'] == sha(encoded(old_outputs))
    assert summary['r72_crop_records_sha256'] == sha(encoded(old_rows))
    call_lookup = {(c['model'], c['image'], c['group_id'], c['purpose']): c for c in calls}
    assert len(call_lookup) == len(calls) == 5
    assert [c['purpose'] for c in calls] == ['old_window_control'] * 2 + ['changed_window'] * 3
    old_crop_calls = {(c['model'], c['image'], c['group_id']): c for c in old_calls if 'group_id' in c}

    baseline, rebuilt_groups, geometry, removals_by_image = {}, {}, [], {}
    for role in ROLES:
        baseline[role] = complete_baseline(old_native[role])
        equivalent(baseline[role], old_outputs[role]['baseline'], role + '/native_baseline')
        assert outputs[role]['baseline'] == old_outputs[role]['baseline']
        rebuilt_groups[role], removals_by_image[role] = {}, {}
        for image, records in sorted(baseline[role].items()):
            broad = independent_groups(records)
            narrow = independent_groups(records, True)
            keep, removals = qualified_selection(records)
            removals_by_image[role][image] = removals
            requested = [g for g in broad if any(r['original_index'] in g['prediction_indices'] for r in removals)]
            equivalent({'broad_groups': broad, 'narrow_groups': narrow, 'requested_groups': requested},
                       old_groups[role][image], 'old_groups/' + role + '/' + image)
            assert keep == old_selected[role]['corner_qualified_suppression'][image]
            rebuilt_groups[role][image] = [new_window(g) for g in requested]
            for before, after in zip(requested, rebuilt_groups[role][image]):
                geometry.append({'model': role, 'image': image, 'group_id': before['group_id'],
                                 'union_bbox_xyxy': before['union_bbox_xyxy'],
                                 'before': before['crop_xyxy'], 'after': after['crop_xyxy'],
                                 'changed': before['crop_xyxy'] != after['crop_xyxy'],
                                 'reuse_r72_crop_records': before['crop_xyxy'] == after['crop_xyxy']})
    equivalent(rebuilt_groups, saved_groups, 'nine_new_windows')
    equivalent(geometry, decoded(members, 'geometry-ledger.json.gz'), 'geometry_ledger')
    changed = [row for row in geometry if row['changed']]
    assert len(geometry) == 9 and len(changed) == 3
    assert sum(row['reuse_r72_crop_records'] for row in geometry) == 6
    assert [{k: r[k] for k in ('model', 'image', 'group_id', 'before', 'after')} for r in changed] == protocol['contract']['changed_windows']

    expected_controls = []
    for role in ROLES:
        control_item = next(row for row in changed if row['model'] == role)
        image, gid = control_item['image'], control_item['group_id']
        call = call_lookup[(role, image, gid, 'old_window_control')]
        archived_call = old_crop_calls[(role, image, gid)]
        group = next(g for g in old_groups[role][image]['requested_groups'] if g['group_id'] == gid)
        assert call['crop_xyxy'] == group['crop_xyxy']
        check_transform(call, 768, group['crop_xyxy'][2] - group['crop_xyxy'][0],
                        group['crop_xyxy'][3] - group['crop_xyxy'][1])
        for key in ('input_tensor_shape', 'input_tensor_sha256', 'unclipped_keypoints',
                    'transform', 'view_bgr_pixel_sha256', 'native_output_count'):
            assert call[key] == archived_call[key], (role, key)
        rebuilt = reconstruct_crop(old_rows[role][image][gid], call, group)
        expected_controls.append({'model': role, 'image': image, 'group_id': gid,
                                  'rows_exact': True, 'trace_exact': True,
                                  'crop_rows_sha256': sha(encoded(rebuilt)),
                                  'new_window_inference_started': False})
    assert expected_controls == controls
    for call in calls:
        verify_raster(call, args.images / (call['image'] + '.png'))

    reconstructed_rows, reconstructed_old_rows = {}, {}
    crop_counts, decision_counts = {}, {}
    decision_comparison = []
    for role in ROLES:
        reconstructed_rows[role], reconstructed_old_rows[role] = {}, {}
        count = Counter()
        decision_counts[role] = {'proposed': 0, 'old_confirmed': 0, 'new_confirmed': 0}
        for image, records in sorted(baseline[role].items()):
            reconstructed_rows[role][image], reconstructed_old_rows[role][image] = {}, {}
            groups = rebuilt_groups[role][image]
            assert set(saved_rows[role][image]) == {g['group_id'] for g in groups}
            for group in groups:
                gid = group['group_id']
                old_group = next(g for g in old_groups[role][image]['requested_groups'] if g['group_id'] == gid)
                old_call = old_crop_calls[(role, image, gid)]
                old_rebuilt = reconstruct_crop(old_rows[role][image][gid], old_call, old_group)
                reconstructed_old_rows[role][image][gid] = old_rebuilt
                changed_window = group['crop_xyxy'] != old_group['crop_xyxy']
                call = call_lookup[(role, image, gid, 'changed_window')] if changed_window else old_call
                if not changed_window:
                    assert saved_rows[role][image][gid] == old_rows[role][image][gid]
                assert call['crop_xyxy'] == group['crop_xyxy']
                check_transform(call, 768, group['crop_xyxy'][2] - group['crop_xyxy'][0],
                                group['crop_xyxy'][3] - group['crop_xyxy'][1])
                rebuilt = reconstruct_crop(saved_rows[role][image][gid], call, group)
                reconstructed_rows[role][image][gid] = rebuilt
                count['groups'] += 1
                count['changed_groups' if changed_window else 'reused_groups'] += 1
                count['native_outputs'] += len(rebuilt)
                count['boundary_rejected'] += sum(not row['retained_for_pool'] for row in rebuilt)
                count['invalid_unclipped_points'] += sum(bool(point['invalid_reasons']) for row in rebuilt for point in row['point_mapping'])
                count['new_native_outputs' if changed_window else 'reused_native_outputs'] += len(rebuilt)
            new_decisions, previous_decisions = [], []
            for removal in removals_by_image[role][image]:
                group = next(g for g in groups if removal['original_index'] in g['prediction_indices'])
                gid = group['group_id']
                assert removal['suppressor_original_index'] in group['prediction_indices']
                old_group = next(g for g in old_groups[role][image]['requested_groups'] if g['group_id'] == gid)
                newer = {'group_id': gid, 'crop_xyxy': group['crop_xyxy'],
                         **confirm(records, removal, reconstructed_rows[role][image][gid])}
                older = {'group_id': gid, 'crop_xyxy': old_group['crop_xyxy'],
                         **confirm(records, removal, reconstructed_old_rows[role][image][gid])}
                new_decisions.append(newer)
                previous_decisions.append(older)
                decision_counts[role]['proposed'] += 1
                decision_counts[role]['old_confirmed'] += older['confirmed']
                decision_counts[role]['new_confirmed'] += newer['confirmed']
                decision_comparison.append({'model': role, 'image': image, 'group_id': gid,
                    'proposed_removed_final_id': f"P{removal['original_index'] + 1:03d}",
                    'retained_final_id': f"P{removal['suppressor_original_index'] + 1:03d}",
                    'old_confirmed': older['confirmed'], 'new_confirmed': newer['confirmed'],
                    'old_overlap_candidate_count': older['overlap_candidate_count'],
                    'new_overlap_candidate_count': newer['overlap_candidate_count'],
                    'new_native_indices': [c['native_index'] for c in newer['crop_candidates']],
                    'new_reasons': newer['unconfirmed_reasons']})
            equivalent(previous_decisions, old_decisions[role][image], 'previous_confirmation')
            equivalent(new_decisions, saved_decisions[role][image], 'new_confirmation')
            proposed_indices = {r['original_index'] for r in removals_by_image[role][image]}
            old_deleted = {r['original_index'] for r in previous_decisions if r['confirmed']}
            new_deleted = {r['original_index'] for r in new_decisions if r['confirmed']}
            identities = {
                'baseline': list(range(len(records))),
                'corner_qualified_suppression': [i for i in range(len(records)) if i not in proposed_indices],
                'r72_context_confirmation': [i for i in range(len(records)) if i not in old_deleted],
                'ten_percent_min256_confirmation': [i for i in range(len(records)) if i not in new_deleted],
            }
            for variant in VARIANTS:
                assert identities[variant] == selected[role][variant][image]
                equivalent([records[i] for i in identities[variant]], outputs[role][variant][image], 'survivor_records')
                assert outputs[role][variant][image] == [old_outputs[role]['baseline'][image][i] for i in identities[variant]]
            for variant, old_variant in [('baseline', 'baseline'),
                                         ('corner_qualified_suppression', 'corner_qualified_suppression'),
                                         ('r72_context_confirmation', 'crop_confirmed_suppression')]:
                assert outputs[role][variant][image] == old_outputs[role][old_variant][image]
        crop_counts[role] = dict(count)
        assert outputs[role]['ten_percent_min256_confirmation'] == outputs[role]['baseline']
    assert sum(v['proposed'] for v in decision_counts.values()) == 10
    assert {r: v['new_confirmed'] for r, v in decision_counts.items()} == summary['crop_confirmations']

    reference_text = decoded(members, 'reference-labels.json.gz')
    old_reference_text = decoded(old_members, 'reference-labels.json.gz')
    assert reference_text['r67'] == old_reference_text['r67']
    refs = {r: {im: parse_labels(t) for im, t in ims.items()} for r, ims in reference_text.items()}
    expected = deepcopy(refs['r67'])
    expected['new_000090'][38]['bbox_xyxy'][2] = 615.
    assert expected == refs['r73']
    for image, value in reference_text['r73'].items():
        path = f'data/reviews/fronts-2026-11-29-r73/labels/{image}.txt'
        assert value.encode() == pinned_bytes(repo, path)
    saved_scores = decoded(members, 'per-image.json.gz')
    saved_states = decoded(members, 'target-states.json.gz')
    old_scores = decoded(old_members, 'per-image.json.gz')
    independent_states, matrix = {}, []
    for role in ROLES:
        independent_states[role] = {}
        for variant in VARIANTS:
            independent_states[role][variant] = {}
            for reference in REFERENCES:
                all_scores, all_states = {}, []
                known = {str(k): {'fronts': 0, 'matched': 0, 'missed': 0} for k in range(3)}
                for image, targets in sorted(refs[reference].items()):
                    sc, states = score(targets, outputs[role][variant][image], image)
                    equivalent(sc, saved_scores[role][variant][reference][image], 'per_image/' + role + '/' + variant + '/' + reference + '/' + image)
                    all_scores[image] = sc
                    all_states.extend(states)
                    for target, state in zip(targets, states):
                        group = known[str(sum(p[2] == 2 for p in target['keypoints']))]
                        group['fronts'] += 1
                        group['matched'] += state['detected']
                        group['missed'] += not state['detected']
                equivalent(all_states, saved_states[role][variant][reference], 'all_states')
                independent_states[role][variant][reference] = {(s['image'], s['reference_index']): s for s in all_states}
                result = aggregate(all_scores, all_states)
                d, p = result['detection'], result['pairs']
                matrix.append({'model': role, 'variant': variant, 'reference': reference,
                    'method': role + '/' + variant, 'fronts': d['gold_count'], 'outputs': d['prediction_count'],
                    'matched': d['tp'], 'missed': d['fn'], 'extras': d['fp'], 'duplicates': d['duplicate_fp'],
                    'other_extras': d['other_fp'], 'eligible_pairs': p['eligible'], 'within5': p['within5'],
                    'within10': p['within10'], 'complete_pair_missed_boxes': p['missed_box'],
                    'matched_pair_unavailable': p['matched_pair_unavailable'], 'known_corner_groups': known,
                    'empty_scene_outputs': sum(len(outputs[role][variant][im]) for im in refs[reference] if not refs[reference][im])})
                old_variant = {'baseline': 'baseline', 'corner_qualified_suppression': 'corner_qualified_suppression',
                               'r72_context_confirmation': 'crop_confirmed_suppression'}.get(variant)
                if reference == 'r67' and old_variant:
                    equivalent(all_scores, old_scores[role][old_variant]['r67'], 'prior_scores_preserved')
    assert len(matrix) == 16
    equivalent(matrix, summary['matrix'], 'all_16_matrix_rows')
    csv_rows = list(csv.DictReader(io.StringIO(members['matrix.csv'].decode())))
    assert csv_rows == [{k: str(v) for k, v in row.items() if k != 'known_corner_groups'} for row in matrix]

    paired = decoded(members, 'paired-targets.json.gz')
    seen, paired_changes = set(), Counter()
    for row in paired:
        role, variant, reference = row['model'], row['variant'], row['reference']
        image, gi = row['image'], row['reference_index']
        identity = (role, variant, reference, image, gi)
        assert identity not in seen
        seen.add(identity)
        before = independent_states[role]['baseline'][reference][(image, gi)]
        after = independent_states[role][variant][reference][(image, gi)]
        bi, ai = before['prediction_index'], after['prediction_index']
        native_ai = selected[role][variant][image][ai] if ai is not None else None
        bp = outputs[role]['baseline'][image][bi] if bi is not None else None
        ap = outputs[role][variant][image][ai] if ai is not None else None
        bc, ac = corners(refs[reference][image][gi], bp), corners(refs[reference][image][gi], ap)
        equivalent(row['before'], {**before, 'baseline_prediction_index': bi, 'known_corner_outcomes': bc}, 'paired_before')
        equivalent(row['after'], {**after, 'baseline_prediction_index': native_ai, 'known_corner_outcomes': ac}, 'paired_after')
        flags = {'detection_gain': not before['detected'] and after['detected'],
                 'detection_loss': before['detected'] and not after['detected'],
                 'baseline_identity_changed': bi != native_ai}
        for key, value in flags.items():
            assert row[key] == value
            paired_changes[role + '/' + variant + '/' + reference + '/' + key] += value
        assert row['reference_id'] == f'{reference}/{image}/R{gi+1:03d}'
    assert len(seen) == 2 * 3 * sum(len(ts) for ims in refs.values() for ts in ims.values()) == 7896

    execution_path = root / 'notebook-execution.json'
    execution = read(root, execution_path.name)
    cells = verify_execution(root, repo, execution, source, summary, archive_path)
    for image in summary['image_inputs']:
        assert sha((args.images / (image['id'] + '.png')).read_bytes()) == image['image_sha256']
    for role, runtime in summary['runtime'].items():
        assert runtime['device'] == 'cpu'
        assert runtime['packages'] == protocol['contract']['runtime_packages']
        assert runtime['cpu_threads'] == runtime['cpu_threads_after_inference'] == 8
        assert runtime['cpu_interop_threads'] == runtime['cpu_interop_threads_after_inference'] == 1
        for key in ('native_sources_sha256', 'torchvision_source_sha256', 'frozen_fused_state_sha256'):
            assert runtime[key] == old_summary['runtime'][role][key]
        assert runtime['checkpoint_file_unchanged'] and runtime['frozen_fused_state_unchanged']
        assert summary['checkpoints'][role]['sha256'] == protocol['contract']['checkpoint_sha256'][role]

    receipt = {
        'schema': 'cassette-crop-margin-r73-independent-verification-v1',
        'status': 'passed', 'reviewer': 'current_case_audit',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'verifier_sha256': sha(Path(__file__).read_bytes()),
        'source_commit': SOURCE_COMMIT, 'protocol_sha256': PROTOCOL_SHA,
        'package': {'filename': archive_path.name, 'bytes': archive_path.stat().st_size,
                    'sha256': sha(archive_path.read_bytes())},
        'prior_package': {'filename': old_path.name, 'bytes': old_path.stat().st_size,
                          'sha256': sha(old_path.read_bytes())},
        'execution_receipt': {'filename': execution_path.name, 'sha256': sha(execution_path.read_bytes())},
        'notebook': execution['notebook'], 'executed_notebook': execution['executed_notebook'],
        'cell_logs': cells,
        'independence': 'No detector inference and no repository implementation imports. R72 independent arithmetic helpers were carried forward. Baselines, groups, mappings, confirmation and matching are reconstructed from native archived records.',
        'numeric_comparison': 'Record identities and counts are exact. Independently evaluated scalar arithmetic is compared with absolute tolerance 1e-10. Archived output preservation, six reused crop arrays, control trace fields and control row digests are exact.',
        'checks': {
            'source_and_protocol_bound_to_published_commit': True,
            'all_zip_members_and_extracted_members_verified': True,
            'both_native_baselines_reconstructed': True,
            'all_nine_prediction_only_windows_reconstructed': True,
            'six_unchanged_groups_reused_exactly': True,
            'three_changed_windows_reconstructed': True,
            'five_recorded_calls_verified': True,
            'two_old_window_control_repeats_exact': True,
            'both_control_calls_precede_changed_window_calls': True,
            'all_five_bgr_rasters_and_preprocessed_tensors_rebuilt': True,
            'all_crop_coordinate_mapping_and_artificial_edges_rebuilt': True,
            'unclipped_half_open_corner_validity_rebuilt': True,
            'all_ten_confirmation_decisions_rebuilt': True,
            'all_previous_confirmation_decisions_rebuilt': True,
            'all_survivors_preserve_baseline_records_and_order': True,
            'new_arm_outputs_equal_whole_baseline_for_both_models': True,
            'all_16_method_reference_rows_recomputed': True,
            'all_320_per_image_measurements_recomputed': True,
            'all_7896_paired_target_rows_recomputed': True,
            'r73_reference_diff_is_only_xmax_620_to_615': True,
            'all_four_executed_cells_and_logs_verified': True,
            'runtime_model_and_checkpoint_bindings_verified': True,
        },
        'counts': {'windows': 9, 'reused_windows': 6, 'changed_windows': 3,
                   'recorded_crop_calls': 5, 'old_window_control_repeats': 2,
                   'setup_zero_image_warmups_recorded': 2, 'new_confirmation_decisions': 10,
                   'matrix_rows': 16, 'per_image_rows': 320, 'paired_target_rows': 7896},
        'crop_counts': crop_counts, 'confirmation_counts': decision_counts,
        'geometry': geometry, 'decision_comparison': decision_comparison,
        'matrix': matrix,
        'source_files_sha256': summary['analysis_source_sha256'],
        'reference_files_sha256': summary['reference_input_sha256'],
        'limitations': [
            'Saved native model outputs are the audit inputs. The verifier does not rerun the neural network.',
            'Old control repeats retain fresh unclipped points and tensor traces. Their complete mapped-row equality is independently checked through the recorded SHA256 digest against reconstructed R72 rows.',
            'The crop-window rule also changes magnification at the fixed 768 input size.',
            'Evaluation uses the existing development photographs.'
        ],
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_bytes(encoded(receipt))
    print(json.dumps({'status': receipt['status'], 'counts': receipt['counts'],
                      'confirmation_counts': decision_counts, 'crop_counts': crop_counts,
                      'receipt': str(args.receipt), 'receipt_sha256': sha(args.receipt.read_bytes())}, indent=2))


if __name__ == '__main__':
    main()


