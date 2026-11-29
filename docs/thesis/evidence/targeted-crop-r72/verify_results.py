#!/usr/bin/env python3
"""Independent R72 arithmetic replay. Imports no repository implementation."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import io
import json
import math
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--execution-receipt', type=Path)
    args = parser.parse_args()
    root = args.results
    inventory = read(root, 'inventory.json')
    for name,spec in inventory.items():
        data = (root/name).read_bytes()
        assert spec == {'bytes':len(data),'sha256':sha(data)}, name
    summary, protocol = read(root,'summary.json'), read(root,'protocol.json')
    assert summary['protocol_sha256'] == sha((root/'protocol.json').read_bytes())
    equivalent(summary['implementation_contract'],protocol['inference_contract'],'inference_contract')
    archive_path = args.archive or root/'baomai-targeted-crop-r72-results.zip'
    package = None
    if archive_path.is_file():
        with ZipFile(archive_path) as archive:
            assert archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist()))
            zipped = {name:archive.read(name) for name in archive.namelist()}
        zi = json.loads(zipped['inventory.json'])
        assert set(zipped) == set(zi) | {'inventory.json'}
        for name,spec in zi.items():
            assert spec == {'bytes':len(zipped[name]),'sha256':sha(zipped[name])},name
        for name in inventory:
            assert (root/name).read_bytes() == zipped[name], name
        source = json.loads(zipped['source.json'])
        package = {'filename':archive_path.name,'bytes':archive_path.stat().st_size,'sha256':sha(archive_path.read_bytes())}
    else:
        source = read(root,'source.json')
    assert source['analysis_source_sha256'] == summary['analysis_source_sha256']
    assert source['protocol_sha256'] == summary['protocol_sha256'] and source['checkpoints'] == summary['checkpoints']
    source_commit = source['source_commit']
    assert len(source_commit) == 40 and all(c in '0123456789abcdef' for c in source_commit)
    if args.source_root:
        for path,digest in summary['analysis_source_sha256'].items():
            assert sha((args.source_root/path).read_bytes()) == digest, path
        assert sha((args.source_root/'docs/thesis/evidence/targeted-crop-r72/protocol.json').read_bytes()) == summary['protocol_sha256']

    outputs = read(root,'predictions.json.gz')
    native = read(root,'native-baseline.json.gz')
    selected = read(root,'selected-indices.json.gz')
    saved_groups = read(root,'trigger-groups.json.gz')
    crop_rows = read(root,'crop-lineage.json.gz')
    decisions = read(root,'confirmation-decisions.json.gz')
    calls = read(root,'inference-calls.json.gz')
    call_index = {c['call_id']:c for c in calls}
    assert len(calls) == len(call_index)
    independent_baselines, independent_group_rows = {}, {}
    expected_counts = {}
    boundary_total,invalid_total,native_crop_total,decision_total,requested_total = 0,0,0,0,0
    for role in ROLES:
        baseline = complete_baseline(native[role])
        independent_baselines[role] = baseline
        equivalent(baseline,outputs[role]['baseline'],'baseline/'+role)
        independent_group_rows[role] = {}
        count = Counter()
        reasons = Counter()
        count['baseline_outputs'] = sum(len(v) for v in baseline.values())
        for image, records in baseline.items():
            for view in ('original','reflected'):
                call = call_index[f'{role}/baseline/{view}/{image}']
                check_transform(call,1280,1280,720)
                assert call['native_output_count'] == len(native[role][view][image])
            broad,narrow = independent_groups(records), independent_groups(records,True)
            keep,removals = qualified_selection(records)
            requested = [g for g in broad if any(r['original_index'] in g['prediction_indices'] for r in removals)]
            expected_groups = {'broad_groups':broad,'narrow_groups':narrow,'requested_groups':requested}
            independent_group_rows[role][image] = expected_groups
            equivalent(expected_groups,saved_groups[role][image],'groups/'+role+'/'+image)
            assert set(crop_rows[role][image]) == {g['group_id'] for g in requested}
            count.update(broad_groups=len(broad),narrow_groups=len(narrow),requested_crop_groups=len(requested),
                         requested_photographs=bool(requested),r69_proposed_removals=len(removals))
            for group in requested:
                requested_total += 1
                call = call_index[f"{role}/crop/{image}/{group['group_id']}"]
                x0,y0,x1,y1 = group['crop_xyxy']
                check_transform(call,768,x1-x0,y1-y0)
                assert call['crop_xyxy'] == group['crop_xyxy']
                rows = crop_rows[role][image][group['group_id']]
                assert len(rows) == len(call['unclipped_keypoints']) == call['native_output_count'] <= 300
                for index,row in enumerate(rows):
                    boundary,invalid = check_crop_row(row,call,index,group)
                    count.update(native_crop_outputs=1,boundary_rejected=boundary,invalid_native_crop_points=invalid)
                    boundary_total += boundary; invalid_total += invalid; native_crop_total += 1
            expected_decisions = []
            for removal in removals:
                component = [g for g in requested if removal['original_index'] in g['prediction_indices']]
                assert len(component) == 1 and removal['suppressor_original_index'] in component[0]['prediction_indices']
                g = component[0]
                expected_decisions.append({'group_id':g['group_id'],'crop_xyxy':g['crop_xyxy'],
                                           **confirm(records,removal,crop_rows[role][image][g['group_id']])})
            equivalent(expected_decisions,decisions[role][image],'decisions/'+role+'/'+image)
            deleted = {r['original_index'] for r in expected_decisions if r['confirmed']}
            ids = {'baseline':list(range(len(records))),'corner_qualified_suppression':keep,
                   'crop_confirmed_suppression':[i for i in range(len(records)) if i not in deleted]}
            assert set(keep) <= set(ids['crop_confirmed_suppression'])
            for arm in ARMS:
                assert selected[role][arm][image] == ids[arm] == sorted(ids[arm])
                equivalent([records[i] for i in ids[arm]],outputs[role][arm][image],'whole_pose/'+role+'/'+arm+'/'+image)
            count['crop_confirmed_removals'] += len(deleted)
            reasons.update(reason for r in expected_decisions for reason in r['unconfirmed_reasons'])
            decision_total += len(expected_decisions)
        expected_counts[role] = {**dict(count),'unconfirmed_reasons':dict(reasons)}
        equivalent(expected_counts[role],summary['crop_counts'][role],'crop_counts/'+role)
    assert len(calls) == 80 + requested_total

    gates = read(root,'control-gates.json.gz')
    assert gates['reviewed_labels']['passed'] and gates['reviewed_labels']['all_records_exact']
    assert summary['reviewed_control_records_exact'] and not gates['reviewed_labels']['crop_inference_started']
    assert summary['supplied_archive_matching_corner_outcomes_equal'] == gates['original_labels']['matching_and_corner_outcomes_all_equal']
    if args.source_root:
        ctrl = args.source_root/'docs/thesis/evidence/current-proposals-r69'
        equivalent(read(ctrl,'native-predictions.json.gz')['fresh_cpu'],native['reviewed_labels'],'R69_native_control')
        equivalent(read(ctrl,'predictions.json.gz')['fresh_cpu']['two_view'],outputs['reviewed_labels']['baseline'],'R69_output_control')

    refs = {r:{im:parse_labels(t) for im,t in ims.items()} for r,ims in read(root,'reference-labels.json.gz').items()}
    saved_scores,saved_states,saved_measurements = read(root,'per-image.json.gz'),read(root,'target-states.json.gz'),read(root,'measurements.json.gz')
    scores,states,matrix = {},{},[]
    for role in ROLES:
        scores[role],states[role] = {},{}
        for arm in ARMS:
            scores[role][arm],states[role][arm] = {},{}
            for ref in REFERENCES:
                scores[role][arm][ref], all_states = {},[]
                group = {str(k):{'fronts':0,'matched':0,'missed':0} for k in range(3)}
                for image,targets in sorted(refs[ref].items()):
                    sc,st = score(targets,outputs[role][arm][image],image)
                    equivalent(sc,saved_scores[role][arm][ref][image],f'score/{role}/{arm}/{ref}/{image}')
                    scores[role][arm][ref][image] = sc
                    all_states.extend(st)
                    for gt,state in zip(targets,st):
                        g = group[str(sum(p[2]==2 for p in gt['keypoints']))]
                        g['fronts']+=1;g['matched']+=state['detected'];g['missed']+=not state['detected']
                states[role][arm][ref] = all_states
                equivalent(all_states,saved_states[role][arm][ref],f'states/{role}/{arm}/{ref}')
                measurement = aggregate(scores[role][arm][ref],all_states)
                equivalent(measurement,saved_measurements[role][arm][ref],f'aggregate/{role}/{arm}/{ref}')
                d,p = measurement['detection'],measurement['pairs']
                row = {'model':role,'variant':arm,'reference':ref,'method':role+'/'+arm,
                       'fronts':d['gold_count'],'outputs':d['prediction_count'],'matched':d['tp'],'missed':d['fn'],
                       'extras':d['fp'],'duplicates':d['duplicate_fp'],'other_extras':d['other_fp'],
                       'eligible_pairs':p['eligible'],'within5':p['within5'],'within10':p['within10'],
                       'complete_pair_missed_boxes':p['missed_box'],'matched_pair_unavailable':p['matched_pair_unavailable'],
                       'known_corner_groups':group,
                       'empty_scene_outputs':sum(len(outputs[role][arm][im]) for im in refs[ref] if not refs[ref][im])}
                matrix.append(row)
    equivalent({(r['model'],r['variant'],r['reference']):r for r in matrix},
               {(r['model'],r['variant'],r['reference']):r for r in summary['matrix']},'24_matrix_rows')
    assert len(matrix) == 24
    csv_rows = list(csv.DictReader(io.StringIO((root/'matrix.csv').read_text())))
    flattened = []
    for row in summary['matrix']:
        flat = {k:v for k,v in row.items() if k != 'known_corner_groups'}
        for known,values in row['known_corner_groups'].items():
            flat.update({f'known{known}_{key}':value for key,value in values.items()})
        flattened.append({key:str(value) for key,value in flat.items()})
    assert csv_rows == flattened

    lineage = read(root,'reference-lineage.json.gz')
    stable = {(r['image'],r['candidate_index']):r['stable_id'] for r in lineage}
    indexed = {role:{arm:{ref:{(s['image'],s['reference_index']):s for s in ss} for ref,ss in rr.items()}
                    for arm,rr in aa.items()} for role,aa in states.items()}
    paired_rows = read(root,'paired-targets.json.gz')
    seen = set()
    keys = ('detection_gain','detection_loss','source_changed','pair_within5_gain','pair_within5_loss','pair_within10_gain','pair_within10_loss')
    totals = {role:{arm:{ref:{**dict.fromkeys(keys,0),'detection_gain_ids':[],'detection_loss_ids':[]} for ref in REFERENCES}
                    for arm in ARMS[1:]} for role in ROLES}
    known_changes = {role:{arm:{ref:0 for ref in REFERENCES} for arm in ARMS[1:]} for role in ROLES}
    for row in paired_rows:
        role,arm,ref,image,gi = row['model'],row['variant'],row['reference'],row['image'],row['reference_index']
        key=(role,arm,ref,image,gi)
        assert key not in seen;seen.add(key)
        before,after = indexed[role]['baseline'][ref][(image,gi)],indexed[role][arm][ref][(image,gi)]
        bi,ai = before['prediction_index'],after['prediction_index']
        bp = outputs[role]['baseline'][image][bi] if bi is not None else None
        ap = outputs[role][arm][image][ai] if ai is not None else None
        original_ai = selected[role][arm][image][ai] if ai is not None else None
        bc,ac = corners(refs[ref][image][gi],bp),corners(refs[ref][image][gi],ap)
        equivalent(row['before'],{**before,'baseline_prediction_index':bi,'known_corner_outcomes':bc},'paired_before')
        equivalent(row['after'],{**after,'baseline_prediction_index':original_ai,'known_corner_outcomes':ac},'paired_after')
        expected = {'detection_gain':not before['detected'] and after['detected'], 'detection_loss':before['detected'] and not after['detected'],
                    'source_changed':bi!=original_ai,'pair_within5_gain':not before['within5'] and after['within5'],
                    'pair_within5_loss':before['within5'] and not after['within5'],
                    'pair_within10_gain':not before['within10'] and after['within10'],
                    'pair_within10_loss':before['within10'] and not after['within10']}
        assert row['reference_id']==f'{ref}/{image}/R{gi+1:03d}' and row['known_corners']==len(bc)
        assert row['stable_reference_id']==(stable[(image,gi)] if ref=='r67' else row['reference_id'])
        for name,value in expected.items():
            assert row[name]==value;totals[role][arm][ref][name]+=value
        for name in ('detection_gain','detection_loss'):
            if expected[name]:totals[role][arm][ref][name+'_ids'].append(row['reference_id'])
        known_changes[role][arm][ref] += bc != ac
    assert len(seen)==4*sum(len(g) for ims in refs.values() for g in ims.values())
    equivalent(totals,summary['paired_changes'],'paired_change_totals')
    counterexample = [r for r in paired_rows if r['model']=='original_labels' and r['reference']=='r67'
                     and r['image']=='new_000009' and r['reference_index']==11]
    equivalent(counterexample,summary['counterexample'],'supplied_R012_counterexample')
    assert len(counterexample)==2

    output_rows = read(root,'output-states.json.gz')
    output_seen = set()
    for row in output_rows:
        role,arm,ref,image,pi=row['model'],row['variant'],row['reference'],row['image'],row['prediction_index']
        key=(role,arm,ref,image,pi);assert key not in output_seen;output_seen.add(key)
        sc=scores[role][arm][ref][image]
        matches={m['prediction_index']:m['gold_index'] for m in sc['matches']}
        assert row['status']==('matched' if pi in matches else 'duplicate' if pi in sc['duplicate_prediction_indices'] else 'other_extra')
        assert row['reference_index']==matches.get(pi) and row['baseline_prediction_index']==selected[role][arm][image][pi]
    assert len(output_seen)==4*sum(len(v) for role in outputs.values() for arm in role.values() for v in arm.values())

    coverage_binding = None
    if (root/'coverage-summary.json').is_file():
        cs,cg,ct = read(root,'coverage-summary.json'),read(root,'coverage-groups.json.gz'),read(root,'coverage-targets.json.gz')
        ci = read(root,'coverage-inventory.json')
        for name,spec in ci.items():
            data=(root/name).read_bytes();assert spec=={'bytes':len(data),'sha256':sha(data)},name
        assert cs['protocol_sha256']==summary['protocol_sha256']
        equivalent(cs['coverage_contract'],protocol['coverage_contract'],'coverage_contract')
        expected_cg={trigger:{im:independent_group_rows['reviewed_labels'][im][name] for im in sorted(independent_baselines['reviewed_labels'])}
                     for trigger,name in (('box_overlap','broad_groups'),('box_and_corner_agreement','narrow_groups'))}
        equivalent(cg,expected_cg,'coverage_groups')
        assert cs['prediction_only_groups_sha256']==sha(encoded(cg))
        assert cs['baseline_records_sha256']==sha(encoded(independent_baselines['reviewed_labels']))
        coverage_seen=set();coverage_totals={trigger:Counter() for trigger in cg}
        for row in ct:
            trigger,image,gi=row['trigger'],row['image'],row['reference_index']
            key=(trigger,image,gi);assert key not in coverage_seen;coverage_seen.add(key)
            target=refs['r67'][image][gi];b=target['bbox_xyxy'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            cover=[]
            for g in cg[trigger][image]:
                x0,y0,x1,y1=g['crop_xyxy']
                cover.append({'group_id':g['group_id'],'crop_xyxy':g['crop_xyxy'],
                              'fully_contained':x0<=b[0] and y0<=b[1] and x1>=b[2] and y1>=b[3],
                              'centre_contained':x0<=cx<x1 and y0<=cy<y1})
            equivalent(cover,row['crop_coverage'],'target_crop_coverage')
            full,centre=any(v['fully_contained'] for v in cover),any(v['centre_contained'] for v in cover)
            detected=indexed['reviewed_labels']['baseline']['r67'][(image,gi)]['detected']
            assert row['fully_contained']==full and row['centre_contained']==centre and row['detected']==detected
            assert row['known_corners']==sum(p[2]==2 for p in target['keypoints'])
            equivalent(row['bbox_xyxy'],b,'coverage_reference_box')
            assert row['reference_id']==f'r67/{image}/R{gi+1:03d}' and row['stable_reference_id']==stable[(image,gi)]
            coverage_totals[trigger].update(fronts=1,fully_contained=full,centre_contained=centre,missed_fronts=not detected,
                                            missed_fully_contained=not detected and full,missed_centre_contained=not detected and centre)
        assert len(coverage_seen)==2*sum(len(g) for g in refs['r67'].values())
        for trigger,count in coverage_totals.items():
            flat=[g for groups in cg[trigger].values() for g in groups]
            expected={**dict(count),'groups':len(flat),'photographs_with_groups':sum(bool(g) for g in cg[trigger].values()),
                      'triggering_edges':sum(len(g['edges']) for g in flat),'group_member_predictions':sum(len(g['prediction_indices']) for g in flat),
                      'crop_area_sum_px':sum((g['crop_xyxy'][2]-g['crop_xyxy'][0])*(g['crop_xyxy'][3]-g['crop_xyxy'][1]) for g in flat),
                      'missed_fully_contained_ids':[r['reference_id'] for r in ct if r['trigger']==trigger and not r['detected'] and r['fully_contained']],
                      'missed_outside_centres_ids':[r['reference_id'] for r in ct if r['trigger']==trigger and not r['detected'] and not r['centre_contained']]}
            equivalent(expected,cs['trigger_coverage'][trigger],'coverage_totals/'+trigger)
        equivalent(cs['baseline_measurement'],saved_measurements['reviewed_labels']['baseline']['r67'],'coverage_baseline_measurement')
        coverage_binding={'target_rows':len(ct),'summary_sha256':sha((root/'coverage-summary.json').read_bytes()),'trigger_coverage':cs['trigger_coverage']}

    execution_binding=None
    if args.execution_receipt:
        ed=args.execution_receipt.read_bytes();ex=json.loads(ed)
        assert ex['status']=='passed' and ex['source_commit']==source_commit and ex['protocol_sha256']==summary['protocol_sha256']
        assert ex['input_notebook_unchanged'] and ex['source_checkout_clean'] and len(ex['cells'])==4
        assert ex['package']==package and ex['source_sha256']==summary['analysis_source_sha256']
        assert ex['checkpoints']==summary['checkpoints'] and ex['runtime']==summary['runtime']
        for cell in ex['cells']:
            assert cell['status']=='passed' and cell['source_unchanged']
            assert sha((args.execution_receipt.parent/cell['log']).read_bytes())==cell['log_sha256']
        executed_data=(args.execution_receipt.parent/ex['executed_notebook']['path']).read_bytes()
        assert len(executed_data)==ex['executed_notebook']['bytes'] and sha(executed_data)==ex['executed_notebook']['sha256']
        executed=json.loads(executed_data)
        for cell in ex['cells']:
            code=executed['cells'][cell['notebook_cell_index']]['source']
            assert sha((''.join(code) if isinstance(code,list) else code).encode())==cell['source_sha256']
        execution_binding={'receipt_sha256':sha(ed),'source_commit':source_commit,'code_cells_passed':4,
                           'notebook':ex['notebook'],'executed_notebook':ex['executed_notebook']}

    expected_record_counts={'baseline_forward_calls':80,'crop_forward_calls':requested_total,'forward_calls':len(calls),
                            'matrix_rows':len(matrix),'paired_targets':len(paired_rows)}
    assert expected_record_counts==summary['record_counts']

    receipt={'schema':'r72-independent-numerical-verification-v1','status':'passed','passed':True,
             'repository_functions_imported':False,'verifier_sha256':sha(Path(__file__).read_bytes()),
             'source_commit':source_commit,'source_files_bound':bool(args.source_root),'package':package,
             'input_inventory_sha256':sha((root/'inventory.json').read_bytes()),'summary_sha256':sha((root/'summary.json').read_bytes()),
             'protocol_sha256':summary['protocol_sha256'],'checkpoints':summary['checkpoints'],
             'verified':{'both_baselines_reflection_nms_and_corner_average':True,'prediction_only_trigger_components_and_windows':True,
                         'all_four_boundary_filters':True,'unclipped_point_mapping':True,'exactly_one_confirmation':True,
                         'whole_survivor_records_and_order':True,'crop_native_records':native_crop_total,
                         'boundary_rejected':boundary_total,'invalidated_native_points':invalid_total,'requested_crops':requested_total,
                         'removal_decisions':decision_total,'matrix_rows':len(matrix),'per_image_scores':480,
                         'paired_target_records':len(paired_rows),'output_state_records':len(output_rows),
                         'known_corner_change_counts':known_changes},
             'crop_counts':expected_counts,'r67_matrix':[r for r in matrix if r['reference']=='r67'],
             'r67_paired_changes':{role:{arm:totals[role][arm]['r67'] for arm in ARMS[1:]} for role in ROLES},
             'supplied_R012_counterexample':counterexample,'coverage':coverage_binding,'notebook_execution':execution_binding}
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    args.receipt.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','source_commit','package','verified','r67_matrix')},indent=2))


if __name__ == '__main__':
    main()

