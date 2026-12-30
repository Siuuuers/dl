#!/usr/bin/env python3
"""Independent cached R146 audit. No repository imports or detector execution."""
import argparse
from collections import Counter, deque
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

import cv2
import numpy as np

HEADS = ('one2many', 'one2one')
VIEWS = ('original', 'canvas_-20', 'canvas_-10', 'canvas_0', 'canvas_10', 'canvas_20')
PROTOCOL_SHA = '37838664a7a728b73d3cad48b16e1a4b793a47f5b816f81786dd01c4d21fdfe9'
SEAL_SHA = '886a922538335410d7cc35b2aa92db0b568356fc37d708cc8b910ab99f4b3104'
STATE_SHA = '208fbbe4e6f4ff5ad954efaceb4586e7de207a188b446fca4554b973acf9ab91'
checks = Counter()


def check(value, kind):
    if not value:
        raise AssertionError(kind)
    checks[kind] += 1


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def close(a, b, tolerance=1e-8):
    return a is None and b is None or a is not None and b is not None and abs(a-b) <= tolerance


def error_stats(values):
    return {'count': len(values), 'mean_px': statistics.mean(values) if values else None,
            'median_px': float(np.quantile(values, .5)) if values else None,
            'p95_px': float(np.quantile(values, .95)) if values else None}


def compare_stats(actual, values):
    expected = error_stats(values)
    check(all(close(actual[k], value) for k, value in expected.items()), 'error_summary_recomputed')


def rotation(angle):
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    basis = np.array([[c, -s], [s, c]], dtype=np.float64)
    offset = np.array([736., 736.]) - basis @ np.array([640., 360.])
    return np.column_stack((basis, offset))


def source_points(record, view):
    points = np.asarray(record['keypoints'], dtype=np.float64).copy()
    if view != 'original':
        angle = int(view.split('_')[1])
        basis = rotation(angle)[:, :2]
        points[:, :2] = (points[:, :2] - [736., 736.]) @ basis + [640., 360.]
    return points


def point_ok(point):
    return np.isfinite(point).all() and point[2] >= .5 and 0 <= point[0] < 1280 and 0 <= point[1] < 720


def box_ok(record):
    box = record['bbox_xyxy']
    return len(box) == 4 and np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    if not intersection:
        return 0.
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / (area_a + area_b - intersection)


def suppress(records, selected, threshold):
    kept, pairs = [], []
    for index in sorted(selected, key=lambda i: (-records[i]['confidence'], i)):
        owner = next((j for j in kept if iou(records[index]['bbox_xyxy'], records[j]['bbox_xyxy']) > threshold), None)
        if owner is None:
            kept.append(index)
        else:
            pairs.append((index, owner))
    return kept, pairs


def row_from_dense(array, head, anchor, original, legacy=False):
    row = array[0, :, anchor].copy()
    if head == 'one2many':
        center, half = row[:2].copy(), row[2:4] / np.float32(2)
        row[:2], row[2:4] = center-half, center+half
    box, points = row[:4], row[5:].reshape(2, 3)
    if original:
        box[[1, 3]] -= np.float32(8)
        points[:, 1] -= np.float32(8)
    width, height = (1280, 720) if original else (1472, 1472)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
    if legacy:
        points[:, 0] = np.clip(points[:, 0], 0, width)
        points[:, 1] = np.clip(points[:, 1], 0, height)
    return {'class_id': 0, 'bbox_xyxy': box.tolist(), 'confidence': float(row[4]), 'keypoints': points.tolist()}


def maximum_matching_size(graph):
    """Breadth-first augmenting paths, independent of implementation's DFS."""
    left, right = {}, {}
    for initial in graph:
        queue, seen_left, seen_right, parent = deque([initial]), {initial}, set(), {}
        free = None
        while queue and free is None:
            prediction = queue.popleft()
            for reference in graph[prediction]:
                if reference in seen_right:
                    continue
                seen_right.add(reference)
                parent[reference] = prediction
                if reference not in right:
                    free = reference
                    break
                next_prediction = right[reference]
                if next_prediction not in seen_left:
                    seen_left.add(next_prediction)
                    queue.append(next_prediction)
        if free is not None:
            reference = free
            while True:
                prediction = parent[reference]
                previous = left.get(prediction)
                left[prediction], right[reference] = reference, prediction
                if previous is None:
                    break
                reference = previous
    return len(left)


def parse_gold(raw):
    result = []
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        check(len(values) == 11 and values[0] == 0, 'selected_label_shape_and_class')
        _, x, y, w, h, lx, ly, lv, rx, ry, rv = values
        result.append({'class_id': 0,
            'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
            'keypoints': [[lx*1280, ly*720, lv], [rx*1280, ry*720, rv]]})
    return result


def audit_snapshot(gold, records, anchors, view, head, public, private):
    original = [source_points(row, view) for row in records]
    check(len(private['inverse_raw_point_records']) == len(records)
          and all(np.allclose(points, inverse['keypoints'], atol=1e-8, rtol=0)
                  and inverse['prediction_id'] == f'{view}/{head}/A{anchor}'
                  for points, inverse, anchor in zip(original, private['inverse_raw_point_records'], anchors)),
          'all_inverse_raw_points_and_view_anchor_ids')
    complete = [i for i, row in enumerate(gold) if all(p[2] == 2 for p in row['keypoints'])]
    eligible = [i for i, row in enumerate(records) if row['class_id'] == 0 and row['confidence'] > .25
                and len(original[i]) == 2 and all(point_ok(p) for p in original[i])]
    invalid = {i for i, row in enumerate(records) if not box_ok(row)}
    for radius in ('5', '10'):
        graph = {pi: [gi for gi in complete if max(np.linalg.norm(original[pi][:, :2] -
                 np.asarray(gold[gi]['keypoints'])[:, :2], axis=1)) <= int(radius)] for pi in eligible}
        maximum = maximum_matching_size(graph)
        measured, detailed = public['pairs'][radius], private['pairs'][radius]
        check(measured['matched_complete_pairs'] == maximum == len(detailed['matches']), 'independent_maximum_pair_cardinality')
        check(measured['complete_reference_pairs'] == len(complete)
              and measured['missing_complete_pairs'] == len(complete)-maximum
              and measured['eligible_output_pairs'] == len(eligible)
              and measured['outputs_above_fixed_confidence'] == len(records), 'pair_denominators_and_eligibility')
        matches = detailed['matches']
        owners = [m['gold_index'] for m in matches]
        predictions = [m['prediction_index'] for m in matches]
        check(len(set(owners)) == len(owners) and len(set(predictions)) == len(predictions)
              and all(m['gold_index'] in graph[m['prediction_index']] for m in matches), 'pair_matching_unique_and_geometrically_valid')
        degrees = Counter(gi for values in graph.values() for gi in values)
        check(measured['graph_edges'] == sum(map(len, graph.values()))
              and measured['predictions_with_multiple_reference_edges'] == sum(len(v)>1 for v in graph.values())
              and measured['references_with_multiple_prediction_edges'] == sum(v>1 for v in degrees.values()), 'matching_ambiguity_recomputed')
        check(measured['matched_pairs_on_invalid_box_outputs'] == sum(pi in invalid for pi in predictions), 'invalid_boxes_do_not_filter_pairs')
        errors = []
        for match in matches:
            pi, gi = match['prediction_index'], match['gold_index']
            pair_errors = np.linalg.norm(original[pi][:, :2] - np.asarray(gold[gi]['keypoints'])[:, :2], axis=1).tolist()
            check(np.allclose(pair_errors, match['endpoint_errors_px'], atol=1e-8, rtol=0), 'matched_pair_errors_recomputed')
            errors.extend(pair_errors)
        compare_stats(measured['conditional_matched_pair_endpoint_errors'], errors)
    matrix = np.array([[1., 0., 0.], [0., 1., 0.]]) if view == 'original' else rotation(int(view.split('_')[1]))
    proxy_boxes = []
    for row in gold:
        x0, y0, x1, y1 = row['bbox_xyxy']
        points = np.array([[x0,y0],[x0,y1],[x1,y0],[x1,y1]]) @ matrix[:, :2].T + matrix[:, 2]
        proxy_boxes.append([*points.min(axis=0), *points.max(axis=0)])
    available, matches = set(range(len(gold))), []
    valid = [i for i in range(len(records)) if i not in invalid]
    for pi in sorted(valid, key=lambda i: (-records[i]['confidence'], i)):
        candidates = [(iou(records[pi]['bbox_xyxy'], proxy_boxes[gi]), gi) for gi in available]
        candidates = [(overlap, gi) for overlap, gi in candidates if overlap >= .5]
        if candidates:
            overlap, gi = min(candidates, key=lambda pair: (-pair[0], pair[1]))
            matches.append((gi, pi)); available.remove(gi)
    paired_pi = {pi for gi, pi in matches}
    paired_gi = {gi for gi, pi in matches}
    duplicate = [pi for pi in valid if pi not in paired_pi and any(iou(records[pi]['bbox_xyxy'], proxy_boxes[gi]) >= .5 for gi in paired_gi)]
    proxy = public['proxy_boxes']
    check(proxy['matched_reference_proxies'] == len(matches)
          and proxy['missed_reference_proxies'] == len(available)
          and proxy['unmatched_valid_box_outputs'] == len(valid)-len(matches)
          and proxy['duplicate_valid_box_outputs'] == len(duplicate)
          and proxy['invalid_box_outputs'] == len(invalid), 'independent_proxy_counts')
    check([(m['gold_index'], m['prediction_index']) for m in private['proxy_box_matches']] == matches, 'proxy_owners_recomputed')
    errors, available_pairs, within5, within10 = [], 0, 0, 0
    for gi, pi in matches:
        returned = [math.hypot(p[0]-g[0], p[1]-g[1]) for g, p in zip(gold[gi]['keypoints'], original[pi]) if g[2] == 2 and point_ok(p)]
        errors.extend(returned)
        if len(returned) == 2:
            available_pairs += 1
            within5 += max(returned) <= 5
            within10 += max(returned) <= 10
    support = proxy['original_support_corners_under_proxy_owners']
    check(support['returned_endpoints'] == len(errors)
          and support['complete_pairs']['available'] == available_pairs
          and support['complete_pairs']['within5'] == within5
          and support['complete_pairs']['within10'] == within10, 'original_support_corner_counts')
    compare_stats(support['conditional_error'], errors)


def main(args):
    repo = args.repo.resolve()
    protocol_path = repo / 'docs/thesis/evidence/orientation-sensitivity-r146/protocol.json'
    seal_path = repo / 'docs/thesis/evidence/orientation-sensitivity-r146/source-seal.json'
    check(digest(protocol_path.read_bytes()) == PROTOCOL_SHA, 'sealed_protocol_hash')
    check(digest(seal_path.read_bytes()) == SEAL_SHA, 'sealed_source_manifest_hash')
    seal, receipt, plan = read(seal_path), read(args.run/'receipt.json'), read(args.run/'plan.json')
    for relative, expected in seal['files_sha256'].items():
        check(digest((repo/relative).read_bytes()) == expected, 'sealed_source_file_hash')
    check(receipt['source_seal_sha256'] == SEAL_SHA and receipt['protocol_sha256'] == PROTOCOL_SHA, 'execution_seal_binding')
    check(receipt['status'] == 'complete' and receipt['failure'] is None, 'complete_execution')
    check(receipt['actual_model_forwards'] == 49 and receipt['study_forwards'] == 48
          and receipt['model_deserializations'] == 1, 'recorded_execution_budget')
    check(receipt['model_state_before_sha256'] == receipt['model_state_after_sha256'] == STATE_SHA, 'recorded_frozen_state_identity')
    for key in ('optimizer_updates','helper_fits','threshold_searches','DEV_forwards','C_transformed_forwards','study_label_files_parsed'):
        check(receipt[key] == 0, 'recorded_phase_boundary')
    inventory = receipt['output_inventory']
    check({p.relative_to(args.run).as_posix() for p in args.run.rglob('*') if p.is_file()} == set(inventory)|{'receipt.json'}, 'exact_execution_inventory_membership')
    for relative, row in inventory.items():
        data = (args.run/relative).read_bytes()
        check(len(data) == row['bytes'] and digest(data) == row['sha256'], 'execution_artifact_hash_and_length')
    traces, predictions = read(args.run/'traces.json'), read(args.run/'predictions.json.gz')['images']
    panel = plan['panel']
    roles = read(args.roles)['records']
    by_id = {row['id']: row for row in roles}
    expected_order = [(plan['parity_image_id'], 'parity_original')] + [(row['id'], view) for row in panel for view in VIEWS]
    check([(t['image_id'],t['view']) for t in traces] == expected_order, 'complete_fixed_forward_order')
    check(Counter(tuple(t['input_shape']) for t in traces) == Counter({(1,3,736,1280):9,(1,3,1472,1472):40}), 'fixed_input_shape_counts')
    rgb_cache = {}
    for identity, view in expected_order:
        if identity in rgb_cache:
            continue
        record = by_id[identity]
        image_path = args.parity_image if identity == plan['parity_image_id'] else args.images/record['image_file']
        check(digest(image_path.read_bytes()) == record['image_sha256'], 'encoded_input_identity')
        rgb = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        typed = b'r144-decoded-rgb-v1\0' + (1280).to_bytes(4,'big') + (720).to_bytes(4,'big') + rgb.tobytes()
        check(digest(typed) == record['decoded_rgb_sha256'], 'decoded_input_identity')
        rgb_cache[identity] = rgb
    for trace in traces:
        identity, view = trace['image_id'], trace['view']
        original = view in ('original', 'parity_original')
        rgb = rgb_cache[identity]
        if original:
            raster = np.full((736,1280,3), 114, dtype=np.uint8); raster[8:728] = rgb
        else:
            angle = int(view.split('_')[1])
            if angle == 0:
                raster = np.full((1472,1472,3), 114, dtype=np.uint8); raster[376:1096,96:1376] = rgb
            else:
                raster = cv2.warpAffine(rgb, rotation(angle), (1472,1472), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
        tensor = np.ascontiguousarray(raster.transpose(2,0,1), dtype=np.float32)[None] / np.float32(255)
        check(digest(tensor.tobytes()) == trace['input_tensor_sha256'], 'input_tensor_reconstructed_without_model')
        frame = read(args.run/'parity-predictions.json.gz') if view == 'parity_original' else predictions[identity][view]
        with np.load(args.run/'dense'/trace['dense_arrays_file'], allow_pickle=False) as dense:
            check(set(dense.files) == set(HEADS), 'both_dense_heads_stored')
            for head in HEADS:
                array = dense[head]
                check(array.dtype == np.float32 and list(array.shape) == trace['heads'][head]['decoded_shape']
                      and np.isfinite(array).all() and digest(array.tobytes()) == trace['heads'][head]['decoded_sha256'], 'dense_array_type_shape_finiteness_digest')
                branch = frame[head]
                native = [row_from_dense(array, head, anchor, original, view=='parity_original') for anchor in branch['native_anchor_ids']]
                check(native == branch['native_predictions'], 'accepted_records_equal_saved_dense_anchors')
                selected = list(range(len(native)))
                if head == 'one2many':
                    selected, suppressed70 = suppress(native, selected, .7)
                    prepass = branch['suppression']['postclip_070_prepass']
                    check([i+1 for i in selected] == prepass['retained_primary_prediction_ids'], 'independent_postclip_070_retained')
                selected, suppressed50 = suppress(native, selected, .5)
                check(selected == branch['suppression']['retained_native_prediction_indices']
                      and [native[i] for i in selected] == branch['predictions']
                      and [branch['native_anchor_ids'][i] for i in selected] == branch['final_anchor_ids'], 'independent_postclip_050_and_final_subset')
                check(suppressed50 == [(r['native_prediction_index'],r['suppressor_native_prediction_index']) for r in branch['suppression']['postclip_050_suppressed']], 'independent_postclip_suppressor_identity')
    public, private = read(args.public), read(args.private)
    check(public['private_detail_sha256'] == digest(args.private.read_bytes()), 'private_analysis_digest')
    check(public['authentication']['receipt_sha256'] == digest((args.run/'receipt.json').read_bytes()), 'analysis_run_binding')
    private_photos = {p['image_id']:p for p in private['photographs']}
    public_photos = {p['panel_label']:p for p in public['anonymous_photographs']}
    check(not any(identity.encode() in args.public.read_bytes() for identity in [r['id'] for r in panel]+[plan['parity_image_id']]),
          'public_analysis_excludes_source_ids')
    reference_totals = Counter()
    with zipfile.ZipFile(repo/'docs/thesis/evidence/detector-holdout-r144/inputs.zip') as capsule:
        for record in panel:
            raw = capsule.read(record['label_relative_path'])
            check(digest(raw) == record['label_sha256'], 'selected_label_bytes')
            gold = parse_gold(raw)
            reference_totals['fronts'] += len(gold)
            reference_totals['known_endpoints'] += sum(point[2] == 2 for row in gold for point in row['keypoints'])
            reference_totals.update('fronts_with_'+str(sum(point[2] == 2 for point in row['keypoints']))+'_known' for row in gold)
            p, q = public_photos[record['panel_label']], private_photos[record['id']]
            for view in VIEWS:
                frame = predictions[record['id']][view]
                for head in HEADS:
                    for stage, rows_key, anchors_key in (('native','native_predictions','native_anchor_ids'),('final','predictions','final_anchor_ids')):
                        audit_snapshot(gold, frame[head][rows_key], frame[head][anchors_key], view, head,
                                       p['views'][view][head][stage], q['views'][view][head][stage])
    check(reference_totals == Counter({'fronts':146,'known_endpoints':278,'fronts_with_2_known':136,
                                      'fronts_with_1_known':6,'fronts_with_0_known':4}), 'independent_complete_panel_label_census')
    for view in VIEWS:
        for head in HEADS:
            for stage in ('native','final'):
                snapshots = [p['views'][view][head][stage]['proxy_boxes'] for p in public_photos.values()]
                aggregate_proxy = public['controls'][view][head][stage]['proxy_boxes']
                keys = ('reference_proxies','total_outputs','valid_box_outputs','invalid_box_outputs',
                        'matched_reference_proxies','missed_reference_proxies','unmatched_valid_box_outputs',
                        'duplicate_valid_box_outputs','other_unmatched_valid_box_outputs','unmatched_or_invalid_outputs')
                check(all(aggregate_proxy[key] == sum(snapshot[key] for snapshot in snapshots) for key in keys),
                      'aggregate_proxy_counts_recomputed')
                check(aggregate_proxy['empty_photo_outputs'] == sum(p['views'][view][head][stage]['proxy_boxes']['total_outputs']
                      for p in public_photos.values() if p['empty']), 'empty_photo_outputs_recomputed')
                for radius in ('5','10'):
                    values = [p['views'][view][head][stage]['pairs'][radius] for p in public_photos.values()]
                    aggregate = public['controls'][view][head][stage]['pairs'][radius]
                    check(aggregate['matched_complete_pairs'] == sum(v['matched_complete_pairs'] for v in values)
                          and aggregate['complete_reference_pairs'] == 136, 'pooled_pair_counts')
                    photo_rates = [v['matched_complete_pairs']/v['complete_reference_pairs'] for v in values if v['complete_reference_pairs']]
                    check(close(aggregate['unweighted_mean_occupied_photo_coverage'], statistics.mean(photo_rates)), 'equal_photo_pair_coverage')
                    all_errors = [error for q in private_photos.values() for match in q['views'][view][head][stage]['pairs'][radius]['matches']
                                  for error in match['endpoint_errors_px']]
                    compare_stats(aggregate['conditional_matched_pair_endpoint_errors'], all_errors)
                    for p in public_photos.values():
                        q = next(q for q in private_photos.values() if q['panel_label']==p['panel_label'])
                        before = {m['gold_index'] for m in q['views']['canvas_0'][head][stage]['pairs'][radius]['matches']}
                        after = {m['gold_index'] for m in q['views'][view][head][stage]['pairs'][radius]['matches']}
                        change = p['changes_from_canvas_zero'][view][head][stage][radius]
                        check(change['gained_complete_pairs'] == len(after-before)
                              and change['lost_complete_pairs'] == len(before-after)
                              and change['net_change'] == len(after)-len(before), 'per_photo_matching_assignment_changes')
                    aggregate_change = public['changes_from_canvas_zero'][view][head][stage][radius]
                    photo_changes = [p['changes_from_canvas_zero'][view][head][stage][radius] for p in public_photos.values()]
                    check(all(aggregate_change[key] == sum(c[key] for c in photo_changes)
                              for key in ('before_matched','after_matched','net_change','gained_complete_pairs','lost_complete_pairs','retained_complete_pairs')),
                          'aggregate_pair_changes_recomputed')
                    check(close(aggregate_change['pooled_coverage_change'], sum(c['net_change'] for c in photo_changes)/136)
                          and close(aggregate_change['unweighted_mean_occupied_photo_coverage_change'],
                                    statistics.mean(c['coverage_change'] for c in photo_changes if c['coverage_change'] is not None)),
                          'pooled_and_equal_photo_changes_recomputed')
    for stage in ('native','final'):
        for radius in ('5','10'):
            ratios, numerators = [], []
            contrast = public['symmetric_20_degree_head_contrast'][stage][radius]
            contrast_rows = {r['panel_label']:r for r in contrast['anonymous_photographs']}
            for photo in public_photos.values():
                if photo['empty']:
                    continue
                change = {}
                for head in HEADS:
                    counts = {v:photo['views'][v][head][stage]['pairs'][radius]['matched_complete_pairs'] for v in ('canvas_-20','canvas_0','canvas_20')}
                    change[head] = counts['canvas_-20'] + counts['canvas_20'] - 2*counts['canvas_0']
                numerator = change['one2one'] - change['one2many']
                ratio = numerator / (2*photo['complete_reference_pairs'])
                row = contrast_rows[photo['panel_label']]
                check(row['difference_numerator'] == numerator and close(row['primary_minus_alternate_change'],ratio),
                      'per_photo_symmetric_head_contrast')
                ratios.append(ratio); numerators.append(numerator)
            check(close(contrast['unweighted_mean_photo_difference'], statistics.mean(ratios))
                  and close(contrast['pooled_difference'], sum(numerators)/(2*136))
                  and contrast['occupied_photo_direction_counts'] == {'primary_loses_more':sum(n<0 for n in numerators),
                       'equal':sum(n==0 for n in numerators),'alternate_loses_more':sum(n>0 for n in numerators)},
                  'aggregate_symmetric_head_contrast')
    check('torch' not in sys.modules and 'ultralytics' not in sys.modules, 'no_model_runtime_imported')
    report = {'schema':'r146-independent-cached-audit-v1', 'status':'passed',
        'protocol_sha256':PROTOCOL_SHA, 'source_seal_sha256':SEAL_SHA,
        'receipt_sha256':digest((args.run/'receipt.json').read_bytes()),
        'public_analysis_sha256':digest(args.public.read_bytes()),
        'private_analysis_sha256':digest(args.private.read_bytes()),
        'audit_source_sha256':digest(Path(__file__).read_bytes()),
        'independent_source_label_census':dict(reference_totals),
        'checks':dict(checks), 'assertions':sum(checks.values()),
        'scope':{'input_tensors_independently_reconstructed':49,'dense_head_arrays_verified':98,
                 'measurement_snapshots_recomputed':192,'source_F_labels_read':8,
                 'new_model_forwards':0,'model_deserializations':0,'new_C_label_reads':0,'DEV_reads':0},
        'limits':['Execution totals and state identity are authenticated receipts, not a second model execution.',
                  'Accepted anchors and final postclip suppression are independently checked; native ordinary NMS selection is source-audited, not separately rerun.',
                  'Pair assignment validity/cardinality is independently checked; tied maximum assignments need not identify the same physical owners.',
                  'Software assertion totals do not add independent photographs or prove generalization.']}
    args.output.write_bytes(encode(report))
    print(json.dumps({'status':'passed','assertions':sum(checks.values()),'output':str(args.output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--roles',type=Path,required=True)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--parity-image',type=Path,required=True)
    parser.add_argument('--public',type=Path,required=True)
    parser.add_argument('--private',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
