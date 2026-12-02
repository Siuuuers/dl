#!/usr/bin/env python3
"""Pixel-center membership and statistics review without producer imports."""
import collections
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from review_inventory_independent import ROOT, REPO, digest, read, require, iou_matrix

OUTPUT = REPO / 'docs/thesis/evidence/failure-properties-r109'
FIELDS = ('width_px', 'height_px', 'shorter_side_px', 'area_px2', 'aspect_ratio',
          'brightness_median', 'brightness_p90_p10', 'ring_median',
          'ring_difference_signed', 'ring_difference_absolute',
          'height_within_image_known_rank', 'brightness_within_image_known_rank',
          'range_within_image_known_rank', 'contrast_within_image_known_rank')
ERRORS = collections.defaultdict(float)


def equal(actual, expected, key='root'):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), key + ' keys')
        for name in expected:
            equal(actual[name], expected[name], key + '/' + str(name))
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), key + ' length')
        for index, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, key + '/' + str(index))
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)), key + ' numeric')
        error = abs(actual - expected)
        ERRORS[key.split('/')[-1]] = max(ERRORS[key.split('/')[-1]], error)
        require(math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-12), key + ' value')
    else:
        require(actual == expected, key + ' value')


def quantiles(values, probabilities):
    ordered = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    if not ordered.size:
        return [None for _ in probabilities]
    result = []
    for q in probabilities:
        position = q * (len(ordered) - 1)
        low = int(math.floor(position))
        high = int(math.ceil(position))
        fraction = position - low
        result.append(float(ordered[low] + fraction * (ordered[high] - ordered[low])))
    return result


def geometry_and_pixels(plane, box):
    left, top, right, bottom = box
    height, width = plane.shape
    xs, ys = np.arange(width, dtype=float) + .5, np.arange(height, dtype=float) + .5
    # Count centers strictly below each edge; no producer's ceil/slice helper.
    x0, x1 = int(np.count_nonzero(xs < left)), int(np.count_nonzero(xs < right))
    y0, y1 = int(np.count_nonzero(ys < top)), int(np.count_nonzero(ys < bottom))
    rx0, rx1 = int(np.count_nonzero(xs < left - 5)), int(np.count_nonzero(xs < right + 5))
    ry0, ry1 = int(np.count_nonzero(ys < top - 5)), int(np.count_nonzero(ys < bottom + 5))
    inner = plane[y0:y1, x0:x1]
    ring_patch = plane[ry0:ry1, rx0:rx1]
    inner_columns = (xs[rx0:rx1] >= left) & (xs[rx0:rx1] < right)
    inner_rows = (ys[ry0:ry1] >= top) & (ys[ry0:ry1] < bottom)
    ring = ring_patch[~(inner_rows[:, None] & inner_columns[None, :])]
    q10, median, q90 = quantiles(inner, [.1, .5, .9])
    ring_median = quantiles(ring, [.5])[0]
    difference = median - ring_median if median is not None and ring_median is not None else None
    w, h = right - left, bottom - top
    distances = [left, top, width - right, height - bottom]
    sides = [name for name, distance in zip(['left', 'top', 'right', 'bottom'], distances) if distance <= 1.00001]
    return {'bbox_xyxy': box, 'width_px': w, 'height_px': h, 'shorter_side_px': min(w, h),
            'area_px2': w * h, 'aspect_ratio': w / h, 'minimum_border_distance_px': min(distances),
            'border_touch': bool(sides), 'border_sides': sides,
            'pixel_slice_xyxy': [x0, y0, x1, y1], 'ring_outer_slice_xyxy': [rx0, ry0, rx1, ry1],
            'region_pixels': int(inner.size), 'ring_pixels': int(ring.size),
            'brightness_median': median, 'brightness_p10': q10, 'brightness_p90': q90,
            'brightness_p90_p10': q90 - q10 if q10 is not None else None,
            'ring_median': ring_median, 'ring_difference_signed': difference,
            'ring_difference_absolute': abs(difference) if difference is not None else None}


def distribution(values):
    values = [float(x) for x in values if x is not None]
    names = ['min', 'q25', 'median', 'q75', 'max']
    return {'n': len(values), **dict(zip(names, quantiles(values, [0, .25, .5, .75, 1])))}


def summarize(rows, fields=FIELDS):
    return {'n': len(rows), 'images': len({r['image'] for r in rows}),
            'border_touch_count': sum(r['border_touch'] for r in rows),
            'known_corner_counts': dict(collections.Counter(str(r.get('known_corners')) for r in rows)),
            'features': {field: distribution(r.get(field) for r in rows) for field in fields}}


def main():
    atlas_path = ROOT / 'pdf-work/cases.json'
    atlas = read(atlas_path)
    protocol = read(OUTPUT / 'appearance-protocol.json')
    require(digest(OUTPUT / 'appearance-protocol.json') == '3c504b05f22eabb0bf3351f6c165bde3d811495518b0dac843419a5db9a9e035', 'frozen protocol')
    require(digest(atlas_path) == protocol['inventory_sha256'], 'inventory pin')
    saved_refs, saved_predictions = read(OUTPUT / 'all-reference-descriptors.json.gz'), read(OUTPUT / 'all-prediction-descriptors.json.gz')
    saved_ref_index = {r['reference_id']: r for r in saved_refs}
    saved_pred_index = {(r['image'], r['anchor']): r for r in saved_predictions}
    inputs = read(OUTPUT / 'appearance-inputs.json')
    recovered = {r['image']: r for r in inputs['image_inputs']}
    references, predictions = [], []
    decoded_hashes = {}
    for image, entry in sorted(atlas['images'].items()):
        path = ROOT / 'images' / entry['image_file']
        require(digest(path) == entry['image_sha256'] == recovered[image]['encoded_sha256'], 'encoded image pin')
        decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        require(decoded.dtype == np.uint8 and decoded.shape == (720, 1280, 3), 'OpenCV pixel format')
        rgb = decoded[:, :, ::-1]
        decoded_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        require(decoded_sha == recovered[image]['decoded_rgb_sha256'], 'independent decoder agreement')
        decoded_hashes[image] = decoded_sha
        red, green, blue = (rgb[:, :, j].astype(np.uint64) for j in range(3))
        plane = (2126 * red + 7152 * green + 722 * blue).astype(np.float64) / 10000.
        current = []
        for source in entry['references']:
            primary = entry['models']['reference']['reference_cases'][source['id']]
            generic = entry['models']['candidate']['reference_cases'][source['id']]
            row = {'reference_id': source['id'], 'image': image, 'known_corners': source['known_corners'],
                   'detected': primary['detected'], 'anchor': primary['anchor'], 'prediction_index': primary['prediction_index'],
                   'generic_detected': generic['detected'], **geometry_and_pixels(plane, source['bbox_xyxy'])}
            current.append(row)
        for known in [0, 1, 2]:
            block = [r for r in current if r['known_corners'] == known]
            for row in block:
                row['image_known_block_size'] = len(block)
            for field, destination in [('height_px', 'height_within_image_known_rank'), ('brightness_median', 'brightness_within_image_known_rank'),
                                       ('brightness_p90_p10', 'range_within_image_known_rank'), ('ring_difference_absolute', 'contrast_within_image_known_rank')]:
                ordered = sorted(row[field] for row in block)
                positions = {value: [i for i, item in enumerate(ordered) if item == value] for value in set(ordered)}
                for row in block:
                    loc = positions[row[field]]
                    row[destination] = (loc[0] + loc[-1] + 1) / (2 * len(block))
        for row in current:
            equal(saved_ref_index[row['reference_id']], row, row['reference_id'])
        references.extend(current)
        model = entry['models']['reference']['predictions']
        overlaps = iou_matrix(model, entry['references'])
        for pi, source in enumerate(model):
            best = int(np.argmax(overlaps[pi])) if overlaps.shape[1] and np.max(overlaps[pi]) > 0 else None
            ref = current[best] if best is not None else None
            features = geometry_and_pixels(plane, source['bbox_xyxy'])
            row = {'image': image, 'anchor': source['anchor'], 'prediction_index': pi, 'category': source['category'],
                   'confidence': source['confidence'], 'best_overlap_iou': float(overlaps[pi, best]) if ref else 0.,
                   'best_overlap_reference_id': ref['reference_id'] if ref else None,
                   'known_corners': ref['known_corners'] if ref else None,
                   'width_ratio_to_best_reference': features['width_px'] / ref['width_px'] if ref else None,
                   'height_ratio_to_best_reference': features['height_px'] / ref['height_px'] if ref else None, **features}
            equal(saved_pred_index[image, source['anchor']], row, image + '/A' + str(source['anchor']))
            predictions.append(row)
    require(len(references) == 658 and len(predictions) == 678, 'all region count')
    controls = []
    detected_partial = [r for r in references if r['detected'] and r['known_corners'] < 2]
    for target in [r for r in references if not r['detected']]:
        def priority(row):
            same_image = row['image'] == target['image']
            same_known = row['known_corners'] == target['known_corners']
            same_border = row['border_touch'] == target['border_touch']
            return 1 if same_image and same_known and same_border else 2 if same_image and same_known else 3 if same_image else 4 if same_known and same_border else 5
        tier = min(priority(r) for r in detected_partial)
        pool = [r for r in detected_partial if priority(r) == tier]
        distance = lambda r: math.hypot(math.log(r['width_px'] / target['width_px']), math.log(r['height_px'] / target['height_px']))
        chosen = min(pool, key=lambda r: (distance(r), r['reference_id']))
        controls.append({'miss_reference_id': target['reference_id'], 'control_reference_id': chosen['reference_id'],
            'tier': tier, 'pool_size': len(pool), 'log_dimension_distance': distance(chosen),
            'same_image': target['image'] == chosen['image'], 'same_known_corners': target['known_corners'] == chosen['known_corners'],
            'same_border_touch': target['border_touch'] == chosen['border_touch'], 'miss': target, 'control': chosen,
            'miss_minus_control': {field: target[field] - chosen[field] for field in FIELDS}})
    uses = collections.Counter(r['control_reference_id'] for r in controls)
    for row in controls:
        row['control_use_count'] = uses[row['control_reference_id']]
    equal(read(OUTPUT / 'matched-controls.json'), controls, 'all controls')
    summary = read(OUTPUT / 'appearance-summary.json')
    groups = {'all': references, 'missed_partial': [r for r in references if not r['detected']],
              'detected_partial': detected_partial, 'detected_complete': [r for r in references if r['known_corners'] == 2 and r['detected']]}
    equal(summary['reference_groups'], {k: summarize(v) for k, v in groups.items()}, 'reference group summaries')
    equal(summary['known_corner_strata'], {str(n): {state: summarize([r for r in references if r['known_corners'] == n and r['detected'] == detected])
                                                  for state, detected in [('missed', False), ('detected', True)]} for n in [0, 1, 2]}, 'stratified summaries')
    prediction_fields = FIELDS[:10] + ('best_overlap_iou', 'width_ratio_to_best_reference', 'height_ratio_to_best_reference')
    equal(summary['prediction_groups'], {cat: summarize([r for r in predictions if r['category'] == cat], prediction_fields) for cat in ['matched', 'duplicate', 'other']}, 'prediction summaries')
    blocks = []
    for image in atlas['images']:
        for known in [0, 1, 2]:
            block = [r for r in references if r['image'] == image and r['known_corners'] == known]
            missed, found = [r for r in block if not r['detected']], [r for r in block if r['detected']]
            if missed and found:
                blocks.append({'image': image, 'known_corners': known, 'misses': len(missed), 'detected': len(found),
                               'missed_ids': [r['reference_id'] for r in missed],
                               'missed_minus_detected_median': {field: quantiles([r[field] for r in missed], [.5])[0] - quantiles([r[field] for r in found], [.5])[0] for field in FIELDS}})
    equal(summary['within_photo_known_blocks'], blocks, 'within-photo blocks')
    equal(summary['block_differences'], {field: distribution(r['missed_minus_detected_median'][field] for r in blocks) for field in FIELDS}, 'block differences')
    expected_control_summary = {'n': len(controls), 'unique_controls': len(uses), 'tiers': dict(collections.Counter(str(r['tier']) for r in controls)),
                                'same_image': sum(r['same_image'] for r in controls),
                                'differences': {field: distribution(r['miss_minus_control'][field] for r in controls) for field in FIELDS}}
    equal(summary['control_summary'], expected_control_summary, 'control summary')
    validation = read(OUTPUT / 'appearance-validation.json')
    for name, expected_sha in validation['outputs'].items():
        require(digest(OUTPUT / name) == expected_sha, 'producer output hash ' + name)
    receipt = {'schema': 'r109-independent-appearance-review-v1', 'status': 'pass',
        'reviewer_script_sha256': digest(__file__), 'source_protocol_sha256': digest(OUTPUT / 'appearance-protocol.json'),
        'source_script_sha256': digest(REPO / 'scripts/profile_failure_properties_r109.py'),
        'inventory_sha256': digest(atlas_path), 'image_count': 20, 'reference_regions_checked': 658, 'prediction_regions_checked': 678,
        'independent_decoder': {'opencv_version': cv2.__version__, 'decoded_rgb_hashes': decoded_hashes},
        'independent_membership': 'Direct comparison of pixel centers x+0.5,y+0.5 with floating half-open bounds. Five-pixel outer region minus original center mask.',
        'independent_statistics': 'Sorted samples with explicit linear interpolation; rank positions and selected geometry tiers independently reconstructed.',
        'control_selections_verified': [{k: r[k] for k in ['miss_reference_id', 'control_reference_id', 'tier', 'pool_size', 'control_use_count']} for r in controls],
        'reference_prediction_group_summaries_verified': True, 'all_corner_strata_verified': True,
        'within_photo_known_blocks_verified': len(blocks), 'summary_quantiles_verified': True,
        'maximum_absolute_float_errors_by_field': dict(ERRORS), 'findings': [],
        'recognition_matching_calls': 0, 'model_calls': 0, 'image_changes': 0, 'annotation_changes': 0,
        'limitations': ['Encoded RGB brightness and rectangle-ring differences are image descriptors, not radiometric measurements.',
                       'Rectangles/rings may contain rack, gripper, hand, neighbour or shadow pixels; no object material mask is available.',
                       'Seven comparison pairs use the same image; the image53/R022 comparison uses image9/R012 via tier4 and is not a same-capture control.',
                       'Image8/R034 is reused twice, so8 comparisons contain7 unique detected controls.',
                       'Matching on geometry does not control pose, focus, occlusion shape or capture dependence, and does not identify a cause.']}
    output = ROOT / 'appearance-independent-review.json'
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(output), 'sha256': digest(output), 'regions': len(references) + len(predictions),
                      'controls': len(controls), 'unique_controls': len(uses), 'same_image': sum(r['same_image'] for r in controls),
                      'maximum_absolute_error': max(ERRORS.values(), default=0.)}))


if __name__ == '__main__':
    main()
