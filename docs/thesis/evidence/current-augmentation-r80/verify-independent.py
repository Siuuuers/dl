#!/usr/bin/env python3
"""Independently verify cached-cohort results without importing their producer.

Geometry uses transformed centres and analytic half extents. The producer uses
four transformed vertices and a shoelace polygon area. No images or models run.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

OLD = 'docs/thesis/evidence/augmentation-audit'
CURRENT = 'docs/thesis/evidence/branch-schedule-r76-return/plan.json'
SECOND = 'docs/thesis/evidence/branch-schedule-r77-return/plan.json'
OUTPUT = 'docs/thesis/evidence/current-augmentation-r80'
BANDS = ('0_to_lt8', '8_to_lt16', '16_to_lt32', '32_plus')
comparison_counts = Counter()
maximum_numeric_difference = 0.0


def load(path):
    content = path.read_bytes()
    return json.loads(gzip.decompress(content) if path.suffix == '.gz' else content)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(expected, actual, context='root'):
    global maximum_numeric_difference
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(expected) == set(actual), context
        for key in expected:
            compare(expected[key], actual[key], context + '/' + str(key))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), context
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, context + '/' + str(index))
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert expected == actual, (context, expected, actual)
        comparison_counts['exact_values'] += 1
    elif isinstance(expected, int):
        assert expected == actual, (context, expected, actual)
        comparison_counts['exact_values'] += 1
    else:
        assert math.isfinite(expected) and math.isfinite(actual), context
        difference = abs(expected - actual)
        maximum_numeric_difference = max(maximum_numeric_difference, difference)
        assert math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-7), (context, expected, actual, difference)
        comparison_counts['numeric_values'] += 1


def size(box):
    width, height = box[2] - box[0], box[3] - box[1]
    short, long = sorted((width, height))
    return {'width_px': width, 'height_px': height, 'short_side_px': short,
            'area_px2': width * height, 'aspect_ratio': long / short if short > 0 else None}


def band(value):
    return BANDS[sum(value >= threshold for threshold in (8, 16, 32))]


def distribution(sequence):
    values = sorted(sequence)
    if not values:
        return {'n': 0}
    quantiles = []
    for probability in (.25, .75):
        coordinate = probability * (len(values) - 1)
        left, right = math.floor(coordinate), math.ceil(coordinate)
        quantiles.append(values[left] * (right - coordinate) + values[right] * (coordinate - left)
                         if left != right else values[left])
    return {'n': len(values), 'minimum': min(values), 'q25': quantiles[0],
            'median': statistics.median(values), 'q75': quantiles[1], 'maximum': max(values)}


def analytic_geometry(row, image):
    matrix = image['matrix']
    assert matrix[2] == [0, 0, 1]
    a, b, tx = matrix[0]
    c, d, ty = matrix[1]
    determinant = a * d - b * c
    assert determinant > 0
    scale = math.sqrt(determinant)
    assert max(abs(a*a + c*c - determinant), abs(b*b + d*d - determinant),
               abs(a*b + c*d), abs(scale - image['scale'])) < 1e-6 * max(1, determinant)
    source = size(row['source_box_xyxy'])
    x0, y0, x1, y1 = row['source_box_xyxy']
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    centre = (a * cx + b * cy + tx, c * cx + d * cy + ty)
    half_width = (abs(a) * source['width_px'] + abs(b) * source['height_px']) / 2
    half_height = (abs(c) * source['width_px'] + abs(d) * source['height_px']) / 2
    envelope = [centre[0]-half_width, centre[1]-half_height,
                centre[0]+half_width, centre[1]+half_height]
    target = size(envelope)
    polygon_area = source['area_px2'] * determinant
    ratio = target['area_px2'] / polygon_area
    discrepancy = max(abs(left-right) for left, right in zip(envelope, row['affine_unclipped_box_xyxy']))
    assert discrepancy < .0003
    return {'source': source, 'affine_unclipped': target,
            'final': size(row['final_box_xyxy']) if row['retained'] else None,
            'source_short_side_band': band(source['short_side_px']),
            'rotation_degrees': math.degrees(math.atan2(c, a)), 'matrix_scale': scale,
            'transformed_source_rectangle_area_px2': polygon_area, 'envelope_area_ratio': ratio,
            'envelope_surplus_fraction': 1 - 1/ratio,
            'width_factor_after_removing_scale': target['width_px'] / (source['width_px'] * scale),
            'height_factor_after_removing_scale': target['height_px'] / (source['height_px'] * scale),
            'short_side_factor_after_removing_scale': target['short_side_px'] / (source['short_side_px'] * scale),
            'cached_aabb_max_discrepancy_px': discrepancy}


def group(rows):
    return {'presentations': len(rows),
            'distinct_source_rows': len({(r['image_id'], r['source_row']) for r in rows}),
            'retained': sum(r['retained'] for r in rows), 'removed': sum(not r['retained'] for r in rows),
            'retained_clipped': sum(r['retained'] and r['box_clipped'] for r in rows),
            'known_corners_outside_canvas': sum(r['known_corners_made_unavailable'] for r in rows),
            'envelope_area_ratio': distribution(r['geometry']['envelope_area_ratio'] for r in rows),
            'short_side_factor_after_removing_scale': distribution(r['geometry']['short_side_factor_after_removing_scale'] for r in rows),
            'source_short_side_px': distribution(r['geometry']['source']['short_side_px'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = repo / OUTPUT
    result = load(output / 'summary.json')
    produced = load(output / 'details.json.gz')
    protocol = load(output / 'protocol.json')
    validation = load(output / 'validation.json')
    assert result['status'] == 'complete' and validation['status'] == 'passed'
    assert result['schema'] == 'current-cohort-cached-augmentation-r80-result-v1'
    assert result['protocol'] == protocol
    assert all(protocol[key] == 0 for key in ('fresh_transform_calls', 'model_forwards', 'optimizer_updates'))
    assert all(protocol[key] is False for key in ('annotation_edits', 'historical_training_rng_reproduced',
               'model_accuracy_measured', 'envelope_ratio_measures_physical_material'))
    source = result['source']
    inputs = dict(source['inputs_sha256'])
    for relative, expected in inputs.items():
        assert digest(repo / relative) == expected, relative
    assert source['protocol_sha256'] == digest(output / 'protocol.json')
    driver = 'scripts/audit_current_augmentation_r80.py'
    assert source['driver_sha256'] == digest(repo / driver)
    for relative in (driver, OUTPUT + '/protocol.json'):
        blob = subprocess.check_output(['git', 'show', source['commit'] + ':' + relative], cwd=repo)
        assert blob == (repo / relative).read_bytes(), relative
    for relative, details in validation['files'].items():
        assert digest(output / relative) == details['sha256']
        assert (output / relative).stat().st_size == details['bytes']
    assert validation['source'] == source
    old_plan = load(repo / OLD / 'plan.json')
    old_data = load(repo / OLD / 'results/details.json.gz')
    old_result = load(repo / OLD / 'results/summary.json')
    current = load(repo / CURRENT)
    second = load(repo / SECOND)
    assert current['roles']['native_decay'] == current['roles']['constant_many']
    assert current['roles'] == second['roles']
    assert {key: (value, second['recipe_settings'][key]) for key, value in current['recipe_settings'].items()
            if value != second['recipe_settings'][key]} == {'seed': (46, 47)}
    assert old_plan['recipe_settings'] == current['recipe_settings']
    assert old_plan['recipe'] == current['recipe'] == result['recipe']
    assert result['cached_native_runtime'] == old_result['runtime']
    entries = [entry for entry in current['roles']['native_decay'] if entry['split'] == 'train']
    assert len(entries) == 137 and result['current_training_entries'] == entries
    old_entries = {entry['id']: entry for entry in old_plan['entries']}
    selected = {entry['id']: entry for entry in entries}
    nominal = {}
    for entry in entries:
        for field in ('image', 'image_source', 'image_sha256', 'label', 'label_sha256', 'split'):
            assert entry[field] == old_entries[entry['id']][field]
        path = repo / entry['label_source']
        assert digest(path) == entry['label_sha256']
        inputs[entry['label_source']] = digest(path)
        for index, line in enumerate(path.read_text().splitlines(), 1):
            numbers = list(map(float, line.split()))
            assert len(numbers) == 11 and numbers[0] == 0
            _, x, y, width, height, *points = numbers
            nominal[entry['id'], index] = (
                [(x-width/2)*1280, (y-height/2)*720, (x+width/2)*1280, (y+height/2)*720],
                [[points[3*k]*1280, points[3*k+1]*720, points[3*k+2]] for k in range(2)])
    assert len(nominal) == 3784
    native_indices = {row['image_id']: row['seed'] - 46 for row in old_data['images'] if row['pass'] == 1}
    assert set(native_indices.values()) == set(range(142))
    for image in old_data['images']:
        assert image['seed'] == 46 + (image['pass']-1)*142 + native_indices[image['image_id']]
    images = [deepcopy(image) for image in old_data['images'] if image['image_id'] in selected]
    controls = [control for control in old_data['controls'] if control['image_id'] in selected]
    rows = [deepcopy(row) for row in old_data['rows'] if row['image_id'] in selected]
    assert (len(rows), len(images), len(controls)) == (11352, 411, 137)
    assert len({(row['sample_id'], row['source_row']) for row in rows}) == len(rows)
    assert Counter(image['pass'] for image in images) == {1: 137, 2: 137, 3: 137}
    assert Counter(row['pass'] for row in rows) == {1: 3784, 2: 3784, 3: 3784}
    by_sample = {image['sample_id']: image for image in images}
    filter_error = 0.0
    for row in rows:
        image = by_sample[row['sample_id']]
        assert image['canvas_wh'] == [1280, 736]
        assert image['image_sha256'] == selected[row['image_id']]['image_sha256']
        assert row['label_sha256'] == selected[row['image_id']]['label_sha256']
        assert (row['seed'], row['pass']) == (image['seed'], image['pass'])
        box, points = nominal[row['image_id'], row['source_row']]
        difference = max([abs(x-y) for x, y in zip(box, row['source_box_xyxy'])] +
                         [abs(x-y) for p, q in zip(points, row['source_keypoints_xyv']) for x, y in zip(p[:2], q[:2])])
        assert difference < .0003
        assert [point[2] for point in points] == row['source_corner_flags']
        assert row['source_known_corners'] == sum(point[2] == 2 for point in points)
        row['current_label_max_coordinate_discrepancy_px'] = difference
        row['geometry'] = analytic_geometry(row, image)
        clipped = size(row['affine_clipped_box_xyxy'])
        source_size = row['geometry']['source']
        area_ratio = clipped['area_px2'] / (source_size['area_px2'] * image['scale']**2 + 1e-16)
        aspect = max(clipped['width_px'] / (clipped['height_px']+1e-16),
                     clipped['height_px'] / (clipped['width_px']+1e-16))
        keep = clipped['width_px'] > 2 and clipped['height_px'] > 2 and area_ratio > .1 and aspect < 100
        assert keep == row['retained']
        filter_error = max(filter_error, abs(area_ratio-row['native_filter_area_ratio']))
        assert row['unavailable_corners_restored'] == 0
        if row['retained']:
            assert row['final_corner_flags'] == [point[2] for point in row['final_keypoints_xyv']]
    compare(rows, produced['rows'], 'rows')
    compare(controls, produced['controls'], 'controls')
    for image in images:
        local = [row for row in rows if row['sample_id'] == image['sample_id']]
        assert len(local) == image['source_rows']
        assert sum(row['retained'] for row in local) == image['final_rows']
        image['removed'] = sum(not row['retained'] for row in local)
        image['envelope_area_ratio'] = distribution(row['geometry']['envelope_area_ratio'] for row in local)
    compare(images, produced['images'], 'images')
    source_rows = [row for row in rows if row['pass'] == 1]
    transitions = Counter((str(row['source_known_corners']) + '->' +
                          (str(sum(v > 0 for v in row['final_corner_flags'])) if row['retained'] else 'removed')) for row in rows)
    removed = [row for row in rows if not row['retained']]
    positive = [row for row in removed if size(row['affine_clipped_box_xyxy'])['area_px2'] > 0]
    cases = []
    for known in range(3):
        options = [row for row in rows if row['source_known_corners'] == known and row['retained'] and not row['box_clipped']]
        cases.append(min(options, key=lambda r: (-r['geometry']['envelope_area_ratio'], r['sample_id'], r['source_row'])))
    groups = {str(k): group([r for r in rows if r['source_known_corners'] == k]) for k in range(3)}
    bands = {key: group([r for r in rows if r['geometry']['source_short_side_band'] == key]) for key in BANDS}
    joint = {str(k)+'/'+key: group([r for r in rows if r['source_known_corners'] == k and r['geometry']['source_short_side_band'] == key])
             for k in range(3) for key in BANDS}
    counts = {'source_fronts': len(source_rows),
              'source_known_corner_strata': {str(k): sum(r['source_known_corners'] == k for r in source_rows) for k in range(3)},
              'image_presentations': len(images), 'object_presentations': len(rows), 'retained': len(rows)-len(removed),
              'removed': len(removed), 'removed_zero_clipped_box_area': len(removed)-len(positive),
              'removed_positive_clipped_box_area': len(positive),
              'removed_positive_area_largest_short_side_px': max(size(r['affine_clipped_box_xyxy'])['short_side_px'] for r in positive),
              'retained_clipped': sum(r['retained'] and r['box_clipped'] for r in rows),
              'empty_image_presentations': sum(image['source_rows'] == 0 for image in images),
              'empty_images_remain_empty': all(image['final_rows'] == 0 for image in images if image['source_rows'] == 0),
              'known_corner_transitions': dict(sorted(transitions.items())),
              'source_unavailable_corners_restored': 0,
              'maximum_cached_aabb_discrepancy_px': max(r['geometry']['cached_aabb_max_discrepancy_px'] for r in rows),
              'maximum_current_label_coordinate_discrepancy_px': max(r['current_label_max_coordinate_discrepancy_px'] for r in rows),
              'source_rows_near_short_side_band_boundary': sum(any(abs(r['geometry']['source']['short_side_px']-cut) <= .0001 for cut in (8,16,32)) for r in source_rows),
              'by_source_known_corners': groups, 'by_source_short_side': bands, 'by_known_corners_and_short_side': joint,
              'review_cases': cases}
    compare(counts, result['counts'], 'counts')
    assert counts['known_corner_transitions'] == {'0->0':397, '0->removed':14, '1->0':13, '1->1':1337,
        '1->removed':21, '2->0':21, '2->1':78, '2->2':9394, '2->removed':77}
    sensitivity, changed = Counter(), []
    for row in source_rows:
        value = row['geometry']['source']['short_side_px']
        snapped = next((cut for cut in (8,16,32) if abs(value-cut) <= .0001), value)
        sensitivity[str(row['source_known_corners'])+'/'+band(snapped)] += 1
        if band(value) != band(snapped):
            changed.append({'image_id':row['image_id'], 'source_row':row['source_row'], 'short_side_px':value,
                            'literal_band':band(value), 'rounded_band':band(snapped)})
    inputs[SECOND] = digest(repo / SECOND)
    inputs[driver] = digest(repo / driver)
    names = ('summary.json', 'details.json.gz', 'results.md', 'validation.json', 'protocol.json')
    receipt = {'schema':'current-cohort-augmentation-r80-independent-v1', 'status':'passed',
        'executed_at_utc':datetime.now(timezone.utc).isoformat(), 'verifier_sha256':digest(Path(__file__)),
        'producer_source':source, 'inputs_sha256':inputs, 'outputs_sha256':{name:digest(output/name) for name in names},
        'counts':counts, 'comparison':dict(comparison_counts), 'maximum_numeric_difference':maximum_numeric_difference,
        'geometry_method':'Transformed centre plus analytic half extents and determinant area, independently checked against vertex/shoelace producer results.',
        'native_filter_max_area_ratio_difference':filter_error,
        'checks':{'all_137_current_label_files':True, 'all_137_cached_image_and_label_identities':True,
                  'r76_r77_identical_cohorts':True, 'r77_recipe_changes_seed_only':True,
                  'all_11352_cached_row_values':True, 'all_411_image_draws':True, 'all_137_controls':True,
                  'full_recipe_identity':True, 'historical_142_based_seeds_preserved':True,
                  'native_filter_outcomes_independently_recomputed':True, 'all_group_distributions':True,
                  'all_review_cases':True, 'source_commit_driver_protocol_bytes':True},
        'band_rounding_sensitivity':{'scope':'Audit-triggered descriptive sensitivity. Primary literal bands are unchanged.',
            'snap_distance_px':.0001, 'source_rows_changing_band':len(changed), 'source_counts':dict(sorted(sensitivity.items())), 'changed_rows':changed},
        'producer_imported':False, 'model_forwards':0, 'optimizer_updates':0, 'fresh_transform_calls':0,
        'limits':['Cached diagnostic presentations are not historical training draws or independent captures.',
                  'Envelope-area ratios concern transformed annotation rectangles, not physical material or segmentation masks.',
                  'No training-accuracy effect or augmentation-policy improvement is established.']}
    target = output / 'independent-validation.json'
    target.write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status':'passed', 'row_values_verified':len(rows), 'images_verified':len(images),
        'maximum_numeric_difference':maximum_numeric_difference,
        'geometry_group_median_max':{k:[v['envelope_area_ratio']['median'],v['envelope_area_ratio']['maximum']] for k,v in groups.items()},
        'receipt':str(target)}, indent=2))


if __name__ == '__main__':
    main()
