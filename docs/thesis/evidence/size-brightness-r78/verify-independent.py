#!/usr/bin/env python3
"""Independently verify R78 rasters, features, outcome joins and summaries.

No producer, project scorer, Torch or Ultralytics imports. Pixel membership uses
direct coordinate comparisons, and quantiles use explicit sorted interpolation.
Recognition identities come from independently audited R76/R77 evidence.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

PROTOCOL_SHA = '0601b045e0df472b0c5fb5e6f54b1ce5b37814cdbf9a4eee44826a63902bac88'
PRIOR_COMMIT = 'fb19fa16499f0eabefe54e187342b14f15e0f454'
ARMS = ('native_decay', 'constant_many')
BANDS = ('<8', '8-<16', '16-<32', '>=32')
FEATURES = ('width_px', 'height_px', 'area_px2', 'aspect_ratio', 'brightness_median',
            'brightness_p90_p10', 'ring_median', 'ring_difference_signed', 'ring_difference_absolute',
            'brightness_image_centered', 'height_within_image_known_rank', 'brightness_within_image_known_rank',
            'range_within_image_known_rank', 'contrast_within_image_known_rank')
BLOCK_FEATURES = ('height_px', 'brightness_median', 'brightness_p90_p10', 'ring_difference_absolute',
                  'height_within_image_known_rank', 'brightness_within_image_known_rank',
                  'range_within_image_known_rank', 'contrast_within_image_known_rank')
CHECKS = Counter()
MAX_DELTA = 0.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def check(observed, expected, label):
    global MAX_DELTA
    if isinstance(expected, dict):
        assert isinstance(observed, dict) and set(observed) == set(expected), (label, 'keys')
        for key in expected:
            check(observed[key], expected[key], label + '/' + str(key))
    elif isinstance(expected, list):
        assert isinstance(observed, list) and len(observed) == len(expected), (label, 'length')
        for i, (a, b) in enumerate(zip(observed, expected)):
            check(a, b, label + '/' + str(i))
    elif expected is None:
        assert observed in (None, ''), (label, observed, expected)
        CHECKS['null_fields'] += 1
    elif isinstance(expected, bool):
        assert observed == expected or observed == str(expected), (label, observed, expected)
        CHECKS['boolean_fields'] += 1
    elif isinstance(expected, (int, float)):
        actual = float(observed)
        assert math.isfinite(actual) and math.isfinite(expected), (label, 'nonfinite')
        delta = abs(actual - expected)
        MAX_DELTA = max(MAX_DELTA, delta)
        assert delta <= 1e-9, (label, observed, expected, delta)
        CHECKS['numeric_fields'] += 1
    else:
        assert observed == expected, (label, observed, expected)
        CHECKS['string_fields'] += 1


def quantile(values, q):
    ordered = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    if not len(ordered):
        return None
    position = (len(ordered)-1)*q
    low, high = math.floor(position), math.ceil(position)
    return float(ordered[low] + (position-low)*(ordered[high]-ordered[low]))


def statistics(values):
    values = [v for v in values if v is not None]
    return {'n': len(values), **{key: quantile(values, q) for key, q in
                                [('min', 0.), ('q25', .25), ('median', .5), ('q75', .75), ('max', 1.)]}}


def summarize(rows, features):
    return {feature: statistics([r[feature] for r in rows]) for feature in features}


def pixels(plane, box, expand=0):
    # Direct physical pixel-centre membership, independent of ceil-based slicing.
    l, t, r, b = box
    xs = np.flatnonzero((np.arange(1280)+.5 >= l-expand) & (np.arange(1280)+.5 < r+expand))
    ys = np.flatnonzero((np.arange(720)+.5 >= t-expand) & (np.arange(720)+.5 < b+expand))
    region = plane[np.ix_(ys, xs)]
    if expand:
        outside = ((ys[:, None]+.5 < t) | (ys[:, None]+.5 >= b) |
                   (xs[None, :]+.5 < l) | (xs[None, :]+.5 >= r))
        return region[outside]
    return region.reshape(-1)


def feature_row(plane, box):
    l, t, r, b = box
    width, height = r-l, b-t
    inside, ring = pixels(plane, box), pixels(plane, box, expand=5)
    middle, ring_middle = quantile(inside, .5), quantile(ring, .5)
    difference = middle-ring_middle if middle is not None and ring_middle is not None else None
    return {'left_px': l, 'top_px': t, 'right_px': r, 'bottom_px': b,
            'width_px': width, 'height_px': height, 'area_px2': max(0., width)*max(0., height),
            'aspect_ratio': width/height if min(width, height) > 0 else None,
            'height_band': BANDS[sum(height >= edge for edge in (8, 16, 32))],
            'region_pixels': len(inside), 'ring_pixels': len(ring), 'brightness_median': middle,
            'brightness_p90_p10': quantile(inside, .9)-quantile(inside, .1) if len(inside) else None,
            'ring_median': ring_middle, 'ring_difference_signed': difference,
            'ring_difference_absolute': abs(difference) if difference is not None else None}


def overlaps(a, b):
    inter = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    area_a = max(0., a[2]-a[0])*max(0., a[3]-a[1])
    area_b = max(0., b[2]-b[0])*max(0., b[3]-b[1])
    union = area_a+area_b-inter
    return inter/union if union > 0 else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    folder = root / 'docs/thesis/evidence/size-brightness-r78'
    assert sha(folder / 'protocol.json') == PROTOCOL_SHA
    protocol, inputs, produced = (read(folder / name) for name in ('protocol.json', 'inputs.json', 'summary.json'))
    validation = read(folder / 'validation.json')
    assert validation['status'] == 'passed' and validation['script_sha256'] == inputs['script_sha256'] == sha(root / 'scripts/analyze_size_brightness_r78.py')
    for name, identity in validation['outputs'].items():
        assert sha(folder / name) == identity, name
    bound = {str(folder / name): sha(folder / name) for name in validation['outputs']}
    bound[str(folder / 'validation.json')] = sha(folder / 'validation.json')
    bound[str(folder / 'protocol.json')] = PROTOCOL_SHA
    manifest_path = root / protocol['primary_reference'] / 'manifest.json'
    assert sha(manifest_path) == protocol['reference_manifest_sha256']
    manifest = read(manifest_path)
    bound[str(manifest_path)] = sha(manifest_path)
    bundles = {}
    for revision in ('r76', 'r77'):
        where = root / ('docs/thesis/evidence/branch-schedule-' + revision + '-return')
        files = inputs[revision]['files']
        for name, identity in files.items():
            assert sha(where / name) == identity, (revision, name)
            if revision == 'r76':
                data = subprocess.check_output(['git', '-C', str(root), 'show', PRIOR_COMMIT + ':' + str((where / name).relative_to(root))])
                assert data == (where / name).read_bytes(), (revision, name, 'published')
            else:
                assert read(where / 'inventory.json')[name]['sha256'] == identity
            bound[str(where / name)] = identity
        audit = read(where / 'independent-outcome-validation.json')
        contract = read(where / 'independent-execution-contract.json')
        assert audit['status'] == contract['status'] == 'passed'
        for arm in ARMS:
            assert inputs[revision]['model_sha256'][arm] == contract['models'][arm]['sha256']
        independent_cases = where / 'independent-reference-cases.json.gz'
        assert sha(independent_cases) == audit['outputs_sha256']['reconstructed-reference-cases.json.gz']
        bundles[revision] = {name: read(where / name) for name in files}
        bundles[revision]['independent_cases'] = read(independent_cases)
        bound[str(independent_cases)] = sha(independent_cases)
        bound[str(where / 'independent-outcome-validation.json')] = sha(where / 'independent-outcome-validation.json')
        bound[str(where / 'independent-execution-contract.json')] = sha(where / 'independent-execution-contract.json')
    runs = {}
    for spec in protocol['runs']:
        name, arm = spec['name'], spec['arm']
        bundle = bundles[name.split('_')[0]]
        assert bundle['plan.json']['recipe_settings']['seed'] == spec['seed']
        runs[name] = {'spec': spec, 'prediction': bundle['predictions.json.gz'][arm],
                      'scores': bundle['per-image.json.gz']['r73'][arm],
                      'cases': {row['image'] + '/R' + str(row['reference_index']+1).zfill(3): row
                                for row in bundle['independent_cases']['r73'][arm]['original']},
                      'summary': bundle['summary.json']['measurement']['references']['r73'][arm]}
    observed = {}
    for name in ('reference-cases.csv', 'prediction-cases.csv', 'per-image.csv', 'within-image-contrasts.csv'):
        with (folder / name).open() as handle:
            observed[name] = list(csv.DictReader(handle))
    ref_observed = {row['reference_id']: row for row in observed['reference-cases.csv']}
    pred_observed = {(row['run'], row['image'], int(row['prediction_index'])): row for row in observed['prediction-cases.csv']}
    image_observed = {(row['run'], row['image']): row for row in observed['per-image.csv']}
    block_observed = {(row['run'], row['image'], int(row['known_corners'])): row for row in observed['within-image-contrasts.csv']}
    assert len(ref_observed) == len(observed['reference-cases.csv']) == 658
    assert len(pred_observed) == len(observed['prediction-cases.csv']) == 2770
    assert len(image_observed) == len(observed['per-image.csv']) == 80
    assert len(block_observed) == len(observed['within-image-contrasts.csv']) == 29
    images = {row['image']: row for row in inputs['images']}
    assert set(images) == set(manifest['files']) and len(images) == 20
    references, predictions, image_rows = [], [], []
    for image, item in sorted(manifest['files'].items()):
        image_path = args.images / (image + '.png')
        assert sha(image_path) == images[image]['sha256'] == item['image_sha256']
        assert image_path.stat().st_size == images[image]['bytes']
        bound[str(image_path)] = sha(image_path)
        with Image.open(image_path) as picture:
            assert picture.size == (1280, 720)
            rgb = np.asarray(picture.convert('RGB'), dtype=np.int64)
        # Exact decimal coefficients as integer arithmetic, then one division.
        plane = (rgb[:, :, 0]*2126 + rgb[:, :, 1]*7152 + rgb[:, :, 2]*722)/10000.
        path = manifest_path.parent / item['path']
        assert sha(path) == item['sha256'] == images[image]['label_sha256']
        bound[str(path)] = sha(path)
        targets, local = [], []
        for gi, line in enumerate(path.read_text().splitlines()):
            v = list(map(float, line.split()))
            assert len(v) == 11
            box = [(v[1]-v[3]/2)*1280, (v[2]-v[4]/2)*720, (v[1]+v[3]/2)*1280, (v[2]+v[4]/2)*720]
            targets.append(box)
            local.append({'image': image, 'reference_index': gi, 'reference_id': image + '/R' + str(gi+1).zfill(3),
                          'known_corners': int(v[7] == 2) + int(v[10] == 2), **feature_row(plane, box)})
        assert len(targets) == item['rows'] == images[image]['fronts']
        center = quantile([r['brightness_median'] for r in local], .5)
        for row in local:
            row['brightness_image_centered'] = row['brightness_median']-center
        for known in (0, 1, 2):
            block = [r for r in local if r['known_corners'] == known]
            for row in block:
                row['image_known_block_size'] = len(block)
                for feature, dest in [('height_px', 'height_within_image_known_rank'), ('brightness_median', 'brightness_within_image_known_rank'),
                                      ('brightness_p90_p10', 'range_within_image_known_rank'), ('ring_difference_absolute', 'contrast_within_image_known_rank')]:
                    less = sum(other[feature] < row[feature] for other in block)
                    tied = sum(other[feature] == row[feature] for other in block)
                    row[dest] = (less + tied/2)/len(block)
        for name, run in runs.items():
            ps = run['prediction']['original'][image]
            qs = run['prediction']['two_view'][image]
            assert len(ps) == len(qs)
            for a, b in zip(ps, qs):
                assert all(a[key] == b[key] for key in ('class_id', 'confidence', 'bbox_xyxy'))
            scores = run['scores']['original'][image]
            for key in ('tp', 'fn', 'fp', 'duplicate_fp', 'other_fp', 'matches', 'unmatched_gold_indices', 'unmatched_prediction_indices', 'duplicate_prediction_indices'):
                assert scores[key] == run['scores']['two_view'][image][key]
            match = {r['prediction_index']: r['gold_index'] for r in scores['matches']}
            duplicates = set(scores['duplicate_prediction_indices'])
            assert duplicates <= set(scores['unmatched_prediction_indices'])
            for row in local:
                case = run['cases'][row['reference_id']]
                pi = case['prediction_index']
                row[name+'_detected'] = case['detected']
                row[name+'_prediction_index'] = pi
                row[name+'_match_iou'] = overlaps(targets[row['reference_index']], ps[pi]['bbox_xyxy']) if pi is not None else None
            for pi, p in enumerate(ps):
                values = [overlaps(p['bbox_xyxy'], target) for target in targets]
                gi = min(range(len(targets)), key=lambda i: (-values[i], i)) if values and max(values) > 0 else None
                target = local[gi] if gi is not None else None
                row = {'run': name, 'seed': run['spec']['seed'], 'arm': run['spec']['arm'], 'image': image,
                       'prediction_index': pi, 'primary_prediction_id': p.get('primary_prediction_id'),
                       'category': 'matched' if pi in match else 'duplicate' if pi in duplicates else 'other_extra',
                       'confidence': p['confidence'],
                       'matched_reference_id': image+'/R'+str(match[pi]+1).zfill(3) if pi in match else None,
                       **feature_row(plane, p['bbox_xyxy']),
                       'best_overlap_reference_id': target['reference_id'] if target else None,
                       'best_overlap_known_corners': target['known_corners'] if target else None,
                       'best_overlap_iou': values[gi] if target else 0.}
                row['width_ratio_to_best_overlap_reference'] = row['width_px']/target['width_px'] if target else None
                row['height_ratio_to_best_overlap_reference'] = row['height_px']/target['height_px'] if target else None
                check(pred_observed[(name, image, pi)], row, 'prediction/'+name+'/'+image+'/'+str(pi))
                predictions.append(row)
            image_row = {'run': name, 'seed': run['spec']['seed'], 'arm': run['spec']['arm'], 'image': image,
                         **{k: scores[k] for k in ('gold_count', 'prediction_count', 'tp', 'fn', 'fp', 'duplicate_fp', 'other_fp')}}
            for known in (0, 1, 2):
                group = [r for r in local if r['known_corners'] == known]
                image_row[f'known_{known}_fronts'] = len(group)
                image_row[f'known_{known}_missed'] = sum(not r[name+'_detected'] for r in group)
            check(image_observed[(name, image)], image_row, 'image/'+name+'/'+image)
            image_rows.append(image_row)
        for row in local:
            row['missed_run_count'] = sum(not row[name+'_detected'] for name in runs)
            check(ref_observed[row['reference_id']], row, 'reference/'+row['reference_id'])
        references.extend(local)
        CHECKS['original_images_and_label_files'] += 1
    CHECKS['reference_rows'] = len(references)
    CHECKS['prediction_rows'] = len(predictions)
    CHECKS['image_outcome_rows'] = len(image_rows)

    expected_runs = {}
    for name, run in runs.items():
        details = {'seed': run['spec']['seed'], 'arm': run['spec']['arm'],
                   'saved_original': run['summary']['original'], 'saved_two_view': run['summary']['two_view'],
                   'known_corner_groups': {}, 'within_image_known_comparisons': {}, 'prediction_categories': {}}
        for known in (0, 1, 2):
            group = [r for r in references if r['known_corners'] == known]
            misses = [r for r in group if not r[name+'_detected']]
            hits = [r for r in group if r[name+'_detected']]
            details['known_corner_groups'][str(known)] = {'fronts': len(group), 'missed': len(misses), 'detected': len(hits),
                'missed_images': len({r['image'] for r in misses}),
                'height_bands': {band: {'fronts': sum(r['height_band'] == band for r in group),
                                       'missed': sum(r['height_band'] == band for r in misses),
                                       'detected': sum(r['height_band'] == band for r in hits)} for band in BANDS},
                'missed_features': summarize(misses, FEATURES), 'detected_features': summarize(hits, FEATURES)}
            blocks = []
            for image in sorted({r['image'] for r in group}):
                m = [r for r in misses if r['image'] == image]
                h = [r for r in hits if r['image'] == image]
                if not m or not h:
                    continue
                row = {'run': name, 'image': image, 'known_corners': known, 'missed_fronts': len(m), 'detected_fronts': len(h)}
                for feature in BLOCK_FEATURES:
                    a, b = quantile([r[feature] for r in m], .5), quantile([r[feature] for r in h], .5)
                    row[feature+'_missed_median'], row[feature+'_detected_median'], row[feature+'_difference'] = a, b, a-b
                check(block_observed[(name, image, known)], row, 'block/'+name+'/'+image+'/'+str(known))
                blocks.append(row)
                CHECKS['within_image_known_comparison_rows'] += 1
            details['within_image_known_comparisons'][str(known)] = {'blocks_with_both_outcomes': len(blocks),
                'features': {feature: {'difference_distribution': statistics([r[feature+'_difference'] for r in blocks]),
                                       'negative_blocks': sum(r[feature+'_difference'] < 0 for r in blocks),
                                       'positive_blocks': sum(r[feature+'_difference'] > 0 for r in blocks),
                                       'tied_blocks': sum(r[feature+'_difference'] == 0 for r in blocks)} for feature in BLOCK_FEATURES}}
        fields = FEATURES[:9] + ('confidence', 'width_ratio_to_best_overlap_reference', 'height_ratio_to_best_overlap_reference')
        for category in ('matched', 'duplicate', 'other_extra'):
            group = [r for r in predictions if r['run'] == name and r['category'] == category]
            details['prediction_categories'][category] = {'outputs': len(group), 'images': len({r['image'] for r in group}),
                'distinct_positive_overlap_references': len({r['best_overlap_reference_id'] for r in group if r['best_overlap_reference_id']}),
                'features': summarize(group, fields), 'best_overlap_known_corner_groups': {}}
            for known in (0, 1, 2, None):
                subset = [r for r in group if r['best_overlap_known_corners'] == known]
                details['prediction_categories'][category]['best_overlap_known_corner_groups'][str(known)] = {
                    'outputs': len(subset), 'images': len({r['image'] for r in subset}),
                    'distinct_positive_overlap_references': len({r['best_overlap_reference_id'] for r in subset if r['best_overlap_reference_id']}),
                    'wider_than_reference': sum(r['width_ratio_to_best_overlap_reference'] > 1 for r in subset) if known is not None else None,
                    'features': summarize(subset, fields)}
        expected_runs[name] = details
    check(produced['runs'], expected_runs, 'summary/runs')
    counts = {str(k): sum(r['known_corners'] == k for r in references) for k in (0, 1, 2)}
    check(produced['known_corner_counts'], counts, 'summary/known-corners')
    check(produced['miss_stability']['fronts_by_number_of_runs_missing'],
          {str(k): sum(r['missed_run_count'] == k for r in references) for k in range(5)}, 'summary/repeated-misses')
    for known in (0, 1, 2):
        check(produced['miss_stability']['known_corner_strata'][str(known)],
              {str(k): sum(r['missed_run_count'] == k and r['known_corners'] == known for r in references) for k in range(5)}, 'summary/repeated-stratum')
    for key, predicate in [('missed_in_every_run', lambda n: n == 4), ('missed_in_any_run', lambda n: n > 0)]:
        check(produced['miss_stability'][key], [r['reference_id'] for r in references if predicate(r['missed_run_count'])], 'summary/'+key)
    borderline = [{'reference': r['reference_id'], 'known_corners': r['known_corners'], 'height_px': r['height_px'],
                   'literal_height_band': r['height_band'], 'missed_run_count': r['missed_run_count']}
                  for r in references if min(abs(r['height_px']-edge) for edge in (8, 16, 32)) < 1e-5]
    sensitivity_spec = read(folder / 'rounding-sensitivity-protocol.json')
    sensitivity_hash = sha(folder / 'rounding-sensitivity-protocol.json')
    assert sensitivity_hash == inputs['rounding_sensitivity_protocol_sha256'] == '64c603a7b90db0fed52965b9774c00ada2e78092950a6541477461ddd6894d00'
    bound[str(folder / 'rounding-sensitivity-protocol.json')] = sensitivity_hash
    assert sensitivity_spec['tolerance_px'] == 1e-5 and sensitivity_spec['boundaries_px'] == [8, 16, 32]
    changed, sensitivity_bands = [], {}
    for row in references:
        height = row['height_px']
        nearby = [edge for edge in (8, 16, 32) if abs(height-edge) <= 1e-5]
        assert len(nearby) <= 1
        snapped = nearby[0] if nearby else height
        band = BANDS[sum(snapped >= edge for edge in (8, 16, 32))]
        sensitivity_bands[row['reference_id']] = band
        if band != row['height_band']:
            changed.append({'reference_id': row['reference_id'], 'known_corners': row['known_corners'],
                            'stored_coordinate_height_px': height, 'sensitivity_height_px': snapped,
                            'original_band': row['height_band'], 'sensitivity_band': band,
                            **{name+'_detected': row[name+'_detected'] for name in runs}})
    table = {name: {str(known): {band: {
        'fronts': sum(r['known_corners'] == known and sensitivity_bands[r['reference_id']] == band for r in references),
        'missed': sum(r['known_corners'] == known and sensitivity_bands[r['reference_id']] == band and not r[name+'_detected'] for r in references)}
        for band in BANDS} for known in (0, 1, 2)} for name in runs}
    sensitivity = {'schema': 'size-brightness-r78-rounding-sensitivity-v1',
        'protocol_sha256': sensitivity_hash, 'status': sensitivity_spec['status'], 'tolerance_px': 1e-5,
        'boundaries_px': [8, 16, 32], 'changed_band_references': changed, 'changed_band_count': len(changed),
        'changed_band_partial_fronts': sum(r['known_corners'] < 2 for r in changed),
        'sensitivity_bands_by_run_and_known_corners': table,
        'primary_features_modified': False, 'annotation_values_modified': False}
    check(read(folder / 'rounding-sensitivity.json'), sensitivity, 'rounding-sensitivity')
    check(produced['numerical_boundary_sensitivity'], sensitivity, 'summary/rounding-sensitivity')
    CHECKS['rounding_sensitivity_changed_references'] = len(changed)
    CHECKS['rounding_sensitivity_partial_references'] = sum(r['known_corners'] < 2 for r in changed)
    CHECKS['rounding_sensitivity_run_stratum_band_cells'] = len(runs)*3*len(BANDS)
    receipt = {'schema': 'size-brightness-r78-independent-validation-v1', 'status': 'passed',
        'script_sha256': sha(__file__), 'producer_script_sha256': inputs['script_sha256'], 'protocol_sha256': PROTOCOL_SHA,
        'inputs_sha256': bound, 'checks': dict(CHECKS), 'maximum_absolute_numeric_difference': MAX_DELTA,
        'producer_functions_imported': False, 'project_scorer_imported': False,
        'model_forwards': 0, 'optimizer_updates': 0, 'annotation_values_modified': False,
        'independent_methods': ['Direct Boolean membership of each original pixel centre, including expanded-ring exclusion.',
             'Integer coefficient RGB brightness and explicit sorted linear quantiles.',
             'All reference/prediction geometries, ranks, controls, outcome joins, groups, per-image rows and summary distributions reconstructed.',
             'All affected IDs and 48 run-by-known-corner-by-band cells in the separately declared posthoc boundary sensitivity reconstructed.',
             'Saved recognition identities bound to independently verified R76/R77 case and contract records.'],
        'near_historical_height_edges': borderline,
        'interpretation_limits': ['Stored normalized-label coordinates can lie numerically just below nominal 8/16/32-pixel edges. The frozen literal band rule is reproduced; these cutoffs are descriptive rather than physically exact separators.',
             'Encoded brightness and box/ring contrast are pixel proxies. No calibrated illumination, causal effect, foreground mask, or new-image generalization is inferred.',
             '29 blocks are repeated outcome-specific photograph-by-known-corner comparisons across four models, not 29 independent photographic samples.',
             'The verifier audits numerical data; figure appearance and prose interpretation require separate review.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps({'status': 'passed', 'checks': dict(CHECKS), 'maximum_difference': MAX_DELTA,
                      'output': str(args.output), 'sha256': sha(args.output), 'near_height_edges': borderline}, indent=2))


if __name__ == '__main__':
    main()
