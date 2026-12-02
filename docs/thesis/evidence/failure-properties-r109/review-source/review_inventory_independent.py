#!/usr/bin/env python3
"""Independent scratch inventory/matching verifier. Imports no study scorer."""
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

REPO = Path('/workspace/scratch/f1b9c49890c2/dl')
ROOT = Path('/workspace/scratch/fe275009c6d1/analysis-r109')
RETURNED = Path('/workspace/scratch/f1b9c49890c2/analysis-r108/r104-return/return')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def fields(pred):
    return {k: pred[k] for k in ['class_id', 'bbox_xyxy', 'confidence', 'keypoints']}


def iou_matrix(predictions, references):
    if not predictions or not references:
        return np.zeros((len(predictions), len(references)), dtype=np.float64)
    first = np.array([p['bbox_xyxy'] for p in predictions], dtype=np.float64)
    second = np.array([r['bbox_xyxy'] for r in references], dtype=np.float64)
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    extent = np.maximum(high - low, 0)
    intersection = extent[:, :, 0] * extent[:, :, 1]
    area1 = np.prod(np.maximum(first[:, 2:] - first[:, :2], 0), axis=1)
    area2 = np.prod(np.maximum(second[:, 2:] - second[:, :2], 0), axis=1)
    union = area1[:, None] + area2[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def independent_match(predictions, references):
    matrix = iou_matrix(predictions, references)
    occupied = np.zeros(len(references), dtype=bool)
    matches, owners = {}, {}
    categories = ['other'] * len(predictions)
    for pi in sorted(range(len(predictions)), key=lambda j: (-predictions[j]['confidence'], j)):
        if not references:
            continue
        scores = matrix[pi].copy()
        scores[occupied] = -1
        scores[np.array([r['class_id'] != predictions[pi]['class_id'] for r in references])] = -1
        gi = int(scores.argmax())
        if scores[gi] >= .5:
            occupied[gi] = True
            matches[gi] = pi
            categories[pi] = 'matched'
    for pi in range(len(predictions)):
        if categories[pi] == 'matched':
            continue
        own = [int(j) for j in np.where(occupied)[0]
               if matrix[pi, j] >= .5 and predictions[pi]['class_id'] == references[j]['class_id']]
        if own:
            categories[pi] = 'duplicate'
            owners[pi] = own
    return matches, categories, owners, matrix


def load_references(manifest):
    by_image = {}
    for image, metadata in manifest['files'].items():
        label = RETURNED / 'references/r102' / metadata['path']
        require(digest(label) == metadata['sha256'], 'label hash ' + image)
        refs = []
        for index, line in enumerate(label.read_text().splitlines()):
            values = list(map(float, line.split()))
            require(len(values) == 11, 'label width')
            _, cx, cy, width, height, lx, ly, lv, rx, ry, rv = values
            refs.append({'id': f'{image}/R{index + 1:03d}', 'class_id': int(values[0]),
                         'bbox_xyxy': [(cx - width / 2) * 1280, (cy - height / 2) * 720,
                                       (cx + width / 2) * 1280, (cy + height / 2) * 720],
                         'keypoints': [[lx * 1280, ly * 720, int(lv)], [rx * 1280, ry * 720, int(rv)]],
                         'known_corners': int(lv > 0) + int(rv > 0)})
        by_image[image] = refs
    return by_image


def main():
    paths = {'cases': ROOT / 'pdf-work/cases.json',
             'details': RETURNED / 'evaluation/details.json.gz',
             'dense': RETURNED / 'evaluation/native-stage-arrays.npz',
             'manifest': RETURNED / 'references/r102/manifest.json',
             'stage': REPO / 'docs/thesis/evidence/initialization-return-r105/cases-stage-ledger.json',
             'extras': REPO / 'docs/thesis/evidence/initialization-return-r105/cases-extra-ledger.json',
             'geometry': REPO / 'docs/thesis/evidence/quality-extent-r106/geometry-ledger.json.gz'}
    atlas, details, manifest = (read(paths[k]) for k in ['cases', 'details', 'manifest'])
    stages, extras = read(paths['stage']), read(paths['extras'])
    geometry = {r['reference_id']: r for r in read(paths['geometry'])['references']}
    for key in ['details', 'dense', 'manifest', 'stage', 'extras', 'geometry']:
        require(digest(paths[key]) == atlas['source_sha256'][key], 'source hash ' + key)
    require(len(atlas['cases']) == len({r['key'] for r in atlas['cases']}) == 36, 'case uniqueness')
    require(collections.Counter(r['kind'] for r in atlas['cases']) == {'miss': 8, 'duplicate': 2, 'other': 26}, 'case classes')
    require(set(atlas['images']) == set(manifest['files']), 'image set')
    references = load_references(manifest)
    by_id = {r['id']: r for rows in references.values() for r in rows}
    nominal, totals = {}, collections.Counter()
    for image, refs in references.items():
        metadata = manifest['files'][image]
        require(digest(ROOT / 'images' / f'{image}.png') == metadata['image_sha256'], 'image hash')
        require(atlas['images'][image]['references'] == refs, 'exact R102 refs ' + image)
        require(atlas['images'][image]['reference_label_sha256'] == metadata['sha256'], 'atlas label hash')
        require(atlas['images'][image]['image_sha256'] == metadata['image_sha256'], 'atlas image hash')
        for ref in refs:
            totals['references'] += 1
            totals['complete_pairs'] += ref['known_corners'] == 2
            totals['known_corners'] += ref['known_corners']
            for point in ref['keypoints']:
                require(point[2] in [0, 2], 'unexpected visibility')
                require(point[2] != 0 or point == [0., 0., 0], 'unknown point changed')
        for role in ['reference', 'candidate']:
            shown = atlas['images'][image]['models'][role]
            pred = details['predictions'][role]['one2one'][image]
            anchors = details['final_anchor_ids'][role]['one2one'][image]
            require(len(pred) == len(anchors) == len(shown['predictions']), 'returned count')
            matched, categories, owners, matrix = independent_match(pred, refs)
            nominal[role, image] = matched, categories, owners, matrix
            original = details['references']['r102'][role]['one2one']['per_image'][image]
            require(matched == {r['gold_index']: r['prediction_index'] for r in original['matches']}, 'nominal matches')
            require(sorted(owners) == original['duplicate_prediction_indices'], 'nominal duplicates')
            require([j for j in range(len(refs)) if j not in matched] == original['unmatched_gold_indices'], 'nominal misses')
            for pi, (record, anchor, displayed) in enumerate(zip(pred, anchors, shown['predictions'])):
                require(fields(displayed) == record, 'returned fields')
                require(displayed['anchor'] == anchor and displayed['returned'] is True, 'returned anchor')
                require(displayed['category'] == categories[pi], 'returned category')
            expected_cases = {r['reference_id']: r for r in details['references']['r102'][role]['one2one']['cases'] if r['image'] == image}
            require(shown['reference_cases'] == expected_cases, 'reference-case join')
            totals[role + '_matched'] += len(matched)
            totals[role + '_misses'] += len(refs) - len(matched)
            totals[role + '_duplicates'] += len(owners)
            totals[role + '_other'] += categories.count('other')
            totals[role + '_predictions'] += len(pred)
    require((totals['references'], totals['complete_pairs'], totals['known_corners']) == (658, 583, 1224), 'reference totals')
    source_cases = {(role, r['reference_id']): r for role in ['reference', 'candidate'] for r in details['references']['r102'][role]['one2one']['cases']}
    source_stages = {(r['role'], r['reference_id']): r for r in stages if r['head'] == 'one2one'}
    source_extras = {(r['role'], r['image'], r['anchor']): r for r in extras if r['head'] == 'one2one'}
    expected_misses = {rid for (role, rid), r in source_cases.items() if role == 'reference' and not r['detected']}
    require({r['reference_id'] for r in atlas['cases'] if r['kind'] == 'miss'} == expected_misses, 'all misses')
    require({(r['image'], r['primary']['anchor']) for r in atlas['cases'] if r['kind'] != 'miss'} == {(im, an) for role, im, an in source_extras if role == 'reference'}, 'all extras')
    archive = np.load(paths['dense'], allow_pickle=False)
    cache, checked = {}, []

    def verify_prediction(role, image, pred):
        if pred is None:
            return
        if (role, image) not in cache:
            cache[role, image] = archive[f'{role}/one2one/{image}/decoded'][0]
        values = cache[role, image][:, pred['anchor']].astype(np.float32)
        coords = [float(np.clip(values[i] - (np.float32(8) if i in [1, 3, 6, 9] else np.float32(0)),
                                0, 720 if i in [1, 3, 6, 9] else 1280)) for i in [0, 1, 2, 3, 5, 6, 8, 9]]
        expected = {'class_id': 0, 'bbox_xyxy': coords[:4], 'confidence': float(values[4]),
                    'keypoints': [[coords[4], coords[5], float(values[7])], [coords[6], coords[7], float(values[10])]]}
        require(fields(pred) == expected, 'dense remap')
        anchors = details['final_anchor_ids'][role]['one2one'][image]
        require(pred['returned'] == (pred['anchor'] in anchors), 'raw vs returned')
        expected_category = nominal[role, image][1][anchors.index(pred['anchor'])] if pred['returned'] else 'raw'
        require(pred['category'] == expected_category, 'focus prediction category')
        checked.append((role, image, pred['anchor']))

    case_checks = []
    for row in atlas['cases']:
        image, rid, primary, generic = row['image'], row['reference_id'], row['primary'], row['generic']
        require(row['focus_reference'] == (by_id[rid] if rid else None), 'focus exact reference')
        verify_prediction('reference', image, primary)
        verify_prediction('candidate', image, generic)
        for item in row['related_primary']:
            verify_prediction('reference', image, item)
        if row['kind'] == 'miss':
            stage = source_stages['reference', rid]
            require(row['source_stage_record'] == stage and row['stage'] == stage['diagnostic_stage'], 'stage join')
            chosen = sorted([x for x in stage['selected_candidates'] if x['eligible']], key=lambda x: (-x['score'], x['anchor']))[0]
            require(primary['anchor'] == chosen['anchor'], 'miss raw candidate')
            require([p['anchor'] for p in row['related_primary']] == [p['anchor'] for p in chosen['blockers'] if p.get('final_selected')], 'suppression competitors')
            require(by_id[rid]['known_corners'] < 2, 'partial miss')
        else:
            extra = source_extras['reference', image, primary['anchor']]
            require(row['source_extra_record'] == extra and row['kind'] == extra['category'], 'extra join')
            pi = details['final_anchor_ids']['reference']['one2one'][image].index(primary['anchor'])
            maximum = float(nominal['reference', image][3][pi].max())
            require(math.isclose(maximum, row['primary_reference_iou'], abs_tol=1e-14, rel_tol=0), 'maximum overlap')
            if row['kind'] == 'duplicate':
                require(rid in extra['duplicate_owners'], 'duplicate owner')
                require(row['related_primary'][0]['anchor'] == source_cases['reference', rid]['anchor'], 'duplicate associated match')
            if maximum == 0:
                require(rid is None, 'zero-overlap reference not invented')
        if rid:
            other = source_cases['candidate', rid]
            if other['detected']:
                require(generic and generic['returned'] and generic['anchor'] == other['anchor'], 'generic matched comparison')
            else:
                best = geometry[rid]['outputs']['candidate']['one2one']['highest_score_eligible']
                require((generic is None) == (best is None), 'generic comparison presence')
                require(best is None or generic['anchor'] == best['anchor'], 'generic raw candidate')
        else:
            pred = details['predictions']['candidate']['one2one'][image]
            overlap = iou_matrix(pred, [primary])[:, 0]
            anchors = details['final_anchor_ids']['candidate']['one2one'][image]
            best = min(range(len(anchors)), key=lambda j: (-overlap[j], anchors[j]))
            require((generic is None) == (overlap[best] <= 0), 'generic geometric association presence')
            require(generic is None or generic['anchor'] == anchors[best], 'generic geometric association')
        crop = row['crop_xyxy']
        require(0 <= crop[0] < crop[2] <= 1280 and 0 <= crop[1] < crop[3] <= 720, 'crop bounds')
        for item in [primary, generic, *row['related_primary'], row['focus_reference']]:
            if item is not None:
                box = item['bbox_xyxy']
                require(crop[0] <= max(0, box[0]) + 1e-5 and crop[1] <= max(0, box[1]) + 1e-5
                        and crop[2] >= min(1280, box[2]) - 1e-5 and crop[3] >= min(720, box[3]) - 1e-5, 'crop contains focus')
        case_checks.append({'key': row['key'], 'kind': row['kind'], 'reference_id': rid, 'anchor': primary['anchor'], 'source_join_exact': True})
    expected_amendments = {'new_000010/R032': [693, 497, 727, 533], 'new_000010/R030': [453, 607, 493, 643],
                           'new_000011/R059': [786, 447, 810, 471], 'new_000056/R015': [414, 672, 473, 705]}
    for rid, box in expected_amendments.items():
        require(np.allclose(by_id[rid]['bbox_xyxy'], box, rtol=0, atol=2e-5), 'current amendment ' + rid)
    require('new_000010/R036' not in by_id, 'withdrawn typo absent')
    for rid in ['new_000008/R001', 'new_000053/R022', 'new_000055/R023', 'new_000010/R034']:
        require(rid in by_id, 'retained inclusion')
    outside = [r['id'] for r in by_id.values() if r['bbox_xyxy'][0] < 0 or r['bbox_xyxy'][1] < 0 or r['bbox_xyxy'][2] > 1280 or r['bbox_xyxy'][3] > 720]
    receipt = {'schema': 'r109-independent-inventory-review-v1', 'status': 'pass',
               'review_scope': 'Exact joins, independent nominal matching, raw/returned distinction, current annotation policy. No physical ownership certification.',
               'reviewer_script_sha256': digest(__file__), 'case_file_sha256': digest(paths['cases']),
               'input_sha256': {k: digest(v) for k, v in paths.items()}, 'totals': dict(totals),
               'nominal_image_model_states_checked': 40, 'focus_cases_checked': 36,
               'selected_prediction_occurrences_checked_against_dense': len(checked),
               'case_checks': case_checks, 'current_amendment_boxes': {rid: by_id[rid]['bbox_xyxy'] for rid in expected_amendments},
               'microscopically_outside_nominal_reference_ids': outside, 'findings': [],
               'attempt_log': [{'status': 'aborted', 'completed_matching_states': 34, 'incomplete_attempts': 1,
                                'reason': 'Initial reviewer did not handle an empty-reference image; corrected reviewer handles empty image matrices explicitly.'},
                               {'status': 'passed', 'completed_matching_states': 40}],
               'total_independent_matching_calls_including_failed_attempt': 75,
               'annotation_policy_notes': ['R032 uses the narrow post-R101 fragment; its old disconnected broad-front interpretation was withdrawn.',
                   'R102 boundary amendments and all658 stable reference identities are preserved.',
                   'Unknown reference corner values remain [0,0,0]; all known states are2.',
                   'Image10/R034 remains an ownership uncertainty and is retained, not certified as background.',
                   'Image10/R036 was withdrawn as a typo in R103; no substitute is selected.',
                   'Nominal evaluation coordinates retain microscopic serialization excursions. Crops are clipped to the image.',
                   'Zero-overlap extras have no focus reference. Generic nearest-by-IoU comparison is geometric association only.'],
               'limitations': ['No final PDF rendering review yet.', 'No model/training calls or annotation modifications.',
                              'Development material is reused, not independent test evidence.']}
    output = ROOT / 'inventory-independent-review.json'
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(output), 'sha256': digest(output), 'totals': dict(totals),
                      'focus_cases': 36, 'dense_occurrences': len(checked), 'outside_refs': len(outside)}))


if __name__ == '__main__':
    main()
