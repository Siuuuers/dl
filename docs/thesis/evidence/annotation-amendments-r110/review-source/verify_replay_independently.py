#!/usr/bin/env python3
"""Independent R110 audit. No project imports, model calls, or sensitivity rematching.

Exactly 80 R110 image assignments are reconstructed. A fingerprinted scratch
cache prevents extra score calculations if later receipt validation is resumed.
Original R102 outcomes are verified against the original return, not rematched.
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROLES = ('reference', 'candidate')
HEADS = ('one2one', 'one2many')
COUNT_KEYS = ('gold_count', 'prediction_count', 'tp', 'fn', 'fp', 'duplicate_fp', 'other_fp')
NUMERIC_MAX = 0.0
FLOAT_CHECKS = 0


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    return sha_bytes(Path(p).read_bytes())


def read(p):
    p = Path(p)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())


def write(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n')


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def same(a, b, path='', tolerance=1e-9):
    global NUMERIC_MAX, FLOAT_CHECKS
    if isinstance(a, dict) and isinstance(b, dict):
        need(set(a) == set(b), f'{path}: keys differ: {set(a)^set(b)}')
        for k in a:
            same(a[k], b[k], path + '/' + str(k), tolerance)
    elif isinstance(a, list) and isinstance(b, list):
        need(len(a) == len(b), f'{path}: lengths differ {len(a)} vs {len(b)}')
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, path + '/' + str(k), tolerance)
    elif isinstance(a, float) or isinstance(b, float):
        need(isinstance(a, (int, float)) and isinstance(b, (int, float)), f'{path}: numeric type mismatch')
        error = abs(a - b)
        NUMERIC_MAX = max(NUMERIC_MAX, error)
        FLOAT_CHECKS += 1
        need(math.isfinite(error) and error <= tolerance, f'{path}: {a} != {b}; abs error {error}')
    else:
        need(a == b and type(a) is type(b), f'{path}: {a!r} != {b!r}')


def decode_label(line):
    v = [float(x) for x in line.split()]
    need(len(v) == 11, 'label schema')
    x, y, w, h = v[1]*1280, v[2]*720, v[3]*1280, v[4]*720
    return {'class_id': int(v[0]), 'bbox_xyxy': [x-w/2, y-h/2, x+w/2, y+h/2],
            'keypoints': [[v[5]*1280, v[6]*720, int(v[7])], [v[8]*1280, v[9]*720, int(v[10])]]}


def rid(image, index):
    return f'{image}/R{index+1:03d}'


def iou(a, b):
    # Direct union-area expression, independently implemented.
    aw, ah, bw, bh = a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1]
    if min(aw, ah, bw, bh) <= 0:
        return 0.0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw*ih
    return inter/(aw*ah+bw*bh-inter) if inter else 0.0


def usable(p):
    return p[2] >= .5 and math.isfinite(p[0]) and math.isfinite(p[1]) and 0 <= p[0] < 1280 and 0 <= p[1] < 720


def quantile(values, q):
    if not values:
        return None
    a = sorted(values)
    position = (len(a)-1)*q
    low = int(position)
    high = min(low+1, len(a)-1)
    return a[low] + (a[high]-a[low])*(position-low)


def metric(n, m, matches, duplicates, visible, errors):
    return {'gold_count': n, 'prediction_count': m, 'tp': matches, 'fn': n-matches,
            'fp': m-matches, 'duplicate_fp': duplicates, 'other_fp': m-matches-duplicates,
            'visible_endpoints': visible, 'returned_endpoints': len(errors),
            'missing_endpoints': visible-len(errors), 'endpoint_coverage': len(errors)/visible if visible else None,
            'conditional_median_error_px': quantile(errors, .5), 'conditional_p95_error_px': quantile(errors, .95),
            'endpoint_errors_px': errors}


def reconstruct_image(image, gold, pred, anchors):
    # Each prediction may claim one still-unclaimed reference; compare all eligible
    # same-class references and choose highest IoU, breaking ties by lower index.
    claimed = [None] * len(gold)
    chosen = {}
    matches = []
    for pi in sorted(range(len(pred)), key=lambda n: (-pred[n]['confidence'], n)):
        best = None
        for gi, g in enumerate(gold):
            if claimed[gi] is not None or g['class_id'] != pred[pi]['class_id']:
                continue
            overlap = iou(g['bbox_xyxy'], pred[pi]['bbox_xyxy'])
            if overlap >= .5 and (best is None or overlap > best[0]):
                best = (overlap, gi)
        if best is not None:
            overlap, gi = best
            claimed[gi] = pi
            chosen[pi] = gi
            matches.append({'gold_index': gi, 'prediction_index': pi, 'iou': overlap})
    extra = [pi for pi in range(len(pred)) if pi not in chosen]
    owners = {}
    for pi in extra:
        eligible = [m['gold_index'] for m in matches
                    if pred[pi]['class_id'] == gold[m['gold_index']]['class_id']
                    and iou(pred[pi]['bbox_xyxy'], gold[m['gold_index']]['bbox_xyxy']) >= .5]
        if eligible:
            owners[pi] = [rid(image, gi) for gi in eligible]
    errors = []
    for m in matches:
        for g, p in zip(gold[m['gold_index']]['keypoints'], pred[m['prediction_index']]['keypoints']):
            if g[2] == 2 and usable(p):
                errors.append(math.dist(g[:2], p[:2]))
    visible = sum(p[2] == 2 for g in gold for p in g['keypoints'])
    score = metric(len(gold), len(pred), len(matches), len(owners), visible, errors)
    score.update(matches=matches, unmatched_gold_indices=[gi for gi, pi in enumerate(claimed) if pi is None],
                 unmatched_prediction_indices=extra, duplicate_prediction_indices=list(owners),
                 other_fp_prediction_indices=[pi for pi in extra if pi not in owners])
    cases = []
    for gi, g in enumerate(gold):
        pi = claimed[gi]
        corner_outcomes = []
        if pi is not None:
            for slot, gp in enumerate(g['keypoints']):
                if gp[2] != 2:
                    continue
                pp = pred[pi]['keypoints'][slot]
                available = usable(pp)
                error = math.dist(gp[:2], pp[:2]) if available else None
                corner_outcomes.append({'slot': slot, 'available': available, 'error_px': error,
                                        'within5': available and error <= 5, 'within10': available and error <= 10})
        complete = all(p[2] == 2 for p in g['keypoints'])
        maximum = max(c['error_px'] for c in corner_outcomes) if complete and len(corner_outcomes) == 2 and all(c['available'] for c in corner_outcomes) else None
        cases.append({'image': image, 'reference_index': gi, 'reference_id': rid(image, gi),
                      'prediction_index': pi, 'anchor': anchors[pi] if pi is not None else None,
                      'complete_reference': complete, 'detected': pi is not None,
                      'maximum_corner_error_px': maximum, 'within5': maximum is not None and maximum <= 5,
                      'within10': maximum is not None and maximum <= 10, 'known_corner_outcomes': corner_outcomes})
    return {'score': score, 'cases': cases,
            'duplicate_owners': [{'image': image, 'prediction_index': pi, 'anchor': anchors[pi], 'matched_reference_owners': own} for pi, own in owners.items()],
            'unmatched': [{'image': image, 'prediction_index': pi, 'anchor': anchors[pi], 'category': 'duplicate' if pi in owners else 'other', 'prediction': pred[pi]} for pi in extra]}


def bundle(records):
    return {'per_image': {i: r['score'] for i, r in records.items()},
            **{key: [x for r in records.values() for x in r[key]] for key in ('cases', 'duplicate_owners', 'unmatched')}}


def aggregate(result, gold, predictions):
    scores = list(result['per_image'].values())
    errors = [e for s in scores for e in s['endpoint_errors_px']]
    detection = metric(sum(s['gold_count'] for s in scores), sum(s['prediction_count'] for s in scores),
                       sum(s['tp'] for s in scores), sum(s['duplicate_fp'] for s in scores),
                       sum(s['visible_endpoints'] for s in scores), errors)
    detection.pop('endpoint_errors_px')
    detection['image_count'] = len(scores)
    complete = [c for c in result['cases'] if c['complete_reference']]
    pairs = {'eligible': len(complete), 'missed_box': sum(not c['detected'] for c in complete),
             'returned_pairs': sum(c['maximum_corner_error_px'] is not None for c in complete),
             'matched_pair_unavailable': sum(c['detected'] and c['maximum_corner_error_px'] is None for c in complete),
             'within5': sum(c['within5'] for c in complete), 'within10': sum(c['within10'] for c in complete)}
    pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
    groups = {str(n): {'fronts': 0, 'matched': 0} for n in (0, 1, 2)}
    for c in result['cases']:
        k = str(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']))
        groups[k]['fronts'] += 1
        groups[k]['matched'] += c['detected']
    invalid = sum(p['bbox_xyxy'][2] <= p['bbox_xyxy'][0] or p['bbox_xyxy'][3] <= p['bbox_xyxy'][1]
                  for rows in predictions.values() for p in rows)
    return {'detection': detection, 'pairs': pairs, 'known_corner_groups': groups,
            'invalid_outputs': invalid, 'empty_image_outputs': sum(len(predictions[i]) for i, g in gold.items() if not g)}


def states(result, predictions, anchors):
    owner = {(x['image'], x['prediction_index']): sorted(x['matched_reference_owners']) for x in result['duplicate_owners']}
    out = {}
    for image, p in predictions.items():
        score = result['per_image'][image]
        matched = {m['prediction_index']: m['gold_index'] for m in score['matches']}
        dup = set(score['duplicate_prediction_indices'])
        for pi in range(len(p)):
            out[(image, pi)] = {'image': image, 'prediction_index': pi, 'anchor': anchors[image][pi],
                                'category': 'matched' if pi in matched else 'duplicate' if pi in dup else 'other',
                                'matched_reference_id': rid(image, matched[pi]) if pi in matched else None,
                                'duplicate_owner_ids': owner.get((image, pi), [])}
    return out


def case_changes(old_cases, new_cases):
    a, b = ({c['reference_id']: c for c in values} for values in (old_cases, new_cases))
    need(set(a) <= set(b), 'deleted reference case')
    common = sorted(a)
    added = sorted(set(b)-set(a))
    return {'existing_detection_gains': [k for k in common if not a[k]['detected'] and b[k]['detected']],
            'existing_detection_losses': [k for k in common if a[k]['detected'] and not b[k]['detected']],
            'new_reference_cases': [b[k] for k in added],
            'new_reference_detected': sum(b[k]['detected'] for k in added),
            'new_reference_missed': sum(not b[k]['detected'] for k in added),
            'retained_assignment_changes': [{'reference_id': k, 'before_prediction_index': a[k]['prediction_index'], 'before_anchor': a[k]['anchor'],
                                             'after_prediction_index': b[k]['prediction_index'], 'after_anchor': b[k]['anchor']}
                                            for k in common if a[k]['prediction_index'] != b[k]['prediction_index']],
            'existing_pair_changes': {str(t): {'gains': [k for k in common if not a[k][f'within{t}'] and b[k][f'within{t}']],
                                             'losses': [k for k in common if a[k][f'within{t}'] and not b[k][f'within{t}']]} for t in (5, 10)},
            'changed_existing_case_states': [{'reference_id': k, 'before': a[k], 'after': b[k]} for k in common if a[k] != b[k]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--returned', type=Path, required=True)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--atlas', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    args = ap.parse_args()
    started = time.perf_counter()
    e = args.repo/'docs/thesis/evidence/annotation-amendments-r110'
    protocol, freeze, summary, mapping, attachments = [read(e/n) for n in ('protocol.json', 'freeze.json', 'summary.json', 'mark-mapping.json', 'attachment-manifest.json')]
    details, sensitivity = read(e/'replay-details.json.gz'), read(e/'sensitivity.json.gz')
    manifest_path = args.repo/'data/reviews/fronts-2026-12-02-r110/manifest.json'
    manifest = read(manifest_path)
    original_path = args.returned/'evaluation/details.json.gz'
    original = read(original_path)
    atlas = read(args.atlas)
    checked_hashes = {}
    for name, expected in summary['artifact_sha256'].items():
        need(sha(e/name) == expected, f'artifact hash {name}')
        checked_hashes[name] = expected
    need(sha(e/'mark-mapping.json') == protocol['mapping_sha256'] == freeze['mapping_sha256'] == summary['mapping_sha256'], 'mapping freeze hashes')
    need(sha(e/'protocol.json') == freeze['protocol_sha256'] == summary['protocol_sha256'] == manifest['protocol_sha256'], 'protocol freeze hashes')
    need(sha(e/'source/review_annotation_amendments_r110.py') == freeze['runner_sha256'] == protocol['runner_sha256'], 'frozen runner hash')
    need(sha(manifest_path) == summary['reference_manifest_sha256'], 'export manifest hash')
    for key, desc in protocol['inputs'].items():
        if key == 'mapping': path = e/'mark-mapping.json'
        elif key == 'attachment_manifest': path = e/'attachment-manifest.json'
        elif key.startswith('return/'): path = args.returned/key.removeprefix('return/')
        elif key.startswith('repo/scripts/'): path = e/'source'/Path(key).name
        elif key.startswith('repo/data/reviews/fronts-2026-12-01-r102/'):
            path = args.returned/'references/r102'/key.split('fronts-2026-12-01-r102/', 1)[1]
        else: raise AssertionError('Unmapped input '+key)
        need(sha(path) == desc['sha256'], 'input hash '+key)
        need(path.stat().st_size == desc['bytes'], 'input byte count '+key)
        checked_hashes[key] = desc['sha256']
    need(sha(args.archive) == attachments['archive_sha256'] == mapping['archive_sha256'], 'archive hash')
    need(args.archive.stat().st_size == attachments['archive_bytes'], 'archive size')
    need(sha(e/'attachment-manifest.json') == mapping['attachment_manifest_sha256'], 'attachment manifest hash')
    with zipfile.ZipFile(args.archive) as z:
        need(len(z.namelist()) == len(attachments['members']) == 16, 'attachment count')
        for m in attachments['members']:
            raw = z.read(m['original_name'])
            need(sha_bytes(raw) == m['sha256'] == sha(e/'user-marks'/m['file']), 'attachment bytes '+m['id'])
            need(len(raw) == m['bytes'], 'attachment size '+m['id'])
    marks = {m['id']: m for m in attachments['members']}
    need({r['mark_id'] for r in mapping['reviews']} == set(marks), 'all marks mapped once')
    for r in mapping['reviews']:
        old_case = atlas['cases'][r['case_number']-1]
        need(old_case['key'] == r['case_key'] and old_case['image'] == r['image'], 'atlas case identity '+r['mark_id'])
        same(old_case['crop_xyxy'], r['original_atlas_crop_xyxy'], 'atlas crop')
        need(r['source_mark_sha256'] == marks[r['mark_id']]['sha256'], 'mapping screenshot hash')
        need(sha(args.images/(r['image']+'.png')) == r['source_image_sha256'], 'mapping source hash')
    need(details['predictions'] == original['predictions'], 'prediction contents changed')
    need(details['final_anchor_ids'] == original['final_anchor_ids'], 'anchor contents changed')
    need(details['references']['r102'] == original['references']['r102'], 'original R102 outcomes changed')
    predictions_count = sum(len(p) for role in details['predictions'].values() for head in role.values() for p in head.values())
    amendments = {(a['image'], int(a['reference_id'][1:])-1): a for a in mapping['amendments']}
    additions = {(a['image'], int(a['reference_id'][1:])-1): a for a in mapping['additions']}
    need(len(amendments) == 6 and len(additions) == 5, 'planned edit scope')
    observed_changes, observed_additions = [], []
    unchanged_existing_rows = 0
    corners = Counter()
    changed_images = []
    for image, f in sorted(manifest['files'].items()):
        parent = args.returned/'references/r102/labels'/f'{image}.txt'
        output = manifest_path.parent/f['path']
        need(sha(parent) == f['parent_sha256'], 'parent label hash '+image)
        need(sha(output) == f['sha256'] and output.stat().st_size == f['bytes'], 'export label hash '+image)
        need(sha(args.images/(image+'.png')) == f['image_sha256'], 'source image hash '+image)
        old_lines, new_lines = parent.read_text().splitlines(), output.read_text().splitlines()
        old_raw_lines, new_raw_lines = parent.read_bytes().splitlines(keepends=True), output.read_bytes().splitlines(keepends=True)
        need(len(new_lines) == f['rows'] and len(new_lines) >= len(old_lines), 'row count '+image)
        old_gold, new_gold = [decode_label(x) for x in old_lines], [decode_label(x) for x in new_lines]
        same(old_gold, details['gold']['r102'][image], 'decoded original '+image, 1e-8)
        same(new_gold, details['gold']['r110'][image], 'decoded export '+image, 1e-8)
        actual_changed = []
        for gi, before_line in enumerate(old_lines):
            if new_lines[gi] == before_line:
                need(old_raw_lines[gi] == new_raw_lines[gi], 'unchanged row raw bytes '+rid(image, gi))
                unchanged_existing_rows += 1
                need((image, gi) not in amendments, 'planned edit missing')
                continue
            need((image, gi) in amendments, 'unplanned existing row change')
            a = amendments[image, gi]
            requested = copy.deepcopy(old_gold[gi])
            for field, value in a['fields'].items():
                need(field.startswith('bbox.'), 'existing non-box edit')
                requested['bbox_xyxy'][int(field.split('.')[1])] = value
            same(requested, new_gold[gi], 'changed row geometry '+rid(image, gi), 1e-8)
            need(before_line.split()[0] == new_lines[gi].split()[0], 'class token changed')
            need(before_line.split()[5:] == new_lines[gi].split()[5:], 'existing corner tokens changed')
            allowed_tokens = set()
            for field in a['fields']:
                allowed_tokens.update((1,3) if int(field.split('.')[1]) in (0,2) else (2,4))
            need(all(x == y for ti,(x,y) in enumerate(zip(before_line.split(),new_lines[gi].split())) if ti not in allowed_tokens), 'unmarked normalized token changed')
            observed_changes.append(rid(image, gi)); actual_changed.append(gi+1)
        actual_added = []
        for gi in range(len(old_lines), len(new_lines)):
            need((image, gi) in additions, 'unplanned appended row')
            same(additions[image, gi]['target'], new_gold[gi], 'added geometry '+rid(image, gi), 1e-8)
            observed_additions.append(rid(image, gi)); actual_added.append(gi+1)
        same(actual_changed, f['changed_rows'], 'changed row manifest')
        same(actual_added, f['added_rows'], 'added row manifest')
        if actual_changed or actual_added: changed_images.append(image)
        for g in new_gold:
            corners[sum(p[2] == 2 for p in g['keypoints'])] += 1
            for p in g['keypoints']:
                need(p[2] in (0, 2), 'visibility code')
                need(p[2] != 0 or p == [0.0, 0.0, 0], 'unknown endpoint not zero')
    counts = {'fronts': sum(corners.values()), 'known_corners': sum(k*v for k,v in corners.items()),
              'complete_pairs': corners[2], 'known_corner_groups': {str(k): corners[k] for k in (0,1,2)},
              'images': len(manifest['files']), 'changed_images': len(changed_images),
              'changed_existing_fronts': len(observed_changes), 'added_fronts': len(observed_additions), 'deleted_fronts': 0}
    same(counts, manifest['expected_counts'], 'actual reference counts')
    need(counts['known_corners'] == 1226 and counts['complete_pairs'] == 583, 'corner totals')
    need(len(observed_changes) == 6 and len(observed_additions) == 5 and unchanged_existing_rows == 652, 'actual edit scope')
    # Cache stores only independent reconstruction, before comparison to saved scores.
    fingerprint = sha_bytes(json.dumps({'gold': details['gold']['r110'], 'predictions': details['predictions'], 'anchors': details['final_anchor_ids']}, sort_keys=True).encode())
    if args.cache.exists():
        cached = read(args.cache)
        need(cached['input_fingerprint'] == fingerprint and cached['image_score_evaluations'] == 80, 'independent cache fingerprint/budget')
        reconstructed = cached['reconstructed']
        new_score_evaluations = 0
    else:
        reconstructed = {role: {} for role in ROLES}
        n = 0
        for role in ROLES:
            for head in HEADS:
                records = {}
                for image in sorted(details['gold']['r110']):
                    need(n < 80, '80-image budget exceeded')
                    records[image] = reconstruct_image(image, details['gold']['r110'][image], details['predictions'][role][head][image], details['final_anchor_ids'][role][head][image])
                    n += 1
                reconstructed[role][head] = bundle(records)
        need(n == 80, 'image count')
        write(args.cache, {'input_fingerprint': fingerprint, 'image_score_evaluations': n, 'reconstructed': reconstructed})
        new_score_evaluations = n
    totals, decompositions, independent_changes = {}, {}, {}
    for role in ROLES:
        totals[role], decompositions[role], independent_changes[role] = {}, {}, {}
        for head in HEADS:
            result = reconstructed[role][head]
            pred, anchors = details['predictions'][role][head], details['final_anchor_ids'][role][head]
            same(result, details['references']['r110'][role][head], role+'/'+head+' all assignments/cases')
            measurement = aggregate(result, details['gold']['r110'], pred)
            same(measurement, summary['measurement']['references']['r110'][role][head], 'aggregate '+role+'/'+head)
            totals[role][head] = measurement
            old = details['references']['r102'][role][head]
            changes = case_changes(old['cases'], result['cases'])
            a, b = states(old, pred, anchors), states(result, pred, anchors)
            changes['prediction_state_changes'] = [{'before': a[k], 'after': b[k]} for k in sorted(a) if a[k] != b[k]]
            same(changes, details['changes'][role][head], 'all changes '+role+'/'+head)
            same(changes, summary['changes'][role][head], 'summary changes '+role+'/'+head)
            independent_changes[role][head] = changes
            old_count, new_count = summary['counts']['r102'][role][head], summary['counts']['r110'][role][head]
            gain, loss, new_tp, new_fn = len(changes['existing_detection_gains']), len(changes['existing_detection_losses']), changes['new_reference_detected'], changes['new_reference_missed']
            need(old_count['tp']+gain-loss+new_tp == new_count['tp'], 'TP decomposition')
            need(old_count['fn']-gain+loss+new_fn == new_count['fn'], 'FN decomposition')
            need(new_count['prediction_count']-new_count['tp'] == new_count['fp'], 'FP conservation')
            need(new_count['fp'] == new_count['duplicate_fp']+new_count['other_fp'], 'extra partition')
            decompositions[role][head] = {'old_tp': old_count['tp'], 'old_fn': old_count['fn'], 'existing_gains': gain,
                                          'existing_losses': loss, 'new_matches': new_tp, 'new_misses': new_fn,
                                          'final_tp': new_count['tp'], 'final_fn': new_count['fn'],
                                          'final_duplicates': new_count['duplicate_fp'], 'final_other_extras': new_count['other_fp'],
                                          'identity': 'TPnew=TPold+existing gains-existing losses+new matches; FNnew=FNold-existing gains+existing losses+new misses'}
    # Saved sensitivity records: identity and arithmetic audit only. No iou() or
    # reconstruct_image() call occurs below; this is not an extra sweep.
    nominal_state_by_model = {(r,h): states(reconstructed[r][h], details['predictions'][r][h], details['final_anchor_ids'][r][h]) for r in ROLES for h in HEADS}
    sens_changes = []
    scalar_keys = Counter()
    range_counts = {r: {h: {k: [] for k in ('fn','duplicate_fp','other_fp')} for h in HEADS} for r in ROLES}
    zero_checks = 0
    checked_sens_models = 0
    for rec in sensitivity['records']:
        image, gi = rec['image'], int(rec['reference_id'][1:])-1
        scalar_keys[(image, rec['reference_id'], rec['field'], rec['offset_px'])] += 1
        need(rec['full_reference_id'] == image+'/'+rec['reference_id'], 'sensitivity reference ID')
        coord = int(rec['field'].split('.')[1])
        same(rec['nominal_value'], details['gold']['r110'][image][gi]['bbox_xyxy'][coord], 'sensitivity nominal scalar')
        same(rec['requested_value'], rec['nominal_value']+rec['offset_px'], 'sensitivity requested scalar')
        same(rec['clipped_value'], max(0, min(1280 if coord in (0,2) else 720, rec['requested_value'])), 'sensitivity clipping')
        need(rec['valid'], 'unexpected invalid saved sensitivity record')
        for role in ROLES:
            for head in HEADS:
                checked_sens_models += 1
                x = rec['models'][role][head]
                nominal = reconstructed[role][head]
                before_cases = [c for c in nominal['cases'] if c['image'] == image]
                saved_score = x['per_image_score']
                matches = {m['gold_index']: m['prediction_index'] for m in saved_score['matches']}
                need(len(matches) == saved_score['tp'] == sum(c['detected'] for c in x['cases']), 'sensitivity assignment count')
                for c in x['cases']:
                    need(c['image'] == image and c['reference_id'] == rid(image, c['reference_index']), 'sensitivity case identity')
                    need(c['prediction_index'] == matches.get(c['reference_index']), 'sensitivity saved assignment identity')
                    expected_anchor = details['final_anchor_ids'][role][head][image][c['prediction_index']] if c['prediction_index'] is not None else None
                    need(c['anchor'] == expected_anchor, 'sensitivity anchor identity')
                derived = case_changes(before_cases, x['cases'])
                for key, val in derived.items(): same(val, x['changes'][key], 'sensitivity '+key)
                nominal_score = nominal['per_image'][image]
                for key in COUNT_KEYS:
                    same(x['cohort_detection_counts'][key], totals[role][head]['detection'][key] - nominal_score[key] + saved_score[key], 'sensitivity cohort arithmetic')
                same(x['image_measurement']['detection'], {**{k:v for k,v in saved_score.items() if k in totals[role][head]['detection']}, 'image_count': 1}, 'sensitivity image metric identity')
                for change in x['changes']['prediction_state_changes']:
                    b, a = change['before'], change['after']
                    need(b['image'] == a['image'] == image and b['prediction_index'] == a['prediction_index'], 'sensitivity prediction continuity')
                    pi = a['prediction_index']
                    same(b, nominal_state_by_model[role,head][image,pi], 'sensitivity before-state identity')
                    need(b['anchor'] == a['anchor'] == details['final_anchor_ids'][role][head][image][pi], 'sensitivity prediction anchor')
                    reverse = {p:g for g,p in matches.items()}
                    cat = 'matched' if pi in reverse else 'duplicate' if pi in saved_score['duplicate_prediction_indices'] else 'other'
                    need(a['category'] == cat, 'sensitivity category identity')
                    need(a['matched_reference_id'] == (rid(image, reverse[pi]) if pi in reverse else None), 'sensitivity prediction owner')
                if rec['offset_px'] == 0:
                    same(saved_score, nominal_score, 'zero-offset score')
                    same(x['cases'], before_cases, 'zero-offset cases')
                    need(not x['changes']['prediction_state_changes'], 'zero-offset prediction changes')
                    zero_checks += 1
                for k in range_counts[role][head]: range_counts[role][head][k].append(x['cohort_detection_counts'][k])
                if x['changes']['changed_existing_case_states'] or x['changes']['prediction_state_changes']:
                    sens_changes.append({'image': image, 'reference_id': rec['reference_id'], 'field': rec['field'], 'offset_px': rec['offset_px'],
                                         'role': role, 'head': head, 'cohort_counts': x['cohort_detection_counts'],
                                         'detection_gains': derived['existing_detection_gains'], 'detection_losses': derived['existing_detection_losses'],
                                         'retained_assignment_changes': derived['retained_assignment_changes'],
                                         'pair_changes': derived['existing_pair_changes'], 'prediction_state_changes': x['changes']['prediction_state_changes']})
    expected_scalar_keys = {(r['image'],r['reference_id'],r['field'],offset) for r in protocol['sensitivity']['scalar_cases'] for offset in (-2,0,2)}
    need(set(scalar_keys) == expected_scalar_keys and all(n == 1 for n in scalar_keys.values()), 'sensitivity grid inventory')
    need(len(sensitivity['records']) == 90 and checked_sens_models == 360 and zero_checks == 120, 'saved sensitivity audit budget')
    ranges = {r: {h: {k: [min(v),max(v)] for k,v in values.items()} for h,values in heads.items()} for r,heads in range_counts.items()}
    report = {'schema': 'r110-independent-replay-review-v1', 'status': 'passed',
              'reviewed_utc': datetime.now(timezone.utc).isoformat(), 'review_script_sha256': sha(__file__),
              'method': 'Standalone Python direct-union IoU matcher with deterministic confidence/index order; no project matcher imports. Independent corner availability/distances and category ownership reconstructed.',
              'work': {'independent_r110_image_score_evaluations': 80, 'new_image_score_evaluations_this_invocation': new_score_evaluations,
                       'r102_image_rematches': 0, 'sensitivity_image_rematches': 0, 'model_calls': 0, 'prediction_mutations': 0},
              'provenance': {'archive_sha256': sha(args.archive), 'mapping_sha256': sha(e/'mark-mapping.json'),
                             'original_prediction_details_sha256': sha(original_path), 'checked_input_hashes': checked_hashes,
                             'attachment_bytes_verified': 16, 'atlas_mappings_verified': 16, 'source_images_verified': 20,
                             'all_predictions_equal_original': True, 'all_final_anchor_ids_equal_original': True,
                             'unchanged_saved_prediction_records': predictions_count, 'old_outcomes_equal_original_return': True},
              'label_audit': {'counts': counts, 'existing_rows_changed': observed_changes, 'rows_appended': observed_additions,
                              'unchanged_existing_rows_byte_exact': unchanged_existing_rows, 'existing_corner_tokens_unchanged': True,
                              'changed_images': changed_images, 'unresolved_ids_preserved': [r['image']+'/'+r['reference_id'] if 'reference_id' in r else r['image'] for r in mapping['unresolved']]},
              'assignment_audit': {'images': 80, 'reference_cases': 4*counts['fronts'], 'complete_reference_cases': 4*counts['complete_pairs'],
                                   'all_case_states_categories_owners_and_corner_outcomes_agree': True,
                                   'numeric_tolerance_absolute': 1e-9, 'label_serialization_tolerance_absolute_px': 1e-8,
                                   'largest_observed_numeric_difference': NUMERIC_MAX, 'floating_comparisons': FLOAT_CHECKS},
              'measurements': totals, 'decomposition': decompositions, 'changes': independent_changes,
              'saved_sensitivity_audit': {'records':90, 'model_records':360, 'zero_offset_equivalences':120,
                                         'matching_recomputations':0, 'scope':'Inventory, source identities, saved assignment/category consistency, zero-offset equivalence and count arithmetic only; no new matching sweep.',
                                         'cohort_count_ranges':ranges, 'records_with_case_or_prediction_state_changes':sens_changes},
              'interpretation': ['The supplied one-to-one result is 6 misses, 2 duplicates, 19 other extras under amended references; model outputs are identical.',
                                  'The generic one-to-one result is 18 misses, 0 duplicates, 30 other extras, including an adverse loss of existing new88/R043.',
                                  'Five additions raise the denominator from 658 to 663. Report existing gains/losses and new matches separately.',
                                  'The supplied one-to-one R043 assignment switches from broad A16998 to narrow A9195; the broad output remains an other extra.',
                                  'Supplied one-to-many duplicate decrease 5 to 4 includes a duplicate-to-other reclassification, not removal of a model output.',
                                  'All 583 complete reference pairs per arm are preserved; complete-corner success counts are unchanged.',
                                  'Saved +/-2px sensitivity records are discrete diagnostics, not annotator-error estimates or probabilities.'],
              'runtime_seconds': time.perf_counter()-started}
    write(e/'independent-replay-review.json', report)
    lines = ['# Independent R110 replay review', '', '**Status: passed.** The reference amendments and the reported recognition/corner outcomes agree with an independent implementation.', '',
             '## What was independently checked', '',
             '- All 16 uploaded JPEGs match their archive members and recorded hashes; all 16 atlas mappings and 20 original RGB image hashes agree.',
             '- Exactly 6 existing rows have box changes and 5 rows are appended. All 652 other existing rows are byte-identical; every existing corner token is unchanged.',
             '- The reference has 663 fronts, 1,226 known corners and 583 complete pairs. The two restored left corners add no complete pairs.',
             f'- All {predictions_count:,} saved prediction records and all final anchor IDs equal the original R104 return exactly.',
             '- Exactly 80 R110 image assignments were independently reconstructed, including 2,652 reference cases, duplicate owners, all extra categories, and complete/partial corner outcomes.',
             '- No R102 or sensitivity matching was rerun. The 360 saved sensitivity model records were audited for identity and arithmetic consistency; 120 zero-offset records agree with the nominal results.', '',
             '## Main result and decomposition', '',
             '| Model/start | Head | Old misses | Existing gains | Existing losses | New matches / misses | Final misses | Duplicates | Other extras |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for role in ROLES:
        for head in HEADS:
            d = decompositions[role][head]
            lines.append(f'| {role} | {head} | {d["old_fn"]} | {d["existing_gains"]} | {d["existing_losses"]} | {d["new_matches"]} / {d["new_misses"]} | {d["final_fn"]} | {d["final_duplicates"]} | {d["final_other_extras"]} |')
    lines += ['', 'Here reference means supplied cassette initialization; candidate means generic pose initialization. Each model keeps exactly the same outputs. The changed counts measure a revised annotation reference, not additional learned ability.', '',
              '## Adverse and categorical transitions', '',
              '- Generic-start loses existing new_000088/R043 in both heads after the box is narrowed. This adverse result is retained.',
              '- Supplied one-to-one keeps R043 detected but changes its owner from broad A16998 to narrow A9195. The broad output becomes an other extra; it was not removed.',
              '- Supplied one-to-many changes new_000088/A16999 from duplicate to other. Therefore its duplicate count decrease is not a reduction in the number of returned outputs.',
              '- Generic-start changes the matched anchor for existing new_000089/R048 in both heads. In one-to-many, its known-corner error moves from 3.58 px to 6.34 px, crossing the 5 px endpoint threshold while remaining within 10 px.',
              '- The 583 complete reference pairs are unchanged. Complete-pair counts within 5/10 px remain 573/582 for supplied one-to-one; 569/582 for supplied one-to-many; 560/583 for generic one-to-one; 569/582 for generic one-to-many.', '',
              '## Saved sensitivity audit', '',
              'This audit examines saved outputs only and does not repeat the matching sweep. All 90 scalar/offset records are present once, with 360 model records. Their identities, nominal values, clipping, case-to-prediction assignments, transition lists and whole-cohort count arithmetic are internally consistent. The 120 zero-offset model records reproduce nominal cases and scores.', '',
              '| Model/start | Head | Miss range | Duplicate range | Other-extra range |', '|---|---|---|---|---|']
    for role in ROLES:
        for head in HEADS:
            r = ranges[role][head]
            lines.append(f'| {role} | {head} | {r["fn"]} | {r["duplicate_fp"]} | {r["other_fp"]} |')
    lines += ['', '### All eight saved sensitivity state changes', '',
              '| Source/reference | Model/start and head | Scalar offset | Observed saved transition |',
              '|---|---|---|---|']
    field_names = {'bbox.0': 'xmin', 'bbox.1': 'ymin', 'bbox.2': 'xmax', 'bbox.3': 'ymax'}
    for row in sens_changes:
        transitions = '; '.join(f'A{c["before"]["anchor"]}: {c["before"]["category"]} to {c["after"]["category"]}' for c in row['prediction_state_changes'])
        lines.append(f'| {row["image"]}/{row["reference_id"]} | {row["role"]} / {row["head"]} | {field_names[row["field"]]} {row["offset_px"]:+d} px | {transitions} |')
    lines += ['', 'Each row changes one coordinate independently. These are not simultaneous perturbations, so their count effects must not be added as though they occurred in one run.', '', f'{len(sens_changes)} saved scalar/model records change at least one case or prediction state. The JSON includes every such record and its identities, including adverse changes. Offsets are discrete transfer diagnostics, not probabilities or measured annotator variance.', '',
              '## Numerical and reproducibility limits', '',
              f'The independent overlap calculation uses the direct union-area formula. Floating values agree within an absolute 1e-9 comparison tolerance (maximum observed difference {NUMERIC_MAX:.3g}, including label decode checks with a 1e-8 pixel tolerance). Assignment decisions, categories, identities and integer counts agree exactly.', '',
              'The review script imports no production matcher and performs no model operation. Its fingerprinted scratch cache prevents repeated image-score calculations if receipt validation is resumed. Original R102 score records are verified for exact value equality against the original saved return rather than independently rematched. The saved sensitivity audit checks recorded identities/arithmetic, not a second threshold sweep.', '']
    (e/'independent-replay-review.md').write_text('\n'.join(lines))
    print(json.dumps({'status':report['status'], 'scores':80, 'new_scores_this_invocation':new_score_evaluations,
                      'reference_counts':counts, 'decomposition':decompositions, 'sensitivity_changed_records':len(sens_changes),
                      'numeric_max':NUMERIC_MAX, 'seconds':report['runtime_seconds']}, indent=2))


if __name__ == '__main__':
    main()
