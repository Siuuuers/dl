#!/usr/bin/env python3
"""Build the current recognition case manifest from frozen R71 and R69 evidence.

All matching, duplicate classification, complete-pair errors, and case extraction
use independent standard-library code. This script does not run inference or
alter annotations. --r71-results is an extracted R71 archive directory, --images
contains the 20 original PNG photographs, and --output is a result directory.
Final P-numbers identify final output positions. Native output IDs are separate.
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct


def load(p):
    b = p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix == '.gz' else b)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def iou(a, b):
    z = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - z
    return z / u if u else 0.0


def parse(txt):
    out = []
    for line in txt.splitlines():
        v = list(map(float, line.split()))
        c, x, y, w, h = v[:5]
        out.append({'class_id': int(c), 'bbox_xyxy': [(x - w / 2) * 1280, (y - h / 2) * 720, (x + w / 2) * 1280, (y + h / 2) * 720], 'keypoints': [[v[5] * 1280, v[6] * 720, int(v[7])], [v[8] * 1280, v[9] * 720, int(v[10])]], 'source_row': line})
    return out


def rid(image, gi):
    return f'r67/{image}/R{gi + 1:03d}'


def pid(image, pi):
    return f'baseline/{image}/P{pi + 1:03d}'


def corners(p):
    return [v[0] is not None and v[1] is not None and math.isfinite(v[0]) and math.isfinite(v[1]) and (0 <= v[0] < 1280) and (0 <= v[1] < 720) and (v[2] >= 0.5) for v in p['keypoints']]


def build_manifest(R71, R69, IMAGES):
    pred = load(R71 / 'predictions.json.gz')['baseline']
    assert pred == load(R69 / 'predictions.json.gz')['fresh_cpu']['two_view']
    textlabels = load(R71 / 'reference-labels.json.gz')['r67']
    gold = {s: parse(t) for s, t in textlabels.items()}
    stages = [x for x in load(R69 / 'target-stages.json.gz') if x['reference'] == 'r67']
    sm = {(x['image'], x['reference_index'], x['view']): x for x in stages}
    outputs = [x for x in load(R71 / 'output-states.json.gz') if x['reference'] == 'r67' and x['variant'] == 'baseline']
    ost = {(x['image'], x['prediction_index']): x for x in outputs}
    ts = load(R71 / 'target-states.json.gz')['baseline']['r67']
    tst = {(x['image'], x['reference_index']): x for x in ts}
    per = load(R71 / 'per-image.json.gz')['baseline']['r67']
    traces = load(R69 / 'traces.json.gz')
    dupledger = {(x['image'], x['prediction_index']): x for x in load(R69 / 'duplicate-competitions.json.gz') if x['reference'] == 'r67' and x['stage'] == 'two_view'}
    image_records = {}
    misses = []
    extras = []
    checks = []
    expected_images = {x['id']: x['image_sha256'] for x in load(R71 / 'summary.json')['image_inputs']}
    assert set(expected_images) == set(gold)
    for s in sorted(gold):
        assert digest(IMAGES / (s + '.png')) == expected_images[s]
        g = gold[s]
        assert all(x['confidence'] > 0.25 for x in pred[s])
        p = pred[s]
        unmatched = set(range(len(g)))
        matched = {}
        matches = []
        for pi in sorted(range(len(p)), key=lambda z: (-p[z]['confidence'], z)):
            choices = [(iou(p[pi]['bbox_xyxy'], g[gi]['bbox_xyxy']), gi) for gi in unmatched if p[pi]['class_id'] == g[gi]['class_id']]
            choices = [x for x in choices if x[0] >= 0.5]
            if choices:
                ov, gi = min(choices, key=lambda x: (-x[0], x[1]))
                unmatched.remove(gi)
                matched[pi] = gi
                matches.append({'gold_index': gi, 'prediction_index': pi, 'iou': ov})
        assert len(matches) == len(per[s]['matches']) and all((a['gold_index'] == b['gold_index'] and a['prediction_index'] == b['prediction_index'] and (abs(a['iou'] - b['iou']) < 1e-12) for a, b in zip(matches, per[s]['matches']))), s
        dups = []
        others = []
        pr = []
        for pi, q in enumerate(p):
            eligible = [gi for gi in range(len(g)) if iou(q['bbox_xyxy'], g[gi]['bbox_xyxy']) >= 0.5]
            status = 'matched' if pi in matched else 'duplicate' if any((gi not in unmatched for gi in eligible)) else 'other_extra'
            assert ost[s, pi]['status'] == status, (s, pi, status)
            near = sorted([{'reference_id': rid(s, gi), 'reference_index': gi, 'iou': iou(q['bbox_xyxy'], t['bbox_xyxy']), 'is_missed': gi in unmatched, 'known_corners': sum((x[2] == 2 for x in t['keypoints']))} for gi, t in enumerate(g)], key=lambda x: (-x['iou'], x['reference_index']))[:3]
            record = {
                'prediction_id': pid(s, pi),
                'prediction_index': pi,
                'display_id': f'P{pi + 1:03d}',
                'image': s,
                'status': status,
                'prediction': q,
                'accepted_corners': corners(q),
                'native_primary_prediction_id': q['primary_prediction_id'],
                'native_original_anchor_index': traces['original'][s]['postclip_anchor_indices'][pi],
                'matched_reference_id': rid(s, matched[pi]) if pi in matched else None,
                'nearest_references': near,
            }
            assert traces['original'][s]['native_anchor_indices'][q['primary_prediction_id'] - 1] == record['native_original_anchor_index']
            if status == 'duplicate':
                dups.append(pi)
                record['duplicate_competitions'] = dupledger[s, pi]['competitors']
            if status == 'other_extra':
                others.append(pi)
            if status != 'matched':
                extras.append(record)
            pr.append(record)
        gr = []
        for gi, t in enumerate(g):
            known = sum((k[2] == 2 for k in t['keypoints']))
            row = {
                'reference_id': rid(s, gi),
                'reference_index': gi,
                'display_id': f'R{gi + 1:03d}',
                'image': s,
                'target': t,
                'known_corners': known,
                'detected': gi not in unmatched,
                'matched_prediction_id': next((pid(s, pi) for pi, gj in matched.items() if gj == gi), None),
                'corner_result': tst[s, gi],
            }
            gr.append(row)
            assert tst[s, gi]['detected'] == (gi not in unmatched)
            assert tst[s, gi]['complete_reference'] == (known == 2)
            if known == 2:
                pi = next((pi for pi, gj in matched.items() if gj == gi), None)
                errors = [math.hypot(u[0] - v[0], u[1] - v[1]) for u, v in zip(p[pi]['keypoints'], t['keypoints'])] if pi is not None and all(corners(p[pi])) else []
                for threshold in (5, 10):
                    assert tst[s, gi]['within' + str(threshold)] == bool(errors and max(errors) <= threshold)
                if errors:
                    assert abs(max(errors) - tst[s, gi]['maximum_corner_error_px']) < 1e-10
            if gi in unmatched:
                original = sm[s, gi, 'original']
                reflected = sm[s, gi, 'reflected']
                assert original['stage'] != 'matched'
                near = sorted([{'prediction_id': pid(s, pi), 'prediction_index': pi, 'iou': iou(q['bbox_xyxy'], t['bbox_xyxy']), 'confidence': q['confidence'], 'status': ost[s, pi]['status'], 'prediction': q} for pi, q in enumerate(p)], key=lambda x: (-x['iou'], -x['confidence'], x['prediction_index']))[:3]
                case = {
                    **row,
                    'loss_stage': original['stage'],
                    'original_stage_evidence': original,
                    'reflected_stage_evidence': reflected,
                    'nearest_final_predictions': near,
                }
                if original['stage'] == 'native_nms':
                    trace = traces['original'][s]
                    w = []
                    for a in original['eligible_above_confidence_anchor_indices']:
                        z = trace['native_suppression'][str(a)]
                        keeper = z['suppressor']
                        pi = trace['postclip_anchor_indices'].index(keeper) if keeper in trace['postclip_anchor_indices'] else None
                        w.append({'suppressed_anchor': a, 'suppressor_anchor': keeper, 'native_pair_iou': z['pair_iou_fp32'], 'final_prediction_index': pi, 'final_prediction_id': pid(s, pi) if pi is not None else None, 'final_prediction': p[pi] if pi is not None else None, 'suppressor_reference_iou': iou(p[pi]['bbox_xyxy'], t['bbox_xyxy']) if pi is not None else None})
                    case['native_suppression_witnesses'] = w
                misses.append(case)
        assert len(dups) == per[s]['duplicate_fp']
        assert unmatched == set(per[s]['unmatched_gold_indices'])
        image_records[s] = {
            'image_path': str(IMAGES / (s + '.png')),
            'sha256': digest(IMAGES / (s + '.png')),
            'width': 1280,
            'height': 720,
            'counts': {
                'references': len(g),
                'predictions': len(p),
                'matched': len(matched),
                'misses': len(unmatched),
                'extras': len(dups) + len(others),
                'duplicates': len(dups),
                'other_extras': len(others),
            },
            'references': gr,
            'predictions': pr,
        }
        assert tuple(struct.unpack('>II', (IMAGES / (s + '.png')).read_bytes()[16:24])) == (1280, 720)
        checks.append({'image': s, 'matching_exact': True, 'output_statuses_exact': True, 'target_statuses_exact': True})
    extras.sort(key=lambda x: (-x['prediction']['confidence'], x['image'], x['prediction_index']))
    for i, x in enumerate(extras):
        x['global_extra_confidence_rank'] = i + 1
    misses.sort(key=lambda x: (x['image'], x['reference_index']))
    assert len(misses) == 18 and len(extras) == 50 and (sum((x['status'] == 'duplicate' for x in extras)) == 14)
    assert {(x['image'], x['reference_index']) for x in misses} == {(x['image'], x['reference_index']) for x in stages if x['view'] == 'original' and x['stage'] != 'matched'}
    panels = [{'id': 'geometry_cluster',
      'image': 'new_000011',
      'crop_xyxy': [560, 402, 840, 498],
      'references': ['R055', 'R056', 'R057', 'R059', 'R060'],
      'title': 'Small visible fronts, boxes that extend too far',
      'priority': 1},
     {'id': 'partial_competition',
      'image': 'new_000009',
      'crop_xyxy': [566, 407, 852, 545],
      'references': ['R054', 'R055', 'R056'],
      'title': 'Crowded partial fronts and competing outputs',
      'priority': 2},
     {'id': 'suppression_case',
      'image': 'new_000090',
      'crop_xyxy': [540, 415, 680, 555],
      'references': ['R039', 'R040', 'R041', 'R042', 'R050'],
      'title': 'A higher-score box suppresses an eligible box',
      'priority': 3},
     {'id': 'broad_partial_misses',
      'image': 'new_000010',
      'crop_xyxy': [420, 420, 780, 690],
      'references': ['R014', 'R030', 'R032', 'R033'],
      'title': 'Misses are not all tiny boxes',
      'priority': 4},
     {'id': 'restored_thin_top',
      'image': 'new_000053',
      'crop_xyxy': [590, 0, 735, 85],
      'references': ['R022'],
      'title': 'A thin front at the photograph edge',
      'priority': 5},
     {'id': 'right_partial_edges',
      'image': 'new_000008',
      'crop_xyxy': [1150, 365, 1280, 525],
      'references': ['R033', 'R034'],
      'title': 'Visible front fragments at the right edge',
      'priority': 6},
     {'id': 'near_confidence_cutoff',
      'image': 'new_000008',
      'crop_xyxy': [1150, 0, 1280, 90],
      'references': ['R007'],
      'title': 'A valid candidate just below the confidence cutoff',
      'priority': 7},
     {'id': 'wide_partial_extra',
      'image': 'new_000088',
      'crop_xyxy': [720, 410, 860, 510],
      'references': ['R051'],
      'title': 'Confident wide boxes beside a missed partial front',
      'priority': 8},
     {'id': 'top_high_score_unmatched',
      'image': 'new_000008',
      'crop_xyxy': [500, 0, 780, 80],
      'references': [],
      'title': 'High-confidence unmatched output at the upper edge',
      'priority': 9},
     {'id': 'bottom_high_score_unmatched',
      'image': 'new_000056',
      'crop_xyxy': [375, 595, 535, 720],
      'references': [],
      'title': 'High-confidence unmatched output near the lower edge',
      'priority': 10},
     {'id': 'double_duplicate',
      'image': 'new_000059',
      'crop_xyxy': [590, 370, 830, 510],
      'references': ['R018'],
      'title': 'Two extra outputs compete with one matched front',
      'priority': 11}]
    for p in panels:
        s = p['image']
        p['reference_ids'] = [f'r67/{s}/{x}' for x in p['references']]
        p['selected_misses'] = [x['reference_id'] for x in misses if x['reference_id'] in p['reference_ids']]

        def intersects(b, c):
            return min(b[2], c[2]) > max(b[0], c[0]) and min(b[3], c[3]) > max(b[1], c[1])
        p['contained_extra_ids'] = [x['prediction_id'] for x in extras if x['image'] == s and intersects(x['prediction']['bbox_xyxy'], p['crop_xyxy'])]
        p['extra_global_confidence_ranks'] = [x['global_extra_confidence_rank'] for x in extras if x['prediction_id'] in p['contained_extra_ids']]
        by_miss = {x['reference_id']: x for x in misses}
        by_extra = {x['prediction_id']: x for x in extras}
        if p['id'] == 'geometry_cluster':
            local = [x for x in misses if x['image'] == s]
            geometry = sum(x['loss_stage'] == 'no_iou_eligible_decoded_box' for x in local)
            confidence = sum(x['loss_stage'] == 'confidence_gate' for x in local)
            ranks = ' and '.join(map(str, p['extra_global_confidence_ranks'][:2]))
            p['reason'] = (f"{len(local)} misses in one photograph. {geometry} have no raw box reaching "
                f"matching IoU, and {confidence} loses eligible boxes at confidence filtering. "
                f"The two highest-scored unmatched outputs in this photograph rank {ranks} "
                "among all unmatched outputs.")
        elif p['id'] == 'partial_competition':
            p['reason'] = ("Two restored partial fronts have different loss stages, one at confidence "
                "filtering and one without an eligible decoded box. The third missed front has no "
                "known corner. Local overlap alone does not establish duplicate physical ownership.")
        elif p['id'] == 'suppression_case':
            case = by_miss[f'r67/{s}/R039']
            candidate = case['original_stage_evidence']['highest_score_eligible_candidate']
            witness = next(x for x in case['native_suppression_witnesses']
                if x['suppressed_anchor'] == candidate['anchor_index'])
            p['reason'] = ("The only original-view native-NMS miss. The highest-score eligible "
                f"candidate has score {candidate['prediction']['confidence']:.6f} and reference "
                f"IoU {candidate['reference_iou']:.6f}. Its retained suppressor has score "
                f"{witness['final_prediction']['confidence']:.6f} and reference IoU "
                f"{witness['suppressor_reference_iou']:.6f}. Nearby outputs show duplicate competitions.")
        elif p['id'] == 'broad_partial_misses':
            widths = []
            for label in ('R014', 'R032'):
                box = by_miss[f'r67/{s}/{label}']['target']['bbox_xyxy']
                widths.append(f'{box[2]-box[0]:.0f} x {box[3]-box[1]:.0f}')
            p['reason'] = (f"Four confidence losses include {' and '.join(widths)} pixel reference "
                "boxes. These cases test the assumption that enlargement alone resolves the misses.")
        elif p['id'] == 'restored_thin_top':
            case = by_miss[f'r67/{s}/R022']
            box = case['target']['bbox_xyxy']
            candidate = case['original_stage_evidence']['highest_score_eligible_candidate']
            error = candidate['known_corner_outcomes'][0]['error_px']
            p['reason'] = (f"Restored one-known-corner front, {box[2]-box[0]:.0f} x "
                f"{box[3]-box[1]:.0f} pixels. The highest-score eligible box scores "
                f"{candidate['prediction']['confidence']:.6f} with known-corner error {error:.2f} px. "
                "A duplicate-only trigger may have no local competition to activate it.")
        elif p['id'] == 'right_partial_edges':
            values = [by_miss[f'r67/{s}/{label}']['original_stage_evidence']
                ['highest_score_eligible_candidate']['prediction']['confidence'] for label in ('R033','R034')]
            p['reason'] = (f"Two confidence failures with highest eligible scores {values[0]:.6f} "
                f"and {values[1]:.6f}. They lie at the real photograph boundary.")
        elif p['id'] == 'near_confidence_cutoff':
            case = by_miss[f'r67/{s}/R007']
            score = case['original_stage_evidence']['highest_score_eligible_candidate']['prediction']['confidence']
            p['reason'] = (f"Highest eligible score {score:.6f}, below the strict 0.25 cutoff. "
                "Detection recovery and known-corner accuracy must be measured separately.")
        elif p['id'] == 'wide_partial_extra':
            box = by_miss[f'r67/{s}/R051']['target']['bbox_xyxy']
            values = [by_extra[f'baseline/{s}/{label}']['prediction']['confidence'] for label in ('P056','P057')]
            p['reason'] = (f"Missed one-known-corner front, {box[2]-box[0]:.2f} x {box[3]-box[1]:.2f} "
                f"pixels. Two unmatched outputs score {values[0]:.6f} and {values[1]:.6f}. "
                "Crop selection should distinguish excessive box width from repeated detection.")
        elif p['id'] in ('top_high_score_unmatched', 'bottom_high_score_unmatched'):
            label = 'P029' if p['id'] == 'top_high_score_unmatched' else 'P020'
            extra = by_extra[f'baseline/{s}/{label}']
            nearest = extra['nearest_references'][0]
            reference_label = nearest['reference_id'].rsplit('/', 1)[1]
            p['reason'] = (f"Global unmatched-output confidence rank {extra['global_extra_confidence_rank']}, "
                f"score {extra['prediction']['confidence']:.6f}. Its greatest reference overlap is "
                f"IoU {nearest['iou']:.4f} with {reference_label}, below the 0.50 matching threshold. "
                "Compare the predicted box with the annotated front extent.")
        else:
            values = [by_extra[f'baseline/{s}/{label}']['duplicate_competitions'][0]
                ['prediction_pair_iou'] for label in ('P019','P020')]
            p['reason'] = (f"Two reference-based duplicates have IoU {values[0]:.6f} and {values[1]:.6f} "
                "with the matched prediction, below native NMS 0.70. This is a direct example "
                "for prediction-triggered local inspection.")
    assert len(set((x for p in panels for x in p['selected_misses']))) == 18
    inputs = [
        R69 / 'predictions.json.gz',
        R71 / 'source.json',
        R71 / 'summary.json',
        R71 / 'predictions.json.gz',
        R71 / 'reference-labels.json.gz',
        R71 / 'per-image.json.gz',
        R71 / 'target-states.json.gz',
        R71 / 'output-states.json.gz',
        R69 / 'target-stages.json.gz',
        R69 / 'duplicate-competitions.json.gz',
        R69 / 'traces.json.gz',
    ]
    manifest = {
        'schema_version': 'r72-case-audit-v1',
        'source_commit': load(R71 / 'source.json')['source_commit'],
        'published_evidence_commit': '4ffcbda10cd38bc1b1fe161fa453ffb0bb3e5b18',
        'generator_source_sha256': digest(Path(__file__)),
        'reference': 'r67',
        'method': 'R71 fresh full-image original/reflected corner-average baseline, numerically identical to R69 fresh CPU baseline',
        'image_dimensions': [1280, 720],
        'settings': {
            'confidence_strictly_above': 0.25,
            'matching_iou_at_least': 0.5,
            'native_nms_iou_strictly_above': 0.7,
            'accepted_corner_confidence_at_least': 0.5,
        },
        'counts': {
            'images': len(image_records),
            'reference_fronts': sum((len(g) for g in gold.values())),
            'predictions': sum((len(p) for p in pred.values())),
            'matched_fronts': sum((x['detected'] for x in ts)),
            'misses': len(misses),
            'extras': len(extras),
            'duplicates_in_extras': sum((x['status'] == 'duplicate' for x in extras)),
            'other_extras': sum((x['status'] == 'other_extra' for x in extras)),
            'complete_pairs': sum((x['complete_reference'] for x in ts)),
            'complete_pairs_within5': sum((x['within5'] for x in ts)),
            'complete_pairs_within10': sum((x['within10'] for x in ts)),
            'incomplete_fronts': sum((not x['complete_reference'] for x in ts)),
            'incomplete_fronts_matched': sum((not x['complete_reference'] and x['detected'] for x in ts)),
        },
        'definitions': {
            'miss': 'A reference front with no matched final prediction at IoU at least 0.50 under fixed confidence-sorted one-to-one matching.',
            'extra': 'A final prediction with no matched reference under the same rule.',
            'duplicate': 'An extra whose box overlaps an already matched reference at IoU at least 0.50. Included in extras.',
            'other_extra': 'An unmatched prediction outside that duplicate subset. This status alone does not decide physical front ownership.',
            'indices': 'reference_index and prediction_index are zero-based. R001 and P001 are one-based reference-row and final-output display identities. Native primary_prediction_id is the separate one-based original native output index before postclip filtering. native_original_anchor_index is zero-based in the original decoded tensor. These identities must not be interchanged.',
            'point_markers': 'Show annotation corners only when availability flag is 2. Show model corners only when finite, in bounds, and confidence at least0.50. Unknown annotation corners are not zero-valued physical coordinates.',
            'crop_views': 'Display crops enlarge existing pixels for visual inspection. They are not an additional camera measurement or an inference result.',
        },
        'provenance': [{'path': str(p), 'sha256': digest(p), 'bytes': p.stat().st_size} for p in inputs],
        'prediction_identity_mappings': {
            'final_records_with_different_native_primary_id': [{'prediction_id': x['prediction_id'], 'native_primary_prediction_id': x['native_primary_prediction_id'], 'native_original_anchor_index': x['native_original_anchor_index']} for v in image_records.values() for x in v['predictions'] if x['native_primary_prediction_id'] != x['prediction_index'] + 1],
        },
        'verification': {
            'independent_matching_replay_no_repository_imports': True,
            'all_20_image_hashes_match_R71_summary': True,
            'baseline_records_exactly_equal_R69_fresh_cpu': True,
            'all_complete_pair_errors_and_thresholds_independently_replayed': True,
            'native_final_identity_mapping_verified': True,
            'checks': checks,
            'miss_set_equals_original_stage_miss_set': True,
            'all_18_misses_in_recommended_panels': True,
        },
        'stage_counts': dict(collections.Counter((x['loss_stage'] for x in misses))),
        'image_priority': sorted([{'image': s, **v['counts']} for s, v in image_records.items()], key=lambda x: (-x['misses'], -x['extras'], x['image'])),
        'images': image_records,
        'misses': misses,
        'unmatched_ranked_by_confidence': extras,
        'recommended_panels': panels,
    }
    for k in list(manifest['definitions']):
        manifest['definitions'][k] = manifest['definitions'][k].replace('at least0', 'at least 0').replace('strictly0', 'strictly 0')
    return manifest


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8')


def compressed(data):
    stream = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0, compresslevel=9) as handle:
        handle.write(data)
    return stream.getvalue()


def write_manifest(r71, r69, images, output):
    manifest = build_manifest(r71.resolve(), r69.resolve(), images.resolve())
    output.mkdir(parents=True, exist_ok=True)
    packed = compressed(encoded(manifest))
    manifest_path = output / 'current-cases.json.gz'
    manifest_path.write_bytes(packed)
    selected = {identity for panel in manifest['recommended_panels'] for identity in panel['contained_extra_ids']}
    summary = {
        'schema_version': 'r72-case-summary-v1',
        'counts': manifest['counts'],
        'stage_counts': manifest['stage_counts'],
        'misses_by_known_corner_count': dict(collections.Counter((str(x['known_corners']) for x in manifest['misses']))),
        'image_priority': manifest['image_priority'],
        'missed_reference_ids': [x['reference_id'] for x in manifest['misses']],
        'recommended_panels': manifest['recommended_panels'],
        'unmatched_outputs_intersecting_recommended_panels': len(selected),
        'unmatched_predictions_by_confidence': [{'prediction_id': x['prediction_id'], 'status': x['status'], 'confidence': x['prediction']['confidence'], 'global_extra_confidence_rank': x['global_extra_confidence_rank'], 'nearest_references': x['nearest_references'], 'native_primary_prediction_id': x['native_primary_prediction_id'], 'native_original_anchor_index': x['native_original_anchor_index']} for x in manifest['unmatched_ranked_by_confidence']],
        'native_final_numbering_differences': manifest['prediction_identity_mappings'],
        'provenance': manifest['provenance'],
        'generator_source_sha256': manifest['generator_source_sha256'],
        'current_cases': {
            'filename': manifest_path.name,
            'bytes': len(packed),
            'sha256': hashlib.sha256(packed).hexdigest(),
        },
        'verification': manifest['verification'],
    }
    (output / 'case-summary.json').write_bytes(encoded(summary))
    return summary


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r71-results', type=Path, required=True, help='Extracted frozen R71 result archive')
    parser.add_argument('--r69-evidence', type=Path, default=root / 'docs/thesis/evidence/current-proposals-r69')
    parser.add_argument('--images', type=Path, required=True, help='Directory containing the 20 original PNG photographs')
    parser.add_argument('--output', type=Path, default=root / 'docs/thesis/evidence/targeted-crop-r72')
    args = parser.parse_args()
    summary = write_manifest(args.r71_results, args.r69_evidence, args.images, args.output)
    print(json.dumps({'counts': summary['counts'], 'current_cases': summary['current_cases']}, indent=2))
if __name__ == '__main__':
    main()
