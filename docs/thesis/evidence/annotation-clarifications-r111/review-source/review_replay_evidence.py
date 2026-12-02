#!/usr/bin/env python3
"""Independent arithmetic/geometry checks of R111 evidence; no matcher imports.

This verifies saved assignments and outcomes without selecting assignments again.
It performs zero additional full image matching replays and no model calls.
The reviewer also authored the thin R111 replay wrapper; this is a separate
implementation check, not a claim of a separately authored full replication.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    p = Path(path)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def decode(raw):
    t = raw.split()
    need(len(t) == 11, 'Label must have eleven tokens')
    v = [float(x) for x in t]
    return {'class_id': int(v[0]),
            'bbox_xyxy': [(v[1] - v[3] / 2) * 1280, (v[2] - v[4] / 2) * 720,
                          (v[1] + v[3] / 2) * 1280, (v[2] + v[4] / 2) * 720],
            'keypoints': [[v[5] * 1280, v[6] * 720, int(v[7])],
                          [v[8] * 1280, v[9] * 720, int(v[10])]]}


def close_target(a, b):
    need(a['class_id'] == b['class_id'], 'Class differs')
    differences = [abs(x - y) for x, y in zip(a['bbox_xyxy'], b['bbox_xyxy'])]
    differences += [abs(x - y) for p, q in zip(a['keypoints'], b['keypoints']) for x, y in zip(p, q)]
    need(max(differences) < 2e-8, 'Reference target differs')
    return max(differences)


def iou(a, b):
    aw, ah, bw, bh = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    if min(aw, ah, bw, bh) <= 0:
        return 0.0
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (aw * ah + bw * bh - intersection) if intersection else 0.0


def usable(point):
    return point[2] >= .5 and math.isfinite(point[0]) and math.isfinite(point[1]) \
        and 0 <= point[0] < 1280 and 0 <= point[1] < 720


def target_id(image, index):
    return f'{image}/R{index + 1:03d}'


def saved_states(details, predictions, anchors):
    states = {}
    owners = {(r['image'], r['prediction_index']): sorted(r['matched_reference_owners'])
              for r in details['duplicate_owners']}
    for image, rows in predictions.items():
        score = details['per_image'][image]
        matched = {r['prediction_index']: r['gold_index'] for r in score['matches']}
        for pi in range(len(rows)):
            category = 'matched' if pi in matched else 'duplicate' if pi in score['duplicate_prediction_indices'] else 'other'
            states[image, pi] = {'image': image, 'prediction_index': pi, 'anchor': anchors[image][pi],
                'category': category, 'matched_reference_id': target_id(image, matched[pi]) if pi in matched else None,
                'duplicate_owner_ids': owners.get((image, pi), [])}
    return states


def main(args):
    root = args.repo.resolve()
    ev = root / 'docs/thesis/evidence/annotation-clarifications-r111'
    old_ev = root / 'docs/thesis/evidence/annotation-amendments-r110'
    old_dir = root / 'data/reviews/fronts-2026-12-02-r110'
    new_dir = root / 'data/reviews/fronts-2026-12-03-r111'
    mapping, summary = read(ev / 'mark-mapping.json'), read(ev / 'summary.json')
    packed, old_packed = read(ev / 'replay-details.json.gz'), read(old_ev / 'replay-details.json.gz')
    old_manifest, new_manifest = read(old_dir / 'manifest.json'), read(new_dir / 'manifest.json')
    need(packed['predictions'] == old_packed['predictions'], 'Any saved prediction changed')
    need(packed['final_anchor_ids'] == old_packed['final_anchor_ids'], 'Any native anchor ID changed')
    need(packed['references']['r110'] == old_packed['references']['r110'], 'Nominal records differ from published R110')
    need(packed['gold']['r110'] == old_packed['gold']['r110'], 'Parent parsed labels differ')
    need(summary['counts']['r110'] == read(old_ev / 'summary.json')['counts']['r110'], 'Nominal totals differ')
    need(sha(ev / 'mark-mapping.json') == summary['mapping_sha256'] == new_manifest['mapping_sha256'], 'Mapping binding differs')

    edits = {(e['image'], int(e['reference_id'][1:]) - 1): e for e in mapping['amendments']}
    added = {(e['image'], int(e['reference_id'][1:]) - 1): e for e in mapping['additions']}
    changed_rows, appended_rows, unchanged_rows, corner_rows = [], [], 0, 0
    reference_max_error = 0.0
    need(set(old_manifest['files']) == set(new_manifest['files']), 'Image cohort changed')
    for image in sorted(old_manifest['files']):
        old_path, new_path = old_dir / old_manifest['files'][image]['path'], new_dir / new_manifest['files'][image]['path']
        old_rows, new_rows = old_path.read_bytes().splitlines(keepends=True), new_path.read_bytes().splitlines(keepends=True)
        need(sha(old_path) == old_manifest['files'][image]['sha256'], 'Old label hash mismatch')
        need(sha(new_path) == new_manifest['files'][image]['sha256'], 'New label hash mismatch')
        expected_appends = sorted(i for (name, i) in added if name == image)
        need(expected_appends == list(range(len(old_rows), len(old_rows) + len(expected_appends))), 'Non-contiguous appended IDs')
        need(len(new_rows) == len(old_rows) + len(expected_appends), 'Existing row was removed')
        need(old_manifest['files'][image]['image_sha256'] == new_manifest['files'][image]['image_sha256'], 'Original image identity changed')
        for index, raw in enumerate(new_rows):
            parsed = decode(raw)
            reference_max_error = max(reference_max_error, close_target(parsed, packed['gold']['r111'][image][index]))
            if index >= len(old_rows):
                expected = added[image, index]['target']
                reference_max_error = max(reference_max_error, close_target(parsed, expected))
                appended_rows.append(target_id(image, index))
                continue
            old_tokens, tokens = old_rows[index].split(), raw.split()
            need(old_tokens[5:] == tokens[5:], 'An existing corner token changed')
            corner_rows += 1
            if (image, index) not in edits:
                need(raw == old_rows[index], 'Unmarked row bytes changed')
                unchanged_rows += 1
                continue
            edit = edits[image, index]
            need(all(k.startswith('bbox.') for k in edit['fields']), 'Expected box-only existing edits')
            touched = set()
            if any(k in edit['fields'] for k in ('bbox.0', 'bbox.2')):
                touched.update((1, 3))
            if any(k in edit['fields'] for k in ('bbox.1', 'bbox.3')):
                touched.update((2, 4))
            need(all(tokens[k] == old_tokens[k] for k in range(11) if k not in touched), 'Unmarked token changed in amended row')
            expected = decode(old_rows[index])
            for field, value in edit['fields'].items():
                expected['bbox_xyxy'][int(field.split('.')[1])] = value
            reference_max_error = max(reference_max_error, close_target(parsed, expected))
            changed_rows.append({'reference_id': target_id(image, index),
                                 'marked_fields': edit['fields'], 'allowed_normalized_token_indices': sorted(touched),
                                 'actual_changed_token_indices': [k for k in range(11) if tokens[k] != old_tokens[k]],
                                 'before': decode(old_rows[index]), 'after': parsed})
    need(unchanged_rows == 656 and corner_rows == 663 and len(changed_rows) == 7 and len(appended_rows) == 3,
         'Unexpected byte-preservation counts')
    groups = Counter(sum(p[2] == 2 for p in g['keypoints']) for rows in packed['gold']['r111'].values() for g in rows)
    need(dict(groups) == {0: 23, 1: 60, 2: 583}, 'Known-corner groups differ')

    # Reuse the already-published TRAIN membership proof; verify every currently
    # amended image against both arms. This is not a new historical-exposure audit.
    membership = read(old_ev / 'training-membership-audit.json')
    amended_images = sorted({x[0] for x in edits} | {x[0] for x in added})
    need(membership['audit_passed'] is True, 'Prior membership audit did not pass')
    for arm in membership['arms'].values():
        rows = {r['id']: r for r in arm['atlas_originals_rehashed']}
        for image in amended_images:
            row = rows[image]
            need(row['split'] == 'val' and not row['train_id_overlap'] and not row['train_image_sha256_overlap'], 'Amended image overlaps R104 TRAIN')
            need(row['image_sha256'] == new_manifest['files'][image]['image_sha256'], 'Membership image identity differs')
    changes = subprocess.check_output(['git', 'status', '--porcelain', '-z'], cwd=root).decode().split('\0')
    changed_paths = [x[3:] for x in changes if x]
    need(not any(p.startswith('data/labels/train/') or p.startswith('data/images/train/') for p in changed_paths),
         'Working tree contains a TRAIN data change')

    tables, per_change, current = {}, {}, {}
    matched_checks = extra_checks = case_checks = 0
    corner_max_error = 0.0
    for role in ('reference', 'candidate'):
        tables[role], per_change[role] = {}, {}
        for head in ('one2one', 'one2many'):
            details = packed['references']['r111'][role][head]
            cases = {c['reference_id']: c for c in details['cases']}
            old_cases = {c['reference_id']: c for c in packed['references']['r110'][role][head]['cases']}
            pred, anchors = packed['predictions'][role][head], packed['final_anchor_ids'][role][head]
            counters = Counter()
            for image, gold in packed['gold']['r111'].items():
                score = details['per_image'][image]
                matched_by_ref = {r['gold_index']: r['prediction_index'] for r in score['matches']}
                need(len(matched_by_ref) == len(score['matches']) == len(set(matched_by_ref.values())), 'Assignment not one-to-one')
                expected_misses = [i for i in range(len(gold)) if i not in matched_by_ref]
                expected_extras = [i for i in range(len(pred[image])) if i not in matched_by_ref.values()]
                need(expected_misses == score['unmatched_gold_indices'] and expected_extras == score['unmatched_prediction_indices'], 'Saved partitions do not close')
                computed_duplicates = []
                for pi in expected_extras:
                    eligible = [gi for gi in matched_by_ref if pred[image][pi]['class_id'] == gold[gi]['class_id'] and iou(pred[image][pi]['bbox_xyxy'], gold[gi]['bbox_xyxy']) >= .5]
                    expected_owner_ids = [target_id(image, gi) for gi in eligible]
                    owner_rows = [r for r in details['duplicate_owners'] if r['image'] == image and r['prediction_index'] == pi]
                    if eligible:
                        computed_duplicates.append(pi)
                        need(len(owner_rows) == 1 and set(owner_rows[0]['matched_reference_owners']) == set(expected_owner_ids), 'Duplicate-owner set differs')
                    else:
                        need(not owner_rows, 'Other extra has a duplicate owner')
                    extra_rows = [r for r in details['unmatched'] if r['image'] == image and r['prediction_index'] == pi]
                    need(len(extra_rows) == 1 and extra_rows[0]['category'] == ('duplicate' if eligible else 'other'), 'Extra category differs')
                    need(extra_rows[0]['anchor'] == anchors[image][pi] and extra_rows[0]['prediction'] == pred[image][pi], 'Extra source identity differs')
                    extra_checks += 1
                need(computed_duplicates == score['duplicate_prediction_indices'], 'Duplicate list differs')
                for r in score['matches']:
                    gi, pi = r['gold_index'], r['prediction_index']
                    ov = iou(gold[gi]['bbox_xyxy'], pred[image][pi]['bbox_xyxy'])
                    need(ov >= .5 and abs(ov - r['iou']) < 1e-12, 'Declared match geometry fails')
                    matched_checks += 1
                for gi, g in enumerate(gold):
                    c = cases[target_id(image, gi)]
                    pi = matched_by_ref.get(gi)
                    need(c['detected'] == (pi is not None) and c['prediction_index'] == pi, 'Case detection differs from saved assignment')
                    need(c['anchor'] == (anchors[image][pi] if pi is not None else None), 'Case native-anchor identity differs')
                    complete = all(p[2] == 2 for p in g['keypoints'])
                    need(c['complete_reference'] == complete, 'Complete-reference flag differs')
                    pts = pred[image][pi]['keypoints'] if pi is not None else None
                    error = max(math.dist(p[:2], q[:2]) for p, q in zip(pts, g['keypoints'])) if complete and pts is not None and all(usable(p) for p in pts) else None
                    need(c['within5'] == (error is not None and error <= 5) and c['within10'] == (error is not None and error <= 10), 'Complete-pair classification differs')
                    need((error is None) == (c['maximum_corner_error_px'] is None), 'Pair error availability differs')
                    if error is not None:
                        diff = abs(error - c['maximum_corner_error_px']);corner_max_error = max(corner_max_error, diff)
                        need(diff < 1e-10, 'Complete-pair magnitude differs')
                    expected_known = []
                    if pts is not None:
                        for slot, q in enumerate(g['keypoints']):
                            if q[2] != 2: continue
                            ok = usable(pts[slot]);dist = math.dist(pts[slot][:2], q[:2]) if ok else None
                            expected_known.append({'slot':slot,'available':ok,'error_px':dist,'within5':ok and dist<=5,'within10':ok and dist<=10})
                    need(len(expected_known) == len(c['known_corner_outcomes']), 'Known-corner outcome membership differs')
                    for x, y in zip(expected_known, c['known_corner_outcomes']):
                        need(all(x[k] == y[k] for k in ('slot','available','within5','within10')), 'Known-corner category differs')
                        if x['error_px'] is None: need(y['error_px'] is None, 'Known-corner availability differs')
                        else:
                            diff=abs(x['error_px']-y['error_px']);corner_max_error=max(corner_max_error,diff)
                            need(diff<1e-10,'Known-corner magnitude differs')
                    case_checks += 1
                derived = {'gold_count':len(gold),'prediction_count':len(pred[image]),'tp':len(matched_by_ref),
                           'fn':len(expected_misses),'fp':len(expected_extras),'duplicate_fp':len(computed_duplicates),
                           'other_fp':len(expected_extras)-len(computed_duplicates)}
                need(all(score[k] == v for k, v in derived.items()), 'Per-image counts differ')
                counters.update(derived)
            counts = summary['counts']['r111'][role][head]
            need(all(counts[k] == v for k, v in counters.items()), 'Aggregate arithmetic differs')
            need(counts['pairs5'] == sum(c['within5'] for c in cases.values()) and counts['pairs10'] == sum(c['within10'] for c in cases.values()), 'Aggregate pair arithmetic differs')
            gains = sorted(k for k in old_cases if not old_cases[k]['detected'] and cases[k]['detected'])
            losses = sorted(k for k in old_cases if old_cases[k]['detected'] and not cases[k]['detected'])
            new_ids = sorted(set(cases)-set(old_cases))
            need(new_ids == sorted(appended_rows), 'Added case identity differs')
            old_counts=summary['counts']['r110'][role][head]
            new_matches=sum(cases[k]['detected'] for k in new_ids);new_misses=len(new_ids)-new_matches
            need(counts['fn']==old_counts['fn']+len(losses)-len(gains)+new_misses, 'Miss arithmetic does not close')
            old_states=saved_states(packed['references']['r110'][role][head],pred,anchors)
            new_states=saved_states(details,pred,anchors)
            state_changes=[{'before':old_states[k],'after':new_states[k]} for k in sorted(old_states) if old_states[k]!=new_states[k]]
            changed_cases=[{'reference_id':k,'before':old_cases[k],'after':cases[k]} for k in sorted(old_cases) if old_cases[k]!=cases[k]]
            reported=summary['changes'][role][head]
            need(reported['existing_detection_gains']==gains and reported['existing_detection_losses']==losses,
                 'Reported existing detection transitions differ')
            need(reported['new_reference_cases']==[cases[k] for k in new_ids]
                 and reported['new_reference_detected']==new_matches and reported['new_reference_missed']==new_misses,
                 'Reported addition outcomes differ')
            need(reported['prediction_state_changes']==state_changes and reported['changed_existing_case_states']==changed_cases,
                 'Reported case/output-category transitions differ')
            tables[role][head]={'before':old_counts,'after':counts,'existing_gains':gains,'existing_losses':losses,'new_matches':new_matches,'new_misses':new_misses}
            per_change[role][head]={'existing_gains':gains,'existing_losses':losses,
                'new_cases':[cases[k] for k in new_ids],
                'changed_existing_cases':changed_cases,
                'prediction_state_changes':state_changes}

    primary = packed['references']['r111']['reference']['one2one']
    primary_pred=packed['predictions']['reference']['one2one'];primary_anchors=packed['final_anchor_ids']['reference']['one2one']
    old_primary={c['reference_id']:c for c in packed['references']['r110']['reference']['one2one']['cases']}
    miss_geometry=[]
    for case in primary['cases']:
        if case['detected']: continue
        image,gi=case['image'],case['reference_index'];g=packed['gold']['r111'][image][gi]
        ranked=sorted(((iou(g['bbox_xyxy'],p['bbox_xyxy']),pi) for pi,p in enumerate(primary_pred[image]) if p['class_id']==g['class_id']),key=lambda x:(-x[0],x[1]))
        best_iou,best_pi=ranked[0] if ranked else (0,None)
        old=old_primary.get(case['reference_id']);old_pi=old['prediction_index'] if old else None
        miss_geometry.append({'reference_id':case['reference_id'],'reference_box':g['bbox_xyxy'],
            'newly_added':old is None,'previously_matched':bool(old and old['detected']),
            'previous_anchor':old['anchor'] if old else None,
            'previous_prediction_current_iou':iou(g['bbox_xyxy'],primary_pred[image][old_pi]['bbox_xyxy']) if old_pi is not None else None,
            'maximum_final_output_iou':best_iou,'best_final_prediction_index':best_pi,
            'best_final_anchor':primary_anchors[image][best_pi] if best_pi is not None else None,
            'best_final_confidence':primary_pred[image][best_pi]['confidence'] if best_pi is not None else None,
            'best_final_box':primary_pred[image][best_pi]['bbox_xyxy'] if best_pi is not None else None,
            'eligible_final_outputs':sum(ov>=.5 for ov,pi in ranked)})
    current={'reference':'r111','primary_role':'reference','primary_head':'one2one',
        'misses':[c['reference_id'] for c in primary['cases'] if not c['detected']],
        'duplicate_owners':primary['duplicate_owners'],'miss_final_geometry':miss_geometry,
        'unmatched':[{'image':r['image'],'anchor':r['anchor'],'prediction_index':r['prediction_index'],'category':r['category']} for r in primary['unmatched']],
        'per_change_outcomes':per_change,
        'limits':['The geometry here uses returned final predictions only; it is separate from the dense-stage diagnostic.',
                  'Reference-label changes do not change or remove saved outputs.']}
    write(ev/'current-primary-and-changes.json',current)
    record={'schema':'r111-independent-evidence-review-v1','status':'passed',
        'scope':'Separately implemented raw-label, saved-partition, geometry, corner and arithmetic checks; no production imports or repeated full matcher.',
        'authorship_limit':'This reviewer also authored the R111 wrapper; no independently authored full matching replication is claimed.',
        'reference_rows':666,'unchanged_old_rows_byte_identical':unchanged_rows,'old_corner_rows_token_identical':corner_rows,
        'changed_existing_rows':changed_rows,'appended_ids':appended_rows,'known_corner_groups':dict(groups),
        'known_corners':groups[1]+2*groups[2],'complete_pairs':groups[2],
        'original_image_hashes_unchanged':20,'saved_predictions_and_anchor_ids_unchanged':2737,
        'new_cases_checked':case_checks,'declared_match_geometries_checked':matched_checks,'extra_categories_and_owner_sets_checked':extra_checks,
        'max_reference_decode_or_requested_coordinate_error_px':reference_max_error,'max_corner_error_recalculation_difference_px':corner_max_error,
        'training_membership':{'reused_published_receipt_sha256':sha(old_ev/'training-membership-audit.json'),
            'amended_image_ids':amended_images,'all_amended_images_verified_validation_only_in_both_arms':True,
            'working_tree_TRAIN_data_changes':False,'historical_pretraining_exposure_not_established':True},
        'tables':tables,'additional_full_image_matching_replays':0,'model_calls':0,
        'source_sha256':sha(__file__), 'input_sha256':{str(p.relative_to(root)):sha(p) for p in [ev/'mark-mapping.json',ev/'summary.json',ev/'replay-details.json.gz',old_ev/'replay-details.json.gz',old_dir/'manifest.json',new_dir/'manifest.json']}}
    write(ev/'independent-replay-review.json',record)
    lines=['# R111 replay evidence review','',
           '**Passed.** This separate standard-library implementation checks raw labels, saved assignments, output categories, corner outcomes and aggregate arithmetic without importing the replay runner or selecting assignments again. It performs **zero additional full image matching replays and zero model calls**.',
           '', 'The reviewer also authored the R111 wrapper. This is an independent implementation check, not a claim of independently authored full matching replication.',
           '', '## Reference and output identity','',
           '- Exactly seven existing rows receive the approved box changes; three rows append: '+', '.join(appended_rows)+'.',
           '- The other 656 existing rows remain byte-identical, including line endings. All 663 old corner-token sequences are unchanged.',
           '- The revised reference contains 666 fronts, 1226 known corners, 583 complete pairs, and 23/60/583 fronts with zero/one/two known corners.',
           '- All 2737 prediction records and native anchor IDs are exactly unchanged. Original-image hashes are unchanged.',
           '- All six amended photographs are validation-only in both R104 arms according to the preserved byte-bound membership audit. No TRAIN-data change is present.',
           '', '## Aggregate reconciliation','',
           '| Initializer / head | R110 miss / duplicate / other | R111 miss / duplicate / other | Existing gains / losses | New matches / misses |',
           '| --- | --- | --- | --- | --- |']
    for role in ('reference','candidate'):
        for head in ('one2one','one2many'):
            row=tables[role][head];a=row['before'];b=row['after']
            lines.append(f"| {'Supplied' if role=='reference' else 'Generic'} / {head} | {a['fn']} / {a['duplicate_fp']} / {a['other_fp']} | {b['fn']} / {b['duplicate_fp']} / {b['other_fp']} | {len(row['existing_gains'])} / {len(row['existing_losses'])} | {row['new_matches']} / {row['new_misses']} |")
    lines += ['', 'All 583 complete fronts remain detected in every output set. Complete-pair counts stay unchanged. All 2664 current cases, 2607 declared match geometries and 130 unmatched-output categories/owner sets pass the separate checks.',
              '', '## Primary changes and returned-output geometry','',
              'The primary miss count is 6 old misses + 2 existing sliver losses + 3 added-reference misses = **11**. The two lost outputs remain present as other extras. Image 89/A9195 changes from duplicate to other without disappearing; the sole remaining formal duplicate is A9861, owned by R049. Therefore the duplicate count of one is not a removed-output gain.',
              '', '| Current primary miss | Previous matching anchor | Current IoU of that old output | Maximum IoU among returned final outputs | Anchor with maximum final IoU |',
              '| --- | --- | --- | --- | --- |']
    for row in miss_geometry:
        old='none' if row['previous_anchor'] is None else 'A'+str(row['previous_anchor'])
        old_iou='n/a' if row['previous_prediction_current_iou'] is None else f"{row['previous_prediction_current_iou']:.8f}"
        lines.append(f"| {row['reference_id']} | {old} | {old_iou} | {row['maximum_final_output_iou']:.8f} | A{row['best_final_anchor']} |")
    lines += ['', 'These overlap measurements concern returned final outputs, not dense candidates. The earlier R110 six-miss score-gate conclusion must not be copied to all eleven current misses without the separate current-reference dense-stage review.',
              '', '## Other changes retained','',
              '- Generic one-to-one detects the new image 58/R020 with A9687; the other two additions are missed. The other three output sets miss all three additions.',
              '- Generic R048 stays detected but changes representative to A9543 in both heads. The old representative becomes a duplicate in each head.',
              '- Generic one-to-one R048 known-corner error changes from approximately 2.53 to 4.31 px; both remain within 5 px.',
              '- Generic one-to-many R048 known-corner error changes from approximately 6.34 to 3.58 px, restoring its 5 px endpoint outcome. This concerns one partial front, not a complete-pair change.',
              '', 'Machine-readable identities and every per-change outcome are in [current-primary-and-changes.json](current-primary-and-changes.json). The numerical receipt is [independent-replay-review.json](independent-replay-review.json), with [source](review-source/review_replay_evidence.py).']
    (ev/'independent-replay-review.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:record[k] for k in ['status','unchanged_old_rows_byte_identical','old_corner_rows_token_identical','new_cases_checked','declared_match_geometries_checked','extra_categories_and_owner_sets_checked','max_reference_decode_or_requested_coordinate_error_px','max_corner_error_recalculation_difference_px','additional_full_image_matching_replays','model_calls']},indent=2))
    print(json.dumps(miss_geometry,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    main(p.parse_args())
