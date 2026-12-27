#!/usr/bin/env python3
"""Rebuild the frozen R138 review working copies, without assigning a TRAIN split."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from verify_pose_candidate import check_geometry

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'docs/thesis/evidence/real-review-r138'
QUEUE = ROOT / 'docs/thesis/evidence/research-direction-r137/review-queue.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(objects):
    groups = {str(i): 0 for i in range(3)}
    for obj in objects:
        groups[str(sum(p[2] == 2 for p in obj['keypoints']))] += 1
    return {'rows': len(objects), 'known_corner_groups': groups,
            'known_corners': groups['1'] + 2 * groups['2']}


def apply(line, change):
    tokens = line.split()
    require(set(change) <= {'bbox_xyxy', 'left', 'right'}, 'Unknown change field')
    if 'bbox_xyxy' in change:
        x1, y1, x2, y2 = change['bbox_xyxy']
        require(0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720, 'Invalid pixel box')
        tokens[1:5] = [f'{v:.10f}' for v in ((x1+x2)/2560, (y1+y2)/1440,
                                                    (x2-x1)/1280, (y2-y1)/720)]
    for name, start in [('left', 5), ('right', 8)]:
        if name in change:
            x, y, visible = change[name]
            require(visible in (0, 2), 'Invalid visibility')
            require(visible != 0 or (x == 0 and y == 0), 'Unknown corner must be canonical')
            tokens[start:start+3] = ['0', '0', '0'] if visible == 0 else [f'{x/1280:.10f}', f'{y/720:.10f}', '2']
    return line if not change else ' '.join(tokens)


def build(originals, decisions_path=REVIEW / 'decisions.json', output=REVIEW):
    queue_raw = QUEUE.read_bytes()
    queue = json.loads(queue_raw)
    decision_raw = decisions_path.read_bytes()
    decisions = json.loads(decision_raw)
    require(decisions['selection_sha256'] == sha(queue_raw), 'Selection binding differs')
    selected = queue['selected']
    by_id = {p['image_id']: p for p in decisions['images']}
    require(len(by_id) == len(decisions['images']) == 6 and
            set(by_id) == {p['image_id'] for p in selected}, 'Expected all six selected photographs')
    (output / 'source-labels').mkdir(parents=True, exist_ok=True)
    (output / 'candidate-labels').mkdir(exist_ok=True)
    records = []
    for source in selected:
        ident = source['image_id']
        decision = by_id[ident]
        original = (originals / f'{ident}.jpg').read_bytes()
        raw = (originals / f'{ident}.txt').read_bytes()
        require(sha(original) == source['image_sha256'] and sha(raw) == source['source_label_sha256'],
                f'Source hash differs: {ident}')
        before_lines = raw.decode().splitlines()
        before = parse_pose_labels(raw.decode(), 1280, 720, ident+':source')
        check_geometry(before, 1280, 720, ident+':source')
        rows = sorted(decision['rows'], key=lambda r: r['source_row'])
        require([r['source_row'] for r in rows] == list(range(1, len(before)+1)), f'Row coverage: {ident}')
        require(decision['reviewed_all_source_rows'] is True and not decision['additions'],
                f'Incomplete review or unsupported addition: {ident}')
        after_lines, ledger_rows = [], []
        for row, line in zip(rows, before_lines):
            action = row['decision']
            require(action in ('retain', 'amend', 'hold', 'remove'), f'Invalid decision: {ident}')
            change = row.get('changes', {})
            require(action != 'remove' or not change, 'Removed row has coordinate changes')
            require(action != 'retain' or not change, 'Retained row has coordinate changes')
            changed = None if action == 'remove' else apply(line, change)
            if changed is not None:
                after_lines.append(changed)
            ledger_rows.append({**row, 'before_line': line, 'after_line': changed,
                                'output_row': len(after_lines) if changed is not None else None})
        after_raw = ('\n'.join(after_lines)+'\n').encode()
        after = parse_pose_labels(after_raw.decode(), 1280, 720, ident+':working')
        check_geometry(after, 1280, 720, ident+':working')
        for obj in after:
            require(all(p[2] != 0 or p[:2] == [0.0, 0.0] for p in obj['keypoints']), f'Unknown slot: {ident}')
        held = decision['whole_photo_status'] == 'hold'
        require(decision['whole_photo_status'] in ('hold', 'complete_candidate') and
                held == bool(decision['whole_photo_holds']) and
                (held or all(not r.get('holds') for r in rows)), f'Inconsistent photo status: {ident}')
        changed_rows = [r['source_row'] for r in ledger_rows
                        if r['after_line'] is not None and r['before_line'] != r['after_line']]
        records.append({'image_id': ident, 'image_sha256': sha(original), 'source_label_sha256': sha(raw),
                        'candidate_label_sha256': sha(after_raw), 'source_rows': len(before),
                        'candidate_rows': len(after), 'whole_photo_status': decision['whole_photo_status'],
                        'annotation_complete': not held, 'training_admission': False,
                        'review_type': 'assistant_original_pixel_review_with_independent_spot_checks',
                        'human_adjudication': False, 'source_counts': counts(before),
                        'candidate_counts': counts(after), 'changed_retained_rows': changed_rows,
                        'removed_source_rows': [r['source_row'] for r in rows if r['decision'] == 'remove'],
                        'whole_photo_omission_review': decision['whole_photo_omission_review'],
                        'holds': decision['whole_photo_holds'], 'rows': ledger_rows})
        (output / 'source-labels' / f'{ident}.txt').write_bytes(raw)
        (output / 'candidate-labels' / f'{ident}.txt').write_bytes(after_raw)
    ledger = {'schema': 'real-front-review-r138-v1', 'date': '2026-12-27', 'timezone': 'Asia/Hong_Kong',
              'source_repository': 'an94-doll/embedding_vision', 'source_commit': queue['upstream_commit'],
              'selection_sha256': sha(queue_raw), 'decisions_sha256': sha(decision_raw),
              'scope': 'All six fixed R137 originals and every source row; working proposals, no TRAIN admission.',
              'model_forwards': 0, 'optimizer_updates': 0, 'images': records}
    complete = [r for r in records if r['annotation_complete']]
    summary = {'schema': 'real-front-review-r138-summary-v1',
               'source_rows': sum(r['source_rows'] for r in records),
               'candidate_rows_including_holds': sum(r['candidate_rows'] for r in records),
               'changed_retained_rows': sum(len(r['changed_retained_rows']) for r in records),
               'removed_rows': sum(len(r['removed_source_rows']) for r in records),
               'source_known_corners': sum(r['source_counts']['known_corners'] for r in records),
               'candidate_known_corners_including_holds': sum(r['candidate_counts']['known_corners'] for r in records),
               'complete_candidate_ids': [r['image_id'] for r in complete],
               'complete_candidate_rows': sum(r['candidate_rows'] for r in complete),
               'complete_candidate_corner_groups': {str(i): sum(r['candidate_counts']['known_corner_groups'][str(i)]
                                                               for r in complete) for i in range(3)},
               'held_photo_ids': [r['image_id'] for r in records if not r['annotation_complete']],
               'training_admitted_images': 0, 'native_training_executed': False}
    for name, data in [('review-ledger.json', ledger), ('summary.json', summary)]:
        (output / name).write_text(json.dumps(data, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--originals', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=REVIEW)
    args = parser.parse_args()
    print(json.dumps(build(args.originals, output=args.output), indent=2))
