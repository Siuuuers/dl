#!/usr/bin/env python3
"""Independently check the adopted R73 label change and frozen raw-pool stage.

Imports no repository or case-replay code. No model inference or label edits.
"""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import io
import json
import zipfile

import numpy as np

ROOT = Path('/workspace/scratch/be67d3adbd23')
REPO = ROOT / 'dl'
E = REPO / 'docs/thesis/evidence'
INPUTS = {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload(path):
    value = path.read_bytes()
    INPUTS[str(path)] = {'bytes': len(value), 'sha256': sha(value)}
    return value


def read(path):
    raw = payload(path)
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def parse(text):
    boxes, corners, classes = [], [], []
    for line in text.splitlines():
        row = list(map(float, line.split()))
        assert len(row) == 11
        cl, cx, cy, w, h = row[:5]
        boxes.append([(cx-w/2)*1280, (cy-h/2)*720, (cx+w/2)*1280, (cy+h/2)*720])
        corners.append([row[5:8], row[8:11]])
        classes.append(int(cl))
    return np.array(boxes).reshape(-1, 4), corners, classes


def overlaps(boxes, target):
    wh = np.maximum(0., np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]))
    intersection = wh[:, 0] * wh[:, 1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    ta = (target[2] - target[0]) * (target[3] - target[1])
    return intersection / (areas + ta - intersection)


def maximum_matches(adjacency):
    owner = {}
    def visit(target, seen):
        for candidate in adjacency[target]:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate not in owner or visit(owner[candidate], seen):
                owner[candidate] = target
                return True
        return False
    return sum(visit(target, set()) for target in range(len(adjacency)))


def native_boxes(raw, view):
    xywh = raw[0, :4].T
    boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:]/2,
                            xywh[:, :2] + xywh[:, 2:]/2), axis=1)
    boxes[:, [1, 3]] -= np.float32(8)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
    boxes = boxes.astype(np.float64)
    if view == 'reflected':
        boxes[:, [0, 2]] = 1280 - boxes[:, [2, 0]]
    return boxes


def main():
    parent = REPO / 'data/reviews/fronts-2026-11-28-r67'
    adopted = REPO / 'data/reviews/fronts-2026-11-29-r73'
    manifest = read(adopted / 'manifest.json')
    amendment = read(adopted / 'amendment.json')
    assert sha(payload(parent / 'manifest.json')) == manifest['parent_manifest_sha256']
    old_files = {p.name: p for p in (parent / 'labels').glob('*.txt')}
    new_files = {p.name: p for p in (adopted / 'labels').glob('*.txt')}
    assert set(old_files) == set(new_files) and len(new_files) == 20
    changes, targets, known = [], {}, Counter()
    for filename in sorted(new_files):
        old_bytes, new_bytes = payload(old_files[filename]), payload(new_files[filename])
        record = manifest['files'][Path(filename).stem]
        assert record['sha256'] == sha(new_bytes) and record['parent_sha256'] == sha(old_bytes)
        assert record['bytes'] == len(new_bytes)
        before, after = old_bytes.decode().splitlines(), new_bytes.decode().splitlines()
        assert len(before) == len(after) == record['rows']
        changed_rows = []
        for row, (a, b) in enumerate(zip(before, after), 1):
            if a != b:
                aa, bb = a.split(), b.split()
                changed_rows.append(row)
                indices = [i for i, (av, bv) in enumerate(zip(aa, bb)) if av != bv]
                changes.append({'image': Path(filename).stem, 'row_one_based': row,
                                'zero_based_changed_tokens': indices, 'before': a, 'after': b})
                assert aa[5:] == bb[5:]
        assert changed_rows == record['changed_rows']
        boxes, points, classes = parse(new_bytes.decode())
        targets[Path(filename).stem] = (boxes, classes)
        known.update(sum(int(point[2] == 2) for point in pair) for pair in points)
    assert len(changes) == 1
    assert changes[0]['image'] == 'new_000090' and changes[0]['row_one_based'] == 39
    assert changes[0]['zero_based_changed_tokens'] == [1, 3]
    assert changes[0]['before'] == amendment['before_line']
    assert changes[0]['after'] == amendment['after_line']
    assert sha(changes[0]['before'].encode()) == amendment['before_line_sha256']
    assert sha(changes[0]['after'].encode()) == amendment['after_line_sha256']
    old_box = parse(changes[0]['before'])[0][0]
    new_box = parse(changes[0]['after'])[0][0]
    assert np.allclose(old_box, [569, 449, 620, 470], atol=1e-8, rtol=0)
    assert np.allclose(new_box, [569, 449, 615, 470], atol=1e-8, rtol=0)
    assert np.array_equal(old_box[[0, 1, 3]], new_box[[0, 1, 3]])
    assert known == {0: 18, 1: 57, 2: 583}
    assert sum(len(v[0]) for v in targets.values()) == 658

    base = E / 'current-proposals-r69'
    traces = read(base / 'traces.json.gz')
    summary = read(base / 'summary.json')
    old_stages = read(base / 'target-stages.json.gz')
    predictions = read(base / 'predictions.json.gz')['fresh_cpu']
    archive = ROOT / 'r69-notebook-run/work/current-proposals/decoded-proposals.npz'
    archive_bytes = payload(archive)
    assert sha(archive_bytes) == summary['decoded_archive']['sha256']
    cases, counts, coverage, matching, stage_changes = [], Counter(), Counter(), Counter(), []
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as z:
        for image in sorted(targets):
            trace = traces['original'][image]
            member = z.read(trace['decoded_member'])
            assert sha(member) == trace['decoded_member_sha256']
            raw = np.load(io.BytesIO(member), allow_pickle=False)
            assert raw.dtype == np.float32 and list(raw.shape) == trace['decoded_shape']
            assert sha(raw.tobytes()) == trace['decoded_tensor_sha256']
            boxes = native_boxes(raw, 'original')
            confident = set(np.flatnonzero(raw[0, 4] > .25).tolist())
            native = set(trace['native_anchor_indices'])
            postclip = set(trace['postclip_anchor_indices'])
            adjacency = {key: [] for key in ['decoded', 'above_confidence', 'native', 'postclip']}
            for gi, target in enumerate(targets[image][0]):
                ious = overlaps(boxes, target)
                eligible = set(np.flatnonzero(ious >= .5).tolist())
                stages = {'decoded': eligible, 'above_confidence': eligible & confident,
                          'native': eligible & native, 'postclip': eligible & postclip}
                for key, value in stages.items():
                    coverage[key] += bool(value)
                    adjacency[key].append(sorted(value))
                first = ('no_iou_eligible_decoded_box' if not stages['decoded'] else
                         'confidence_gate' if not stages['above_confidence'] else
                         'native_nms' if not stages['native'] else
                         'postclip_suppression' if not stages['postclip'] else 'matched')
                counts[first] += 1
                old = next(r for r in old_stages if r['reference'] == 'r67' and
                           r['image'] == image and r['reference_index'] == gi and r['view'] == 'original')
                if first != old['stage']:
                    stage_changes.append({'image': image, 'row_one_based': gi+1, 'before': old['stage'], 'after': first})
                if image == 'new_000090' and gi == 38:
                    highest = max(eligible, key=lambda a: (float(raw[0, 4, a]), -a))
                    p048 = predictions['two_view'][image][47]
                    assert p048['primary_prediction_id'] == 48
                    case = {'image': image, 'row_one_based': 39, 'box_xyxy': target.tolist(),
                            'stage': first, 'eligible_decoded_anchor_indices': sorted(eligible),
                            'eligible_above_confidence_anchor_indices': sorted(stages['above_confidence']),
                            'highest_eligible_anchor': highest,
                            'highest_eligible_score': float(raw[0, 4, highest]),
                            'highest_eligible_iou': float(ious[highest]),
                            'A09354_iou': float(ious[9354]),
                            'P048_iou': float(overlaps(np.array([p048['bbox_xyxy']]), target)[0])}
                    cases.append(case)
            for key, graph in adjacency.items():
                matching[key] += maximum_matches(graph)
    assert counts == {'matched': 640, 'confidence_gate': 13, 'no_iou_eligible_decoded_box': 5}
    assert dict(coverage) == dict(matching) == {'decoded': 653, 'above_confidence': 640, 'native': 640, 'postclip': 640}
    assert stage_changes == [{'image': 'new_000090', 'row_one_based': 39, 'before': 'native_nms', 'after': 'confidence_gate'}]
    assert len(cases) == 1
    case = cases[0]
    assert len(case['eligible_decoded_anchor_indices']) == 8
    assert case['eligible_above_confidence_anchor_indices'] == []
    assert case['highest_eligible_anchor'] == 9353
    replay = read(ROOT / 'r73-case-replay/result.json')
    reported = next(x for x in replay['stage_replays'] if x['alternative'] == 'green_nominal_615' and x['view'] == 'original')
    assert reported['stage'] == case['stage']
    assert reported['eligible_decoded_anchor_indices'] == case['eligible_decoded_anchor_indices']
    assert reported['eligible_above_confidence_anchor_indices'] == []
    assert reported['highest_score_eligible_candidate']['confidence'] == case['highest_eligible_score']
    assert abs(reported['highest_score_eligible_candidate']['reference_iou']-case['highest_eligible_iou']) < 1e-12
    assert replay['status'] == 'passed' and replay['baseline_controls']['methods'] == 30
    assert all(not x['metric_changes'] and not x['changed_target_states'] for x in replay['matrix'])
    assert len(replay['matrix']) == 90
    for path, spec in INPUTS.items():
        assert sha(Path(path).read_bytes()) == spec['sha256'], path
    result = {'schema': 'r73-independent-reference-stage-check-v1', 'status': 'passed',
              'script_sha256': sha(Path(__file__).read_bytes()), 'repository_imports': False,
              'model_inference': False, 'raw_arrays_used': True,
              'amendment': {'changed_images': 1, 'changed_rows': 1, 'changed_yolo_tokens': 2,
                            'changed_tokens_zero_based': [1, 3], 'changed_box_side': 'xmax',
                            'before_box_xyxy': old_box.tolist(), 'after_box_xyxy': new_box.tolist(),
                            'all_keypoint_tokens_unchanged': True, 'fronts': 658, 'images': 20,
                            'known_corner_groups': dict(known), 'known_corners': 1223},
              'original_view_stage_counts': dict(counts), 'coverage': dict(coverage),
              'maximum_one_to_one_matches': dict(matching), 'stage_changes': stage_changes,
              'R039': case, 'rank_only_recovery_upper_bound_after_confidence': matching['above_confidence']-matching['postclip'],
              'case_replay_receipt_consistency': {'configurations': 30, 'alternatives': 3,
                  'all_90_rows_report_no_metric_or_target_state_change': True,
                  'independent_scope': 'All current raw-pool stages and exact adopted label bytes independently recalculated. The 30 output configurations were independently replayed by the separate case-replay agent and their bound result checked here.'},
              'inputs': INPUTS}
    output = ROOT / 'r73-reference-stage-independent.json'
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'amendment', 'original_view_stage_counts', 'coverage',
          'maximum_one_to_one_matches', 'R039', 'rank_only_recovery_upper_bound_after_confidence']}, indent=2))
    print('receipt', output, sha(output.read_bytes()))


if __name__ == '__main__':
    main()
