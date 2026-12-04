#!/usr/bin/env python3
"""Explicit post-outcome scalar-descriptor adapter for the frozen R120 review.

The numerical review body and tolerances are unchanged. The one functional
parser correction uses the producer's np.ascontiguousarray scalar-shape
convention. The original reviewer, plan and failed first attempt remain intact.

Imports no detector, torch, native assigner, criterion, or producer. Rebuilds GT
packing, center eligibility, sparse CIoU/OKS quality, ranking/conflict/top1 masks,
normalized soft targets, five loss components, and full target summaries. Saved
native top-k indices select between exact/numerically indistinguishable ties;
their values, uniqueness, and rank cutoff are independently checked first.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import sys

class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Review prohibits model/native-runtime import: ' + fullname)
sys.meta_path.insert(0, NoModels())
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image

ROLES = ('candidate', 'reference')
CONDITIONS = ('native_pose', 'single_corner_ciou')
HEADS = ('one2many', 'one2one')
BATCH_IDS = (3, 10, 16, 19, 20, 21, 29)
PROTOCOL_SHA = '69e6cda8f291af46ff92d450650845c2a907695a5519f5a849a67974c109cf4d'
R116_INPUT_SHA = '0fe133a8545feb22b5889aa8b4c898dfa632af9b75903e4b3f29f01ac288a1dc'
PAIR_ATOL, PAIR_RTOL = 2e-6, 2e-5
LOSS_ATOL, LOSS_RTOL = 2e-6, 2e-5
RANK_ATOL, RANK_RTOL = 1e-44, 2e-5
MAX_ERRORS = {}
ORIGINAL_REVIEW_SHA = '15320bf244836eee66d9d263bf3b9e5769d514f65adada6258eb484ba5142f97'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def content_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def close(actual, expected, name, atol=PAIR_ATOL, rtol=PAIR_RTOL):
    a, b = np.asarray(actual), np.asarray(expected)
    need(a.shape == b.shape, 'Shape differs: ' + name)
    delta = float(np.max(np.abs(a.astype(float) - b.astype(float)))) if a.size else 0.
    MAX_ERRORS[name] = max(MAX_ERRORS.get(name, 0.), delta)
    need(np.allclose(a, b, atol=atol, rtol=rtol), 'Arithmetic differs: ' + name + ' maxdiff=' + str(delta))
    return delta


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    need(all(np.isfinite(v).all() for v in result.values()), 'Nonfinite retained array: ' + str(path))
    return result


def ciou(first, second, clamp=True):
    eps = np.asarray(1e-7, dtype=first.dtype)
    a, b = first.T, second.T
    aw, ah = a[2] - a[0], a[3] - a[1] + eps
    bw, bh = b[2] - b[0], b[3] - b[1] + eps
    intersection = np.maximum(np.minimum(a[2], b[2]) - np.maximum(a[0], b[0]), 0) * np.maximum(np.minimum(a[3], b[3]) - np.maximum(a[1], b[1]), 0)
    iou = intersection / (aw * ah + bw * bh - intersection + eps)
    cw, ch = np.maximum(a[2], b[2]) - np.minimum(a[0], b[0]), np.maximum(a[3], b[3]) - np.minimum(a[1], b[1])
    rho = ((b[0] + b[2] - a[0] - a[2]) ** 2 + (b[1] + b[3] - a[1] - a[3]) ** 2) / 4
    v = np.asarray(4 / math.pi ** 2, dtype=first.dtype) * (np.arctan(bw / bh) - np.arctan(aw / ah)) ** 2
    alpha = v / (1 - iou + v + eps)
    value = iou - (rho / (cw * cw + ch * ch + eps) + v * alpha)
    return np.maximum(value, 0) if clamp else value


def plain_iou(boxes, target):
    boxes, target = np.asarray(boxes, dtype=float), np.asarray(target, dtype=float)
    intersection = np.maximum(np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]), 0).prod(-1)
    union = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(-1) + np.maximum(target[2:] - target[:2], 0).prod() - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def grid(width, height):
    centers, strides = [], []
    for stride in (8, 16, 32):
        yy, xx = np.meshgrid(np.arange(height // stride, dtype=np.float32), np.arange(width // stride, dtype=np.float32), indexing='ij')
        points = np.stack((xx, yy), -1).reshape(-1, 2) + np.float32(.5)
        centers.append(points * np.float32(stride))
        strides.append(np.full(len(points), stride, np.float32))
    return np.concatenate(centers), np.concatenate(strides)


def packed_targets(batch):
    indices = batch['batch_idx'].astype(int)
    batch_size = batch['img'].shape[0]
    counts = np.bincount(indices, minlength=batch_size)
    maximum = int(counts.max())
    boxes = np.zeros((batch_size, maximum, 4), np.float32)
    points = np.zeros((batch_size, maximum, 2, 3), np.float32)
    classes = np.zeros((batch_size, maximum, 1), np.float32)
    size = np.asarray([batch['img'].shape[3], batch['img'].shape[2]] * 2, np.float32)
    for image in range(batch_size):
        rows = indices == image
        b = batch['bboxes'][rows] * size
        boxes[image, :len(b), :2] = b[:, :2] - b[:, 2:] / np.float32(2)
        boxes[image, :len(b), 2:] = b[:, :2] + b[:, 2:] / np.float32(2)
        points[image, :len(b)] = batch['keypoints'][rows]
        classes[image, :len(b)] = batch['cls'][rows]
    points[..., :2] *= size[:2]
    return counts, boxes, points, classes


def verify_topk(metric, indices, values, k, valid, name):
    need(indices.shape == metric.shape[:2] + (k,), 'Top-k index shape differs: ' + name)
    need(np.issubdtype(indices.dtype, np.integer), 'Top-k indices are not integer: ' + name)
    need(np.all((indices >= 0) & (indices < metric.shape[-1])), 'Top-k index out of range: ' + name)
    need(np.all(np.diff(np.sort(indices, axis=-1), axis=-1) > 0), 'Top-k repeats an index: ' + name)
    selected_values = np.take_along_axis(metric, indices, axis=-1)
    close(selected_values, values, name + '_values', atol=RANK_ATOL, rtol=RANK_RTOL)
    # No absolute tolerance proportional to one is allowed here: a tiny positive
    # alignment can still outrank zero and determine the single retained anchor.
    cutoff = np.partition(metric, metric.shape[-1] - k, axis=-1)[..., -k]
    lowest = selected_values.min(-1)
    allowance = RANK_ATOL + RANK_RTOL * np.maximum(np.abs(lowest), np.abs(cutoff))
    need(np.all(lowest[valid] + allowance[valid] >= cutoff[valid]), 'Top-k omitted a strictly better value: ' + name)
    order_allowance = RANK_ATOL + RANK_RTOL * np.maximum(np.abs(values[..., :-1]), np.abs(values[..., 1:]))
    need(np.all((values[..., :-1] + order_allowance >= values[..., 1:])[valid]), 'Top-k values not descending: ' + name)
    selected = np.zeros(metric.shape, bool)
    np.put_along_axis(selected, indices, True, axis=-1)
    selected &= valid[..., None]
    outside = np.where(~selected, metric, -np.inf).max(-1)
    tolerance = RANK_ATOL + RANK_RTOL * np.maximum(np.abs(lowest), np.abs(outside))
    tied = valid & (np.abs(lowest - outside) <= tolerance)
    return selected, {'valid_gt_rows': int(valid.sum()), 'boundary_ties_or_fp_indistinguishable': int(tied.sum()),
        'zero_boundary_ties': int((tied & (lowest == 0) & (outside == 0)).sum()),
        'positive_boundary_ties_or_fp_indistinguishable': int((tied & ((lowest > 0) | (outside > 0))).sum())}


def verify_capture(v, batch, head, condition):
    expected_settings = {'stride_val': 16., 'stride': [8., 16., 32.], 'alpha': .5, 'beta': 6., 'eps': 1e-9,
        'num_classes': 1, 'topk': 7 if head == 'one2one' else 10, 'topk2': 1 if head == 'one2one' else 10}
    for key, value in expected_settings.items():
        need(np.array_equal(v['config_' + key], np.asarray(value)), 'Captured native setting differs: ' + key)
    for key, value in {'box': 7.5, 'pose': 12., 'kobj': 1., 'cls': .5, 'dfl': 1.5, 'rle': 1.}.items():
        need(float(v['config_loss_gain_' + key]) == value, 'Captured native loss gain differs: ' + key)
    counts, gt, points, classes = packed_targets(batch)
    centers, strides = grid(batch['img'].shape[3], batch['img'].shape[2])
    valid = np.arange(gt.shape[1])[None, :] < counts[:, None]
    need(np.array_equal(v['input_2'], centers), 'Anchor lattice differs')
    need(np.array_equal(v['input_3'], classes), 'GT class packing differs')
    need(np.array_equal(v['input_4'], gt) and np.array_equal(v['input_gt_kpts'], points), 'GT box/keypoint packing differs')
    need(np.array_equal(v['input_5'][..., 0] > 0, valid), 'GT padding differs')
    logits = v['raw_scores'].transpose(0, 2, 1).astype(float)
    sigmoid = np.exp(-np.logaddexp(0., -logits))
    close(sigmoid, v['input_0'], 'sigmoid', atol=1e-7, rtol=1e-6)
    distances = v['raw_boxes'].transpose(0, 2, 1)
    feature_centers = centers / strides[:, None]
    decoded = np.concatenate((feature_centers[None] - distances[..., :2], feature_centers[None] + distances[..., 2:]), axis=-1) * strides[None, :, None]
    need(np.array_equal(decoded, v['input_1']), 'Decoded box bytes differ')
    raw_points = v['raw_kpts'].transpose(0, 2, 1).reshape(len(counts), -1, 2, 3)
    decoded_points = (raw_points[..., :2] + feature_centers[None, :, None, :]) * strides[None, :, None, None]
    need(np.array_equal(decoded_points, v['input_pd_kpts']), 'Decoded point bytes differ')
    size = gt[..., 2:] - gt[..., :2]
    size = np.where(valid[..., None] & (size < np.float32(16)), np.float32(16), size)
    center = (gt[..., :2] + gt[..., 2:]) / np.float32(2)
    lo, hi = center - size / np.float32(2), center + size / np.float32(2)
    eligible = (centers[None, None, :, 0] - lo[:, :, None, 0] > 1e-9) & (centers[None, None, :, 1] - lo[:, :, None, 1] > 1e-9) & (hi[:, :, None, 0] - centers[None, None, :, 0] > 1e-9) & (hi[:, :, None, 1] - centers[None, None, :, 1] > 1e-9)
    need(np.array_equal(eligible, v['eligible']), 'Center eligibility differs')
    bi, gi, ai = (v[k] for k in ('pair_batch', 'pair_gt', 'pair_anchor'))
    need(all(np.array_equal(a, b) for a, b in zip(np.nonzero(eligible & valid[..., None]), (bi, gi, ai))), 'Eligible sparse pair inventory differs')
    known = (points[bi, gi, :, 2] > 0).sum(-1)
    need(np.array_equal(known, v['pair_known']), 'Pair known count differs')
    c = ciou(gt[bi, gi], v['input_1'][bi, ai])
    visibility = points[bi, gi, :, 2] > 0
    area = (gt[bi, gi, 2:] - gt[bi, gi, :2]).prod(-1, keepdims=True) * np.float32(.53)
    distance = ((v['input_pd_kpts'][bi, ai] - points[bi, gi, :, :2]) ** 2).sum(-1)
    oks = (np.exp(-distance / ((area + np.float32(1e-9)) * np.float32(2))) * visibility).sum(-1) / np.maximum(visibility.sum(-1), 1)
    native_quality = np.where(visibility.any(-1), (c + oks.astype(np.float32)) / np.float32(2), c)
    close(c, v['pair_ciou'], 'pair_ciou')
    close(native_quality, v['native_pair_quality'], 'native_pair_quality')
    treated_quality = np.where(known == 1, c, native_quality) if head == 'one2one' and condition == 'single_corner_ciou' else native_quality
    close(treated_quality, v['pair_quality'], 'treated_pair_quality')
    # Saved FP32 pair quality and scores are numerical boundary inputs here,
    # independently checked above. They preserve the native exact tie identity.
    quality = np.zeros(eligible.shape, np.float32)
    quality[bi, gi, ai] = v['pair_quality']
    alignment = np.zeros_like(quality)
    alignment[bi, gi, ai] = v['input_0'][bi, ai, 0] ** np.float32(.5) * v['pair_quality'] ** np.float32(6)
    k = 7 if head == 'one2one' else 10
    initial, initial_stats = verify_topk(alignment, v['initial_topk_indices'], v['initial_topk_values'], k, valid, head + '_initial_topk')
    need(np.array_equal(initial, v['topk']), 'Initial top-k mask differs')
    mask = initial & eligible & valid[..., None]
    need(np.array_equal(mask, v['pre_conflict_mask']), 'Pre-conflict mask differs')
    multiple = mask.sum(1) > 1
    winners = quality.argmax(1)
    conflict = np.zeros_like(mask)
    b, a = np.nonzero(multiple)
    conflict[b, winners[b, a], a] = True
    mask = np.where(multiple[:, None, :], conflict, mask)
    outside_claimants = int((~initial[b, winners[b, a], a]).sum())
    secondary_stats = None
    if head == 'one2one':
        secondary, secondary_stats = verify_topk(alignment * mask, v['secondary_topk_indices'], v['secondary_topk_values'], 1, valid, head + '_secondary_topk')
        mask &= secondary
    else:
        need('secondary_topk_indices' not in v and 'secondary_topk_values' not in v, 'Unexpected one2many secondary top-k')
    need(np.array_equal(mask, v['mask']), 'Independently reconstructed final mask differs')
    fg, owner = mask.any(1), mask.argmax(1)
    need(np.all(mask.sum(1) <= 1), 'Multiple final owners')
    need(np.array_equal(fg, v['fg']) and np.array_equal(owner, v['owner']), 'Final foreground/owner differs')
    need(np.array_equal(v['assigned_boxes'], gt[np.arange(len(counts))[:, None], owner]), 'Assigned boxes differ')
    need(np.all(v['labels'] == 0), 'Single-class assignment labels differ')
    final_alignment = alignment * mask
    final_quality = quality * mask
    best_alignment = final_alignment.max(-1, keepdims=True)
    best_quality = final_quality.max(-1, keepdims=True)
    q = (final_alignment * best_quality / (best_alignment + np.float32(1e-9))).max(1)[..., None]
    close(q, v['q'], 'independent_assignment_q')
    need(np.all(v['q'][~fg] == 0), 'Background soft target nonzero')
    q_sum64 = float(v['q'].sum(dtype=np.float64))
    q_sum32 = float(v['q'].sum(dtype=np.float32))
    q_torch = float(v['q_sum_torch_fp32'])
    close(q_sum64, q_torch, 'torch_q_sum_vs_float64', atol=2e-6, rtol=2e-6)
    need(float(v['q_normalizer_torch_fp32']) == max(q_torch, 1.), 'Captured native target normalizer differs')
    return {'foreground': int(fg.sum()), 'positive_targets': int((v['q'] > 0).sum()), 'assigned_gt_rows': int(mask.any(-1).sum()),
        'q_sum_float64': q_sum64, 'q_sum_numpy_fp32': q_sum32, 'q_sum_torch_fp32': q_torch,
        'native_normalizer_torch_fp32': float(v['q_normalizer_torch_fp32']), 'sparse_pairs': len(bi),
        'conflicted_anchors': int(multiple.sum()), 'conflict_winners_outside_initial_claimants': outside_claimants,
        'initial_topk': initial_stats, 'secondary_topk': secondary_stats}


def losses_from_arrays(v, batch):
    height, width = batch['img'].shape[2:]
    batch_size = batch['img'].shape[0]
    _, stride = grid(width, height)
    fg = v['fg'].astype(bool)
    b, a = np.nonzero(fg)
    g = v['owner'][b, a]
    q, p = v['q'].astype(float), v['input_0'].astype(float)
    logits = v['raw_scores'].transpose(0, 2, 1).astype(float)
    terms = (np.logaddexp(0., logits) - q * logits) * (p - q) ** 2
    # The reduction precision is itself audited above. For loss arithmetic,
    # use the captured native FP32 denominator rather than substitute NumPy's.
    normalizer = float(v['q_normalizer_torch_fp32'])
    classification = float(terms.sum() / normalizer * .5 * batch_size)
    if len(a):
        weights = q[b, a, 0]
        gt = v['input_4'][b, g].astype(float) / stride[a, None]
        pred = v['input_1'][b, a].astype(float) / stride[a, None]
        box = float(((1 - ciou(pred, gt, False)) * weights).sum() / normalizer * 7.5 * batch_size)
        differences = np.abs(v['input_1'][b, a].astype(float) - v['input_4'][b, g].astype(float)) / np.asarray([width, height, width, height])
        l1 = float((differences.mean(-1) * weights).sum() / normalizer * 1.5 * batch_size)
        target_points = v['input_gt_kpts'][b, g].astype(float)
        visibility = target_points[..., 2] > 0
        coordinates = v['input_pd_kpts'][b, a].astype(float)
        distance = ((coordinates / stride[a, None, None] - target_points[..., :2] / stride[a, None, None]) ** 2).sum(-1)
        area = (gt[:, 2:] - gt[:, :2]).prod(-1, keepdims=True)
        pose = float(((2 / (visibility.sum(-1) + 1e-9))[:, None] * (-np.expm1(-distance / ((area + 1e-9) * 2))) * visibility).mean() * 12 * batch_size)
        raw = v['raw_kpts'].transpose(0, 2, 1).reshape(batch_size, -1, 2, 3)[b, a, :, 2].astype(float)
        kobj = float((np.logaddexp(0., raw) - visibility * raw).mean() * batch_size)
    else:
        box = l1 = pose = kobj = 0.
    return [box, pose, kobj, classification, l1], {'normalizer_torch_fp32': normalizer,
        'normalizer_float64_reduction': max(float(q.sum()), 1.), 'QFL_numerator': float(terms.sum()),
        'QFL_foreground_numerator': float(terms[fg].sum()), 'QFL_background_numerator': float(terms[~fg].sum()),
        'unweighted_classification_scale': .5 * batch_size / normalizer}, terms


def branch(capture, head):
    return {key.split('/', 1)[1]: value for key, value in capture.items() if key.startswith(head + '/')}


def group_summary(rows):
    record = {'targets': len(rows), 'anchor_changes': sum(x['anchor_changed'] for x in rows)}
    record['q_sum_changes'] = {name: sum(operation(x['single_corner_ciou']['quality_sum'], x['native_pose']['quality_sum']) for x in rows)
        for name, operation in [('lower', lambda a, b: a < b), ('equal', lambda a, b: a == b), ('higher', lambda a, b: a > b)]}
    for condition in CONDITIONS:
        positives = [positive for row in rows for positive in row[condition]['positives']]
        record[condition] = {'assigned_targets': sum(row[condition]['positive_count'] > 0 for row in rows), 'unassigned_targets': sum(row[condition]['positive_count'] == 0 for row in rows),
            'positives': len(positives), 'IoU_ge_0_5': sum(p['box_iou'] >= .5 for p in positives), 'p_gt_0_25': sum(p['p'] > .25 for p in positives),
            'IoU_ge_0_5_and_p_gt_0_25': sum(p['box_iou'] >= .5 and p['p'] > .25 for p in positives),
            'p_lt_q': sum(p['p'] < p['q'] for p in positives), 'p_gt_q': sum(p['p'] > p['q'] for p in positives),
            'p_eq_q': sum(p['p'] == p['q'] for p in positives),
            'mean_IoU': float(np.mean([p['box_iou'] for p in positives])) if positives else None,
            'mean_p': float(np.mean([p['p'] for p in positives])) if positives else None,
            'mean_q': float(np.mean([p['q'] for p in positives])) if positives else None}
    record['assignment_transitions'] = dict(Counter(str(int(row['native_pose']['positive_count'] > 0)) + '->' + str(int(row['single_corner_ciou']['positive_count'] > 0)) for row in rows))
    return record


def reconstructed_targets(captures, batch, selected, mapping, thin_sources, source_values, source_sizes):
    first = branch(captures['native_pose'], 'one2one')
    counts, gt, points, _ = packed_targets(batch)
    output = []
    for b, identity in enumerate(selected['image_ids']):
        for g in range(int(counts[b])):
            source_row = mapping[(selected['batch_index'], identity, g)]
            source = source_values[identity][source_row]
            width, height = source_sizes[identity]
            known = int((points[b, g, :, 2] > 0).sum())
            source_id = identity + '/train-line' + str(source_row + 1)
            eligible = first['eligible'][b, g]
            all_iou = plain_iou(first['input_1'][b], gt[b, g])
            raw_best = int(all_iou.argmax())
            eligible_anchors = np.flatnonzero(eligible)
            eligible_best = int(eligible_anchors[np.argmax(all_iou[eligible_anchors])]) if len(eligible_anchors) else None
            record = {'image': identity, 'batch_index': selected['batch_index'], 'image_index': b, 'retained_target_row_zero_based': g,
                'source_row_zero_based': source_row, 'source_line_one_based': source_row + 1, 'source_id': source_id,
                'known_corners': known, 'thin_source_cohort': source_id in thin_sources,
                'source_width_px': float(source[3] * width), 'source_height_px': float(source[4] * height),
                'augmented_width_px': float(gt[b, g, 2] - gt[b, g, 0]), 'augmented_height_px': float(gt[b, g, 3] - gt[b, g, 1]),
                'eligible_count': int(eligible.sum()), 'raw_max_iou_anchor': raw_best, 'raw_max_iou': float(all_iou[raw_best]),
                'eligible_max_iou_anchor': eligible_best, 'eligible_max_iou': float(all_iou[eligible_best]) if eligible_best is not None else None,
                'raw_IoU_ge_0_5_candidates': int((all_iou >= .5).sum()), 'eligible_IoU_ge_0_5_candidates': int((eligible & (all_iou >= .5)).sum())}
            for condition in CONDITIONS:
                v = branch(captures[condition], 'one2one')
                anchors = np.flatnonzero(v['fg'][b] & (v['owner'][b] == g))
                need(len(anchors) <= 1, 'One2one assigned more than one anchor to a target')
                positions = np.flatnonzero((v['pair_batch'] == b) & (v['pair_gt'] == g))
                pair_anchors = v['pair_anchor'][positions]
                positives = []
                for anchor in anchors:
                    slot = int(positions[np.searchsorted(pair_anchors, anchor)])
                    need(int(v['pair_anchor'][slot]) == anchor, 'Assigned anchor missing from eligible pair inventory')
                    positives.append({'anchor': int(anchor), 'p': float(v['input_0'][b, anchor, 0]), 'q': float(v['q'][b, anchor, 0]),
                        'box_iou': float(all_iou[anchor]), 'pair_ciou': float(v['pair_ciou'][slot]), 'pair_quality': float(v['pair_quality'][slot])})
                record[condition] = {'positive_count': len(positives), 'positives': positives, 'quality_sum': float(v['q'][b, anchors, 0].sum(dtype=np.float64))}
            record['anchor_changed'] = [p['anchor'] for p in record['native_pose']['positives']] != [p['anchor'] for p in record['single_corner_ciou']['positives']]
            output.append(record)
    return output


def check_reported_targets(reported, reconstructed):
    need(len(reported) == len(reconstructed), 'Reported full target count differs')
    by_key = {(row['image'], row['retained_target_row_zero_based']): row for row in reconstructed}
    need(len(by_key) == len(reconstructed), 'Duplicate reconstructed target')
    for row in reported:
        key = (row['image'], row['retained_target_row_zero_based'])
        need(key in by_key, 'Reported target identity absent')
        own = by_key.pop(key)
        need(row['known_corners'] == own['known_corners'] and row['anchor_changed'] == own['anchor_changed'], 'Reported target stratum/transition differs')
        for field in ('source_row_zero_based', 'source_line_one_based', 'source_id', 'thin_source_cohort', 'eligible_count', 'raw_max_iou', 'eligible_max_iou'):
            if field in row:
                if isinstance(own[field], float):
                    close(row[field], own[field], 'reported_target_' + field, atol=1e-12, rtol=1e-12)
                else:
                    need(row[field] == own[field], 'Reported target field differs: ' + field)
        for condition in CONDITIONS:
            need(row[condition]['positive_count'] == own[condition]['positive_count'], 'Reported assignment coverage differs')
            close(row[condition]['quality_sum'], own[condition]['quality_sum'], 'reported_target_quality_sum', atol=1e-12, rtol=1e-12)
            need(len(row[condition]['positives']) == len(own[condition]['positives']), 'Reported positive count/list disagree')
            for native, independent in zip(row[condition]['positives'], own[condition]['positives']):
                for field in ('anchor', 'p', 'q'):
                    need(native[field] == independent[field], 'Reported positive differs: ' + field)
                for field in ('box_iou', 'pair_ciou', 'pair_quality'):
                    if field in native:
                        close(native[field], independent[field], 'reported_positive_' + field, atol=1e-12, rtol=1e-12)
    need(not by_key, 'Missing reported target records')


def verify_inputs(protocol, iv_path, dataset, batches):
    need(sha(iv_path) == R116_INPUT_SHA, 'Frozen R116 input validation differs')
    iv = read(iv_path)
    sources = {row['id']: row for row in iv['source_images_and_labels']}
    augmentation = {row['image']: row for row in iv['augmentation_audit']}
    need(len(sources) == len(augmentation) == 142, 'TRAIN source census differs')
    source_values, source_sizes, source_counts, actual_thin = {}, {}, Counter(), set()
    for identity, metadata in sources.items():
        label, image = dataset / metadata['label'], dataset / metadata['image']
        need(sha(label) == metadata['label_sha256'] and sha(image) == metadata['image_sha256'], 'Source bytes differ: ' + identity)
        values = np.asarray([list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()], float).reshape(-1, 11)
        source_values[identity] = values
        with Image.open(image) as loaded:
            source_sizes[identity] = loaded.size
        known = (values[:, [7, 10]] > 0).sum(-1)
        source_counts.update(known.tolist())
        size = np.asarray(source_sizes[identity], float)
        for row in np.flatnonzero((known == 1) & ((values[:, 3:5] * size).min(-1) <= 12)):
            actual_thin.add(identity + '/train-line' + str(row + 1))
        record = augmentation[identity]
        before = np.asarray(record['source_visibility']).reshape(-1, 2)
        after = np.asarray(record['affine_visibility_all_source_rows']).reshape(-1, 2)
        need(len(values) == record['source_rows'] and np.array_equal(before, values[:, [7, 10]]), 'Source augmentation visibility differs')
        need(not np.any((before == 0) & (after > 0)), 'Augmentation invented known visibility')
    need(source_counts == {0: 136, 1: 465, 2: 3397}, 'TRAIN known-corner census differs')
    cohort = protocol['source_cohort']['rows']
    need(actual_thin == {row['source_id'] for row in cohort} and len(actual_thin) == 10, 'Independent thin source cohort differs')
    mapping, selected_counts, transitions = {}, Counter(), Counter()
    selected_batches = protocol['selected_batches']
    need(tuple(row['batch_index'] for row in selected_batches) == BATCH_IDS, 'Selected batch indices differ')
    for selected in selected_batches:
        batch = batches[selected['batch_index']]
        need(set(batch) == set(selected['arrays']), 'Selected tensor key inventory differs')
        for key, value in batch.items():
            need({'dtype': str(value.dtype), 'shape': list(value.shape), 'sha256': array_sha(value)} == selected['arrays'][key], 'Selected tensor differs: ' + key)
        indices = batch['batch_idx'].astype(int)
        counts = np.bincount(indices, minlength=4)
        need(counts.tolist() == selected['target_counts'], 'Selected target counts differ')
        for b, identity in enumerate(selected['image_ids']):
            keep = augmentation[identity]['retained_source_rows_zero_based']
            known = (batch['keypoints'][indices == b, :, 2] > 0).sum(-1)
            after = np.asarray(augmentation[identity]['affine_visibility_all_source_rows']).reshape(-1, 2)[keep]
            need(len(keep) == len(known) and np.array_equal(known, (after > 0).sum(-1)), 'Retained source row/visibility mapping differs')
            selected_counts.update(known.tolist())
            for g, k in enumerate(known):
                original_known = int((source_values[identity][keep[g], [7, 10]] > 0).sum())
                transitions[str(original_known) + '->' + str(int(k))] += 1
                mapping[(selected['batch_index'], identity, g)] = int(keep[g])
    need(selected_counts == {0: 26, 1: 112, 2: 769}, 'Selected full population differs')
    retained_ids, dropped_ids = [], []
    for row in cohort:
        keep = augmentation[row['image']]['retained_source_rows_zero_based']
        survives = row['source_row_zero_based'] in keep
        need(survives == row['survives_native_affine'], 'Cohort survival flag differs')
        if survives:
            g = keep.index(row['source_row_zero_based'])
            need(g == row['retained_target_row_zero_based'], 'Cohort retained row differs')
            batch = batches[row['traced_pass_batch_index']]
            b = row['traced_pass_image_index']
            known = (batch['keypoints'][batch['batch_idx'] == b][g, :, 2] > 0).sum()
            need(known == 1 and row['survives_as_one_known_target'], 'Retained cohort is not one-known')
            retained_ids.append(row['source_id'])
        else:
            need(row['retained_target_row_zero_based'] is None and not row['survives_as_one_known_target'], 'Dropped source has retained identity')
            dropped_ids.append(row['source_id'])
    need(len(retained_ids) == 8 and len(dropped_ids) == 2, 'Thin cohort dispositions differ')
    return mapping, actual_thin, source_values, source_sizes, {'source_images': 142, 'source_labels': 142, 'source_known_counts': dict(source_counts),
        'selected_known_counts': dict(selected_counts), 'source_to_postaugmentation_known_transitions': dict(transitions),
        'retained_thin_source_ids': retained_ids, 'dropped_thin_source_ids': dropped_ids}



def verify_rle(v, batch, reported):
    keys = ('rle_sigma', 'rle_log_phi', 'rle_error', 'rle_target_weight', 'rle_output')
    present = [key in v for key in keys]
    need(all(present) or not any(present), 'Partial RLE passive capture')
    if not any(present):
        need(reported == 0, 'Nonzero RLE component lacks scalar inputs')
        return {'captured_calls': 0, 'reported_component': 0., 'learned_flow_recomputed': False}
    sigma, log_phi, error, weight = (v[key].astype(float) for key in keys[:4])
    need(sigma.ndim == 2 and sigma.shape[-1] == 2 and error.shape == sigma.shape, 'RLE dimensions differ')
    need(log_phi.shape == weight.shape == sigma.shape[:1], 'RLE scalar/weight dimensions differ')
    need(np.all((sigma > 0) & (sigma <= 1)) and np.all(np.abs(error) <= 100) and np.all(weight == 1), 'RLE input domain differs')
    fg = v['fg'].astype(bool)
    b, a = np.nonzero(fg)
    g = v['owner'][b, a]
    centers, strides = grid(batch['img'].shape[3], batch['img'].shape[2])
    points = v['raw_kpts'].transpose(0, 2, 1).reshape(batch['img'].shape[0], -1, 2, 3)
    coords = points[..., :2] + (centers / strides[:, None])[None, :, None, :]
    target = v['input_gt_kpts'][b, g].copy()
    target[..., :2] /= strides[a, None, None]
    visible = target[..., 2] > 0
    raw_sigma = v['raw_kpts_sigma'].transpose(0, 2, 1).reshape(batch['img'].shape[0], -1, 2, 2)[b, a][visible].astype(float)
    expected_sigma = np.exp(-np.logaddexp(0., -raw_sigma))
    close(expected_sigma, sigma, 'RLE_sigma', atol=1e-7, rtol=1e-6)
    # Captured sigmoid is the FP32 boundary; recreate its standardized residual.
    independent_error = (coords[b, a][visible] - target[..., :2][visible]) / (v['rle_sigma'] + np.float32(1e-9))
    independent_error = np.clip(independent_error, -100, 100)
    close(independent_error, error, 'RLE_error')
    raw = float(((np.log(sigma) - log_phi[:, None] + np.log(sigma * 2) + np.abs(error)) * weight[:, None]).sum() / len(sigma))
    close(raw, v['rle_output'], 'RLE_scalar_before_clamp', atol=LOSS_ATOL, rtol=LOSS_RTOL)
    final = max(float(v['rle_output']), 0.) * batch['img'].shape[0]
    close(final, reported, 'RLE_reported_clamp_and_batch_gain', atol=LOSS_ATOL, rtol=LOSS_RTOL)
    return {'captured_calls': 1, 'visible_corners': len(sigma), 'independent_raw_scalar': raw,
        'recorded_raw_scalar': float(v['rle_output']), 'reported_component': reported,
        'learned_flow_recomputed': False, 'log_phi_is_retained_model_boundary_input': True}


def load_bundle(evidence, entry):
    base_path, delta_path = evidence / entry['native_file'], evidence / entry['alternative_delta_file']
    need(sha(base_path) == entry['native_file_sha256'], 'Native array archive hash differs')
    need(sha(delta_path) == entry['alternative_delta_file_sha256'], 'Alternative delta archive hash differs')
    base, delta = load_npz(base_path), load_npz(delta_path)
    unchanged, changed = set(entry['alternative_unchanged_keys']), set(entry['alternative_changed_keys'])
    need(not (unchanged & changed) and unchanged | changed == set(base), 'Lossless delta partition differs')
    need(set(delta) == changed, 'Lossless delta key inventory differs')
    other = {**base, **delta}
    captures = dict(zip(CONDITIONS, (base, other)))
    references, unique = 0, set()
    for condition, capture in captures.items():
        manifest = entry['conditions'][condition]
        need(set(manifest) == set(capture), 'Reconstructed condition key set differs')
        for key, value in capture.items():
            need({'dtype': str(value.dtype), 'shape': list(np.ascontiguousarray(value).shape), 'sha256': array_sha(value)} == manifest[key], 'Reconstructed array identity differs: ' + key)
            references += 1
            unique.add(content_sha(value))
    need(all(content_sha(base[key]) == content_sha(other[key]) for key in unchanged), 'Deduplicated unchanged array bytes differ')
    need(all(content_sha(base[key]) != content_sha(other[key]) for key in changed), 'Nonminimal/incorrect changed array classification')
    return captures, references, unique, {str(base_path.relative_to(evidence)): sha(base_path), str(delta_path.relative_to(evidence)): sha(delta_path)}


def compare_producer_summary(published, groups, targets, cases):
    aliases = {'thin_one_known': 'thin_one_known', 'other_one_known': 'other_one_known', '0_known': 'zero_known', '2_known': 'two_known', 'all': 'all'}
    for role in ROLES:
        for producer_name, own_name in aliases.items():
            observed = published['roles'][role]['groups'][producer_name]
            own = groups[role][own_name]
            need(observed['targets'] == own['targets'] and observed['anchor_changes'] == own['anchor_changes'], 'Published group count differs')
            subset = targets[role] if own_name == 'all' else [row for row in targets[role] if row['review_group'] == own_name]
            differences = [row['single_corner_ciou']['positives'][0]['box_iou'] - row['native_pose']['positives'][0]['box_iou']
                if row['native_pose']['positives'] and row['single_corner_ciou']['positives'] else None for row in subset]
            extra = {'assigned_iou_increases': sum(value is not None and value > 0 for value in differences),
                'assigned_iou_decreases': sum(value is not None and value < 0 for value in differences),
                'assigned_iou_ties': sum(value == 0 for value in differences), 'undefined_iou_comparisons': sum(value is None for value in differences),
                'gained_iou_eligibility': sum(not any(p['box_iou'] >= .5 for p in row['native_pose']['positives']) and any(p['box_iou'] >= .5 for p in row['single_corner_ciou']['positives']) for row in subset),
                'lost_iou_eligibility': sum(any(p['box_iou'] >= .5 for p in row['native_pose']['positives']) and not any(p['box_iou'] >= .5 for p in row['single_corner_ciou']['positives']) for row in subset)}
            for key, value in extra.items():
                need(observed[key] == value, 'Published group transition differs: ' + key)
            own.update(extra)
            for condition in CONDITIONS:
                op, ip = observed[condition], own[condition]
                for pk, ik in [('rows_without_positive', 'unassigned_targets'), ('positive_count', 'positives'), ('selected_score_gt_0_25', 'p_gt_0_25'), ('assigned_iou_ge_0_5', 'IoU_ge_0_5')]:
                    need(op[pk] == ip[ik], 'Published assignment/threshold count differs')
                for pk, ik in [('mean_assigned_iou', 'mean_IoU'), ('mean_p', 'mean_p'), ('mean_q', 'mean_q')]:
                    if ip[ik] is None:
                        need(op[pk] is None, 'Published empty mean differs')
                    else:
                        close(op[pk], ip[ik], 'published_group_' + ik, atol=1e-12, rtol=1e-12)
                positives = [p for row in subset for p in row[condition]['positives']]
                mean_quality = float(np.mean([p['pair_quality'] for p in positives])) if positives else None
                need(op['mean_pair_quality'] is None, 'Published empty pair quality mean differs') if mean_quality is None else close(op['mean_pair_quality'], mean_quality, 'published_group_quality', atol=1e-12, rtol=1e-12)
        check_reported_targets(published['roles'][role]['thin_targets'], [row for row in targets[role] if row['thin_source_cohort']])
        for condition in CONDITIONS:
            for head in (*HEADS, 'weighted'):
                total = np.sum([case['reported_losses'][condition][head] for case in cases if case['role'] == role], axis=0)
                close(total, published['roles'][role]['losses_sum_over_batches'][condition][head], 'published_loss_sum', atol=1e-12, rtol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--batches', type=Path, required=True)
    parser.add_argument('--r116-input-validation', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--r117-protocol', type=Path, default=Path(__file__).resolve().parents[1] / 'docs/thesis/evidence/recording-validation-r117/thin-protocol/protocol.json')
    parser.add_argument('--plan-file', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--freeze', action='store_true', help='Freeze source, tolerances and input audit before any R120 model load.')
    args = parser.parse_args()
    need(not args.freeze, 'This post-outcome parser adapter cannot replace the original pre-execution freeze')
    evidence = args.evidence
    amendment_path = evidence / 'review-parser-amendment.json'
    amendment = read(amendment_path)
    need(amendment['amended_reviewer_sha256'] == sha(__file__), 'Amended parser source differs')
    need(amendment['original_reviewer_sha256'] == ORIGINAL_REVIEW_SHA, 'Original reviewer identity differs')
    need(amendment['producer_receipt_sha256'] == sha(evidence / 'receipt.json'), 'Amendment producer receipt differs')
    need(amendment['prepared_after_results_and_failed_initial_review'] is True, 'Parser amendment chronology missing')
    plan_path = args.plan_file or evidence / 'review-plan.json'
    need(sha(args.r117_protocol) == PROTOCOL_SHA, 'R117 scientific protocol differs')
    design = read(args.r117_protocol)
    batches = {index: load_npz(args.batches / f'batch-{index:03d}.npz') for index in BATCH_IDS}
    mapping, thin_sources, source_values, source_sizes, input_review = verify_inputs(design, args.r116_input_validation, args.dataset_root, batches)
    protocol, producer_freeze = read(evidence / 'protocol.json'), read(evidence / 'freeze.json')
    need(protocol['r117_protocol_sha256'] == PROTOCOL_SHA and protocol['r117_design'] == design, 'R120 protocol changed R117 design')
    need(sha(evidence / 'protocol.json') == producer_freeze['protocol_sha256'], 'Producer protocol freeze differs')
    need(protocol['runner_sha256'] == producer_freeze['runner_sha256'] == sha(evidence / 'source/probe_thin_training_r120.py'), 'Producer source freeze differs')
    fixed = {'schema': 'r120-independent-review-plan-v1', 'script_sha256': ORIGINAL_REVIEW_SHA,
        'r117_protocol_sha256': PROTOCOL_SHA, 'r120_protocol_sha256': sha(evidence / 'protocol.json'),
        'producer_runner_sha256': protocol['runner_sha256'], 'producer_freeze_sha256': sha(evidence / 'freeze.json'),
        'r116_input_validation_sha256': R116_INPUT_SHA,
        'pair_tolerances': {'absolute': PAIR_ATOL, 'relative': PAIR_RTOL},
        'loss_tolerances': {'absolute': LOSS_ATOL, 'relative': LOSS_RTOL},
        'rank_tolerances': {'absolute': RANK_ATOL, 'relative': RANK_RTOL},
        'rank_tie_policy': 'Validate native top-k values, uniqueness, descending order and cutoff against NumPy FP32 alignment; retain native identities only where exact/FP-indistinguishable ties prevent unique mathematical identity.',
        'assignment_scope': 'Independently rebuild eligibility, initial mask, all-GT maximum-quality conflict resolution, secondary top1, foreground, owner and q; use independently checked native pair-quality/score boundary values for numerical ranking.',
        'loss_scope': 'Independently reconstruct five components and passive RLE scalar arithmetic given retained learned-flow log_phi; no learned flow recreation; exact full six-component native FP32 aggregation.',
        'input_review': input_review, 'model_imports': [], 'model_calls': 0, 'native_assigner_calls': 0}
    fixed = json.loads(json.dumps(fixed, sort_keys=True, allow_nan=False))
    if args.freeze:
        need(not (evidence / 'execution.json').exists(), 'Review must freeze before model execution')
        need(not plan_path.exists(), 'Existing review plan preserved')
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps({**fixed, 'prepared_before_r120_model_execution': True}, indent=2, sort_keys=True, allow_nan=False) + '\n')
        target = evidence / 'source/review_thin_training_r120.py'
        need(not target.exists(), 'Existing reviewer source copy preserved')
        target.write_bytes(Path(__file__).read_bytes())
        print(json.dumps({'review_frozen': True, 'source_sha256': sha(__file__), 'plan_sha256': sha(plan_path), 'input_review': input_review}, indent=2))
        return
    plan = read(plan_path)
    need(amendment['original_review_plan_sha256'] == sha(plan_path), 'Original review plan binding differs')
    need(plan == {**fixed, 'prepared_before_r120_model_execution': True}, 'Frozen independent review source, tolerances or inputs changed')
    need(sha(evidence / 'source/review_thin_training_r120.py') == ORIGINAL_REVIEW_SHA, 'Original frozen review source copy differs')
    output = args.output or evidence / 'review'
    need(not output.exists(), 'Existing independent review output preserved')
    execution, result, published = (read(evidence / name) for name in ('execution.json', 'results.json', 'summary.json'))
    need(execution['status'] == 'complete', 'R120 execution not complete')
    expected = {'model_loads': 2, 'model_forwards_started': 14, 'model_forwards_completed': 14, 'native_E2E_calls': 28,
        'native_PoseLoss26_calls': 56, 'native_assignment_calls': 56, 'native_assignment_inner_calls': 56,
        'autograd_calls': 0, 'backwards': 0, 'optimizer_updates': 0, 'EMA_updates': 0, 'recognition_evaluations': 0}
    need(all(result['counters'][key] == value for key, value in expected.items()), 'Actual scientific execution budget differs')
    need(execution['counters'] == result['counters'], 'Execution/result counters differ')
    manifests = read(evidence / 'array-manifest.json')['cases']
    need(len(manifests) == len(result['results']) == 14, 'Expected fourteen case records')
    manifest_index = {(row['role'], row['batch_index']): row for row in manifests}
    result_index = {(row['role'], row['batch_index']): row for row in result['results']}
    need(set(manifest_index) == set(result_index) == {(role, index) for role in ROLES for index in BATCH_IDS}, 'Case identity inventory differs')
    observations, all_targets = [], defaultdict(list)
    tensor_references, unique_tensors, archive_hashes, rle_calls = 0, set(), {}, 0
    for role in ROLES:
        for selected in design['selected_batches']:
            index = selected['batch_index']
            batch = batches[index]
            case = result_index[(role, index)]
            need(read(evidence / 'cases' / f'{role}-batch-{index:03d}.json') == case, 'Case/aggregate result differs')
            need(case['state_restored'] and case['head_cache_presence_and_values_restored'] and case['state_sha256_before'] == case['state_sha256_after'], 'Recorded state restoration failed')
            need(case['changed_bn_buffer_count'] > 0, 'TRAIN BatchNorm did not record buffer changes')
            for name, value in {'model_forwards_started': 1, 'model_forwards_completed': 1, 'native_E2E_calls': 2, 'native_PoseLoss26_calls': 4, 'native_assignment_calls': 4, 'native_assignment_inner_calls': 4}.items():
                need(case['actual_call_delta'][name] == value, 'Per-case actual call budget differs')
            captures, references, unique, archive = load_bundle(evidence, manifest_index[(role, index)])
            tensor_references += references
            unique_tensors |= unique
            archive_hashes.update(archive)
            first, second = (captures[condition] for condition in CONDITIONS)
            for key, value in first.items():
                if key.startswith('one2many/') or '/input_' in key or '/raw_' in key or key.endswith(('/pair_batch', '/pair_gt', '/pair_anchor', '/pair_known', '/eligible', '/native_pair_quality', '/pair_ciou', '/sigmas')):
                    need(content_sha(value) == content_sha(second[key]), 'Untreated/input/prediction array bytes changed: ' + key)
            need(case['losses']['native_pose']['one2many'] == case['losses']['single_corner_ciou']['one2many'], 'Untreated branch loss differs')
            known_pair = first['one2one/pair_known']
            need(content_sha(first['one2one/pair_quality'][known_pair != 1]) == content_sha(second['one2one/pair_quality'][known_pair != 1]), 'Zero/two-known pair quality bytes differ')
            need(content_sha(second['one2one/pair_quality'][known_pair == 1]) == content_sha(second['one2one/pair_ciou'][known_pair == 1]), 'One-known CIoU-only intervention bytes differ')
            observation = {'role': role, 'batch_index': index, 'arithmetic': {}, 'reported_losses': case['losses'], 'recorded_state_and_cache_restored': True}
            for condition in CONDITIONS:
                observation['arithmetic'][condition] = {}
                for head in HEADS:
                    v = branch(captures[condition], head)
                    need(np.array_equal(v['sigmas'], np.asarray([.5, .5], dtype=np.float32)), 'Custom keypoint sigma differs')
                    capture_review = verify_capture(v, batch, head, condition)
                    losses, diagnostic, terms = losses_from_arrays(v, batch)
                    reported = case['losses'][condition][head]
                    need(len(reported) == 6, 'Native loss vector shape differs')
                    close(losses, reported[:5], 'first_five_losses_' + head, atol=LOSS_ATOL, rtol=LOSS_RTOL)
                    rle = verify_rle(v, batch, reported[5])
                    rle_calls += rle['captured_calls']
                    observation['arithmetic'][condition][head] = {**capture_review, **diagnostic, 'independent_first_five': losses, 'rle': rle}
                    q_record = case['q_sums'][condition][head]
                    need(q_record['torch_fp32'] == capture_review['q_sum_torch_fp32'] and q_record['torch_clamped_normalizer_fp32'] == capture_review['native_normalizer_torch_fp32'], 'Reported native q reduction differs')
                    need(q_record['numpy_fp32'] == capture_review['q_sum_numpy_fp32'] and q_record['numpy_fp64'] == capture_review['q_sum_float64'], 'Reported NumPy q reductions differ')
                    for b, count in enumerate(selected['target_counts']):
                        if count == 0:
                            need(not v['fg'][b].any() and not v['q'][b].any(), 'Empty image assigned a foreground target')
                weighted = np.asarray(case['losses'][condition]['one2many'], np.float32) * np.float32(.1) + np.asarray(case['losses'][condition]['one2one'], np.float32) * np.float32(.9)
                need(np.array_equal(weighted, np.asarray(case['losses'][condition]['weighted'], np.float32)), 'Native weighted E2E FP32 aggregation differs')
            own_targets = reconstructed_targets(captures, batch, selected, mapping, thin_sources, source_values, source_sizes)
            check_reported_targets(case['targets'], own_targets)
            aliases = {'native_center_eligible_count': 'eligible_count', 'max_raw_iou': 'raw_max_iou', 'max_raw_iou_anchor': 'raw_max_iou_anchor',
                'max_center_eligible_iou': 'eligible_max_iou', 'max_center_eligible_iou_anchor': 'eligible_max_iou_anchor',
                'raw_iou_ge_0_5_count': 'raw_IoU_ge_0_5_candidates', 'center_eligible_iou_ge_0_5_count': 'eligible_IoU_ge_0_5_candidates',
                'post_augmentation_width_px': 'augmented_width_px', 'post_augmentation_height_px': 'augmented_height_px', 'is_prescribed_thin_source': 'thin_source_cohort'}
            for observed, independent in zip(case['targets'], own_targets):
                need((observed['image'], observed['retained_target_row_zero_based']) == (independent['image'], independent['retained_target_row_zero_based']), 'Target order differs')
                for pk, ik in aliases.items():
                    if isinstance(independent[ik], float):
                        close(observed[pk], independent[ik], 'reported_geometry_' + ik, atol=1e-12, rtol=1e-12)
                    else:
                        need(observed[pk] == independent[ik], 'Reported target geometry/cohort differs')
                independent['review_group'] = 'thin_one_known' if independent['thin_source_cohort'] else ('other_one_known' if independent['known_corners'] == 1 else ('zero_known' if independent['known_corners'] == 0 else 'two_known'))
            all_targets[role].extend(own_targets)
            observations.append(observation)
    need(rle_calls == result['counters']['native_RLE_calls'], 'Passive RLE call inventory differs')
    groups = {}
    for role in ROLES:
        rows = all_targets[role]
        need(len(rows) == 907 and Counter(row['known_corners'] for row in rows) == {0: 26, 1: 112, 2: 769}, 'Full target coverage differs')
        groups[role] = {name: group_summary(rows if name == 'all' else [row for row in rows if row['review_group'] == name])
            for name in ('thin_one_known', 'other_one_known', 'zero_known', 'two_known', 'all')}
        need(groups[role]['thin_one_known']['targets'] == 8 and groups[role]['other_one_known']['targets'] == 104, 'Thin/other cohort counts differ')
    compare_producer_summary(published, groups, all_targets, observations)
    imports = sorted(key for key in sys.modules if key.split('.')[0] in {'torch', 'torchvision', 'ultralytics'})
    need(not imports, 'Prohibited model runtime imported')
    receipt = {'schema': 'r120-independent-array-review-v1', 'passed': True, 'script_sha256': sha(__file__), 'plan_sha256': sha(plan_path),
        'parser_amendment_sha256': sha(amendment_path), 'original_reviewer_sha256': ORIGINAL_REVIEW_SHA,
        'parser_adapter_prepared_after_producer_results': True, 'numerical_and_rank_tolerances_unchanged': True,
        'review_runtime': {'python': sys.version.split()[0], 'numpy': np.__version__}, 'input_review': input_review,
        'array_archive_hashes': archive_hashes, 'tensor_references_verified': tensor_references, 'unique_tensor_identities_verified': len(unique_tensors),
        'native_plus_delta_lossless_reconstruction_checked': True, 'one2many_exact_array_and_loss_parity': True,
        'unchanged_predictions_between_conditions': True, 'full_mask_owner_q_reconstruction': True,
        'first_five_loss_components_reconstructed': True, 'RLE_scalar_inputs_and_arithmetic_checked': True,
        'learned_flow_recomputed': False, 'full_six_component_FP32_weighted_aggregation_exact': True,
        'target_records_checked': 1814, 'role_condition_target_records_checked': 3628,
        'groups': groups, 'cases': observations, 'maximum_absolute_errors': MAX_ERRORS,
        'pair_tolerances': fixed['pair_tolerances'], 'loss_tolerances': fixed['loss_tolerances'], 'rank_tolerances': fixed['rank_tolerances'],
        'model_imports': imports, 'model_calls': 0, 'native_assigner_calls': 0, 'optimizer_updates': 0, 'producer_actual_calls': result['counters'],
        'source_results_sha256': sha(evidence / 'results.json'), 'source_summary_sha256': sha(evidence / 'summary.json'),
        'limitations': ['Native top-k identities are retained where exact or FP-indistinguishable ties are mathematically nonunique, after checking all values and ranking cutoffs.',
            'Pair geometry is independently reconstructed, while validated native FP32 pair values and scores preserve exact numerical assignment boundaries.',
            'RLE flow log-probabilities are retained model outputs; their generating learned flow is not rerun. Scalar RLE arithmetic and clamping are independently checked.',
            'State restoration is verified through frozen source assertions, recorded hashes, and receipt consistency, without reloading either model.',
            'Assignment changes select existing predictions and alter q/normalization. They measure neither learning nor recognition accuracy.',
            'The eight retained thin fronts and two dropped source rows are a selected TRAIN mechanism cohort; paired checkpoints and repeated rows are not independent replications.']}
    output.mkdir(parents=True)
    (output / 'saved-array-review.json').write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n')
    (output / 'independent-targets.json').write_text(json.dumps(all_targets, indent=2, sort_keys=True, allow_nan=False) + '\n')
    (output / 'independent-summary.json').write_text(json.dumps(groups, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'groups': groups, 'maximum_errors': MAX_ERRORS, 'review_model_calls': 0, 'review_native_assigner_calls': 0}, indent=2))


if __name__ == '__main__':
    main()
