#!/usr/bin/env python3
"""Independent NumPy assignment for the frozen R115 single-known-corner contrast.

Uses the pre-existing R106 scalar geometry/normalization helpers, not the R115
native hook. The caller supplies the pinned repository scripts on sys.path.
No model, native assigner or detector execution occurs in this module.
"""
from __future__ import annotations

import numpy as np

from audit_native_quality_r106 import (
    components, lattice, normalize, xywh_to_xyxy, xyxy_to_xywh,
)


def numpy_assignment(scores, boxes, points, gt_boxes, gt_points,
                     single_corner_ciou=False):
    centers = lattice()
    g, n = len(gt_boxes), len(scores)
    if not g:
        return {
            'fg': np.zeros(n, bool), 'owner': np.zeros(n, np.int64),
            'q': np.zeros(n, np.float32), 'mask': np.zeros((0, n), bool),
            'eligible': np.zeros((0, n), bool),
            'quality': np.zeros((0, n), np.float32),
            'ciou': np.zeros((0, n), np.float32),
            'oks': np.zeros((0, n), np.float32),
            'alignment': np.zeros((0, n), np.float32),
            'positive_cutoff_ties': [], 'positive_final_ties': [],
        }

    # Native center-search expansion changes eligibility, not regression boxes.
    search = xyxy_to_xywh(gt_boxes)
    search[:, 2:] = np.maximum(search[:, 2:], np.float32(16))
    search = xywh_to_xyxy(search)
    eligible = np.all(centers[None] - search[:, None, :2] > np.float32(1e-9), axis=-1)
    eligible &= np.all(search[:, None, 2:] - centers[None] > np.float32(1e-9), axis=-1)
    gi, ai = np.nonzero(eligible)
    c, o, mixed = components(gt_boxes[gi], boxes[ai], gt_points[gi], points[ai])
    dense_c = np.zeros((g, n), np.float32)
    dense_o = np.zeros_like(dense_c)
    dense_q = np.zeros_like(dense_c)
    dense_c[gi, ai], dense_o[gi, ai] = c, o
    pair_quality = mixed
    if single_corner_ciou:
        exactly_one_known = (gt_points[gi, :, 2] > 0).sum(axis=-1) == 1
        pair_quality = np.where(exactly_one_known, c, mixed).astype(np.float32)
    dense_q[gi, ai] = pair_quality
    alignment = scores[None, :] ** np.float32(.5) * dense_q ** np.float32(6)

    selected = np.argpartition(-alignment, 6, axis=1)[:, :7]
    mask = np.zeros((g, n), bool)
    mask[np.arange(g)[:, None], selected] = True
    mask &= eligible
    cutoff_ties = []
    for j in range(g):
        kth = alignment[j, selected[j]].min()
        if kth > 0 and np.sum(alignment[j] >= kth) > 7:
            cutoff_ties.append(j)

    conflicts = mask.sum(0) > 1
    owners = dense_q.argmax(0)
    mask[:, conflicts] = False
    mask[owners[conflicts], np.flatnonzero(conflicts)] = True
    masked_alignment = alignment * mask
    second = masked_alignment.argmax(1)
    final_ties = []
    for j in range(g):
        maximum = masked_alignment[j, second[j]]
        if maximum > 0 and np.count_nonzero(masked_alignment[j] == maximum) > 1:
            final_ties.append(j)
    second_mask = np.zeros_like(mask)
    second_mask[np.arange(g)[:, None], second] = True
    mask &= second_mask

    return {
        'fg': mask.any(0), 'owner': mask.argmax(0),
        'q': normalize(alignment, dense_q, mask), 'mask': mask,
        'eligible': eligible, 'quality': dense_q,
        'ciou': dense_c, 'oks': dense_o, 'alignment': alignment,
        'positive_cutoff_ties': cutoff_ties, 'positive_final_ties': final_ties,
    }
