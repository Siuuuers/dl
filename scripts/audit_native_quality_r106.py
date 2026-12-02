#!/usr/bin/env python3
"""Reference-conditioned native assignment on cached R104 one-to-one predictions.

No model is loaded or evaluated. Hash-verified native assigner definitions are
executed on CPU and compared with independent NumPy arithmetic. Development
reference-conditioned targets are not historical training supervision.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np

from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou

ROOT = Path(__file__).resolve().parents[1]
SOURCE = '007cecb6e3918b1a1299c31a647648915aa2f0e0'
RESULT = 'e6a08a907bf674f25ede7ee793621e5311230297'
NATIVE_COMMIT = 'ee00414e1d86e111ab17fe2aa12a29452eb4b55d'
NATIVE_HASHES = {
    'utils/tal.py': '7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd',
    'utils/metrics.py': 'e2f216964bb0d89ac26efecb4e0a76750b554d2e670a27e6ed4a8f42d998b2a0',
    'utils/ops.py': '499672757c9463187ce2b354585a9ada28325e57178f4bc3307d9548bd552089',
    'utils/loss.py': 'f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2',
    'nn/modules/head.py': 'b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee',
    'models/yolo/pose/train.py': '5a5a0fe8f913209266e60ce9620e31c1faa39734493dad593cf4ed6b8af655d2',
    'utils/instance.py': 'ebc8b6337f4636c1457473c079d007693b3d8766c4891e2b5dd521c22c2e5527',
    'data/augment.py': '802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3',
}
ARRAY_SHA = 'c4c260a06f042aab9e6eaefe8ce92055d96437397c0c3a972e6c37e2ae6a5270'
ATOL, RTOL = 2e-6, 2e-5
PARAMETERS = dict(topk=7, topk2=1, num_classes=1, alpha=.5, beta=6., stride=[8, 16, 32], eps=1e-9)
PROTOCOL = {
    'schema': 'r106-native-quality-protocol-v1',
    'scope': 'all20 R104 original-view one2one arrays in both arms; unchanged R102 references',
    'native_assignment_calls_expected': 80,
    'numpy_validation': {'foreground_and_foreground_owner': 'exact', 'q_atol': ATOL, 'q_rtol': RTOL},
    'nominal_evaluator_overlap_check': 'Existing parse_pose_labels and _box_iou on mapped/clipped float32 predictions; compare every native and counterfactual assigned box with float32-reference IoU at the fixed0.50 boundary',
    'comparisons': ['native pose quality', 'box-only quality with full reassignment',
                    'box-only quality with native final positive/owner mask frozen'],
    'all_other_assigner_parameters': PARAMETERS,
    'sigmas': [.5, .5],
    'no_threshold_sweep': True,
    'model_loads': 0, 'model_forwards': 0, 'model_backwards': 0, 'optimizer_updates': 0,
    'interpretation': 'Current reference-conditioned CPU assignment from returned un-clipped predictions; not historical training masks or a trained improvement',
    'r96_validation_not_used': 'R96 original_predictions clip boxes and corners irreversibly; they cannot validate native un-clipped assignment without changed inputs. No tolerance is widened to compensate.',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def save_packed(path, value):
    raw = json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    Path(path).write_bytes(gzip.compress(raw, mtime=0))


def xywh_to_xyxy(box):
    out = np.empty_like(box)
    half = box[..., 2:] / np.float32(2)
    out[..., :2], out[..., 2:] = box[..., :2] - half, box[..., :2] + half
    return out


def xyxy_to_xywh(box):
    out = np.empty_like(box)
    out[..., :2] = (box[..., :2] + box[..., 2:]) / np.float32(2)
    out[..., 2:] = box[..., 2:] - box[..., :2]
    return out


def reference_inputs(text):
    """Recreate the existing unaugmented diagnostic's float32 label roundtrip."""
    rows = np.asarray([list(map(float, l.split())) for l in text.splitlines() if l.strip()], np.float32).reshape(-1, 11)
    boxes = xywh_to_xyxy(rows[:, 1:5])
    boxes *= np.asarray([1280, 720, 1280, 720], np.float32)
    boxes += np.asarray([0, 8, 0, 8], np.float32)
    boxes = xyxy_to_xywh(boxes) / np.asarray([1280, 736, 1280, 736], np.float32)
    boxes = xywh_to_xyxy(boxes * np.asarray([1280, 736, 1280, 736], np.float32))
    points = rows[:, 5:].reshape(-1, 2, 3).copy()
    points[..., :2] *= np.asarray([1280, 720], np.float32)
    points[..., :2] += np.asarray([0, 8], np.float32)
    points[..., :2] /= np.asarray([1280, 736], np.float32)
    points[..., :2] *= np.asarray([1280, 736], np.float32)
    return boxes, points


def lattice():
    result = []
    for stride in (8, 16, 32):
        y, x = np.meshgrid(np.arange(736 // stride, dtype=np.float32),
                           np.arange(1280 // stride, dtype=np.float32), indexing='ij')
        result.append((np.stack((x, y), -1).reshape(-1, 2) + np.float32(.5)) * stride)
    return np.concatenate(result)


def ciou(first, second):
    eps = np.float32(1e-7)
    a, b = first.T, second.T
    aw, ah, bw, bh = a[2] - a[0], a[3] - a[1] + eps, b[2] - b[0], b[3] - b[1] + eps
    inter = np.maximum(np.minimum(a[2], b[2]) - np.maximum(a[0], b[0]), 0) * np.maximum(np.minimum(a[3], b[3]) - np.maximum(a[1], b[1]), 0)
    iou = inter / (aw * ah + bw * bh - inter + eps)
    cw, ch = np.maximum(a[2], b[2]) - np.minimum(a[0], b[0]), np.maximum(a[3], b[3]) - np.minimum(a[1], b[1])
    rho = ((b[0] + b[2] - a[0] - a[2]) ** 2 + (b[1] + b[3] - a[1] - a[3]) ** 2) / np.float32(4)
    v = np.float32(4 / math.pi ** 2) * (np.arctan(bw / bh) - np.arctan(aw / ah)) ** 2
    alpha = v / (1 - iou + v + eps)
    return np.maximum(iou - (rho / (cw ** 2 + ch ** 2 + eps) + v * alpha), 0).astype(np.float32)


def components(gt_boxes, pred_boxes, gt_points, pred_points):
    c = ciou(gt_boxes, pred_boxes)
    vis = gt_points[..., 2] > 0
    area = np.prod(gt_boxes[:, 2:] - gt_boxes[:, :2], axis=-1, keepdims=True) * np.float32(.53)
    d = np.sum((pred_points - gt_points[..., :2]) ** 2, axis=-1)
    # Both sigmas are .5, so (2*sigma)^2 is exactly one.
    oks = np.sum(np.exp(-d / ((area + np.float32(1e-9)) * np.float32(2))) * vis, axis=-1) / np.maximum(vis.sum(-1), 1)
    oks = oks.astype(np.float32)
    q = np.where(vis.any(-1), (c + oks) / np.float32(2), c).astype(np.float32)
    return c, oks, q


def normalize(alignment, quality, mask):
    weighted = alignment * mask
    max_alignment = weighted.max(axis=1, keepdims=True)
    max_quality = (quality * mask).max(axis=1, keepdims=True)
    return ((weighted * max_quality) / (max_alignment + np.float32(1e-9))).max(axis=0)


def numpy_assignment(scores, boxes, points, gt_boxes, gt_points, box_only=False):
    centers = lattice()
    g, n = len(gt_boxes), len(scores)
    if not g:
        return {'fg': np.zeros(n, bool), 'owner': np.zeros(n, np.int64), 'q': np.zeros(n, np.float32),
                'mask': np.zeros((0, n), bool), 'eligible': np.zeros((0, n), bool),
                'quality': np.zeros((0, n), np.float32), 'ciou': np.zeros((0, n), np.float32),
                'oks': np.zeros((0, n), np.float32), 'alignment': np.zeros((0, n), np.float32), 'positive_cutoff_ties': []}
    search = xyxy_to_xywh(gt_boxes)
    search[:, 2:] = np.maximum(search[:, 2:], np.float32(16))
    search = xywh_to_xyxy(search)
    eligible = np.all(centers[None] - search[:, None, :2] > np.float32(1e-9), axis=-1) & np.all(search[:, None, 2:] - centers[None] > np.float32(1e-9), axis=-1)
    gi, ai = np.nonzero(eligible)
    c, o, quality = components(gt_boxes[gi], boxes[ai], gt_points[gi], points[ai])
    dense_c = np.zeros((g, n), np.float32); dense_o = np.zeros_like(dense_c); dense_q = np.zeros_like(dense_c)
    dense_c[gi, ai], dense_o[gi, ai] = c, o
    dense_q[gi, ai] = c if box_only else quality
    alignment = scores[None, :] ** np.float32(.5) * dense_q ** np.float32(6)
    selected = np.argpartition(-alignment, 6, axis=1)[:, :7]
    mask = np.zeros((g, n), bool)
    mask[np.arange(g)[:, None], selected] = True
    mask &= eligible
    tied = []
    for j in range(g):
        kth = alignment[j, selected[j]].min()
        if kth > 0 and np.sum(alignment[j] >= kth) > 7:
            tied.append(j)
    conflicts = mask.sum(0) > 1
    owners = dense_q.argmax(0)
    mask[:, conflicts] = False
    mask[owners[conflicts], np.flatnonzero(conflicts)] = True
    second = (alignment * mask).argmax(1)
    second_mask = np.zeros_like(mask)
    second_mask[np.arange(g), second] = True
    mask &= second_mask
    return {'fg': mask.any(0), 'owner': mask.argmax(0), 'q': normalize(alignment, dense_q, mask),
            'mask': mask, 'eligible': eligible, 'quality': dense_q, 'ciou': dense_c, 'oks': dense_o,
            'alignment': alignment, 'positive_cutoff_ties': tied}


def native_formulas(folder):
    import torch
    verified = {}
    for name, expected in NATIVE_HASHES.items():
        path = folder / name
        if not path.exists():
            path = folder / Path(name).name
        assert sha(path) == expected, ('Native source changed', name)
        verified[name] = path
    namespace = {'__name__': 'r106_verified_native', 'torch': torch, 'nn': torch.nn,
                 'math': math, 'np': np, 'LOGGER': SimpleNamespace(warning=lambda message: None)}
    names = {'utils/ops.py': ['empty_like', 'xyxy2xywh', 'xywh2xyxy'],
             'utils/metrics.py': ['bbox_iou'],
             'utils/tal.py': ['TaskAlignedAssigner', 'PoseTaskAlignedAssigner']}
    for relative, selection in names.items():
        tree = ast.parse(verified[relative].read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in selection]
        assert {n.name for n in nodes} == set(selection)
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(verified[relative]), 'exec'), namespace)
    return namespace, {name: str(p) for name, p in verified.items()}


def native_assignment(namespace, scores, boxes, points, gt_boxes, gt_points, box_only):
    import torch
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    kind = 'TaskAlignedAssigner' if box_only else 'PoseTaskAlignedAssigner'
    assigner = namespace[kind](**PARAMETERS) if box_only else namespace[kind](torch.tensor([.5, .5]), **PARAMETERS)
    args = (tensor(scores[None, :, None]), tensor(boxes[None]), tensor(lattice()),
            torch.zeros((1, len(gt_boxes), 1)), tensor(gt_boxes[None]),
            tensor((gt_boxes.sum(1) > 0)[None, :, None]))
    extra = {} if box_only else {'pd_kpts': tensor(points[None]), 'gt_kpts': tensor(gt_points[None])}
    with torch.no_grad():
        output = assigner(*args, **extra)
    return {'q': output[2][0, :, 0].numpy(), 'fg': output[3][0].numpy(), 'owner': output[4][0].numpy()}


def verify_preprocessing():
    cases = read(ROOT / 'docs/thesis/evidence/returned-assignments-r96/cases.json.gz')
    checked = 0
    for role_cases in cases.values():
        for target in role_cases.values():
            for case in target['anchors']:
                if not case['foreground']:
                    continue
                box, _ = reference_inputs((ROOT / 'data/reviews/fronts-2026-11-29-r73/labels' / (case['image_id'] + '.txt')).read_text())
                actual = box[case['source_row'] - 1]
                expected = np.asarray(case['target_bbox_xyxy_input_px'], np.float32)
                assert np.array_equal(actual, expected), ('GT roundtrip mismatch', case['image_id'], case['source_row'], actual, expected)
                checked += 1
    return {'exact_boxes_compared_with_saved_native_records': checked,
            'scope': 'float32 label roundtrip only; clipped R96 predictions not used to validate full assignment'}


def eval_iou(boxes, target):
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    inter = np.maximum(np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]), 0).prod(1)
    return inter / np.maximum(area + np.prod(target[2:] - target[:2]) - inter, 1e-12)


def statistics(values):
    values = np.asarray(values, np.float64)
    return {'count': len(values), 'mean': float(values.mean()) if len(values) else None,
            'median': float(np.median(values)) if len(values) else None,
            'min': float(values.min()) if len(values) else None, 'max': float(values.max()) if len(values) else None}


def assignment_note(rows, groups, validation, calls, prior_calls, overlap_check):
    source_url = 'https://github.com/ultralytics/ultralytics/blob/' + NATIVE_COMMIT
    r53 = next(row for row in rows if row['role'] == 'reference' and row['reference_id'] == 'new_000053/R022')
    r89 = next(row for row in rows if row['role'] == 'reference' and row['reference_id'] == 'new_000089/R048')
    a53, b53, a89 = r53['native'], r53['box_only_reassigned'], r89['native']
    body = [
        '# R106 — native assignment and visible-front extent', '',
        '## Question and scope', '',
        'Do the returned detectors currently lack a positive assignment for missed fronts, and does mixing corner agreement into quality change which box is selected? '
        'This diagnostic applies the pinned native assigner to all 658 unchanged R102 references and both returned R104 one-to-one prediction caches. '
        'The supplied initializer is `reference`; the generic pose initializer is `candidate`. '
        'It performs no model inference, gradient calculation, training update, threshold search, annotation edit, or prediction correction. '
        'These are current reference-conditioned targets on unaugmented development views, not recovered targets from the historical training batches.', '',
        '## Fidelity and input contract', '',
        f'Hash-verified native classes/functions from Ultralytics `{NATIVE_COMMIT}` were executed on CPU Torch 2.14.1+cpu. '
        f'All {len(validation)} comparisons have exactly equal foreground masks and foreground owners. '
        f'The maximum NumPy/native q difference is {max(v["q_max_abs_difference"] for v in validation):.9g}; the declared bounds were atol {ATOL:g}, rtol {RTOL:g}. '
        'No bound was changed after comparison. The float32 label/letterbox/preprocess roundtrip agrees exactly with 24 saved native R96 target boxes. '
        'R96 dense predictions themselves were not used for assignment validation because their boxes and corners had already been clipped.', '',
        f'This generation made {calls} native assignment calls. Earlier supplied validation receipts record {prior_calls} calls, '
        f'giving {calls + prior_calls} calls across this generation and those receipts. '
        'This generation made 0 model forwards, 0 model deserializations, and 0 optimizer updates. '
        'Both the native pose and fixed box-only calculations use the unchanged un-clipped 19320-anchor one-to-one outputs from each arm/image. '
        'The one-to-many head is outside this assignment diagnostic.', '',
        'The returned dataset configurations specify two corners and omit `kpt_oks_sigmas`. '
        'R104 constructs a fresh model and transfers state tensors; the pinned PoseTrainer sets the sigma attribute from the dataset configuration, '
        'and the pinned pose loss falls back to ones(2)/2. Thus the executed sigma values are [0.5, 0.5]. '
        f'See the pinned [trainer]({source_url}/ultralytics/models/yolo/pose/train.py), '
        f'[loss]({source_url}/ultralytics/utils/loss.py), and [assignment source]({source_url}/ultralytics/utils/tal.py).', '',
        f'Nominal evaluation overlap uses the existing R102 parser and evaluator, independently of the native float32 reference roundtrip. '
        f'Across {overlap_check["assigned_box_comparisons"]} assigned boxes, the maximum overlap difference is {overlap_check["max_abs_iou_difference"]:.9g}, '
        f'with {overlap_check["eligibility_disagreements_at05"]} disagreements at IoU 0.50. '
        'The tables below use nominal evaluator IoU.', '',
        '## Three fixed calculations', '',
        '1. **Native pose assignment:** eligible anchor centers lie strictly inside the reference search box. '
        'Only for the center search, sides below 16 px are expanded about their center; the box target itself remains unchanged. '
        'For each eligible pair, native box quality is nonnegative CIoU. With any known corner, quality is the mean of CIoU and visibility-masked OKS; with no known corner it is CIoU. '
        'OKS uses reference box area times 0.53 and sigma 0.5 for each of the two corners. '
        'The alignment metric is p^0.5 times quality^6; native selection takes top 7, resolves cross-reference anchor conflicts using quality, then keeps top 1 per reference and normalizes the selected quality.',
        '2. **Box-only quality, native mask frozen:** replace mixed quality by the same nonnegative CIoU, while preserving the native final owners/positive mask and the native normalization equation. '
        'This isolates target-value changes at the existing selected anchors.',
        '3. **Box-only quality, full reassignment:** replace mixed quality by CIoU and run the otherwise unchanged native assignment again. '
        'This changes both selected anchors and their quality targets. It is a diagnostic counterfactual; no counterfactual model was trained.', '',
        '## Cohort result', '',
        '| Initializer | Group | References | Native assigned | Box-only assigned | Assignment changed | p below native q | Mean native q | Mean box-only q, frozen mask |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for group in groups:
        body.append('| ' + ' | '.join([group['role'], group['group'], str(group['targets']),
            str(group['native_assigned']), str(group['box_only_assigned']), str(group['changed_anchor']),
            str(group['native_p_below_q']), f'{group["native_q"]["mean"]:.4f}',
            f'{group["box_only_q_frozen_mask"]["mean"]:.4f}']) + ' |')
    body += ['', 'All 8 supplied-initializer misses and all 13 generic-initializer misses have a current native positive whose p is below q. '
             'Every one also has p below its box-only frozen-mask q. Consequently, absent current positive assignment does not explain these misses. '
             'This does not establish what assignment occurred during training, nor why the optimizer did not produce a larger final score.', '',
             '## Every missed reference', '',
             '`A` is the fixed dense-anchor index. The frozen-mask column changes q at the native anchor. '
             'The last three columns describe the anchor selected by full box-only reassignment; a different ID is an assignment change. '
             'Neither table changes the observed recognition outputs.', '']
    for role in ('reference', 'candidate'):
        body += ['### ' + ('Supplied initializer' if role == 'reference' else 'Generic initializer'), '',
                 '| Reference | Native A | p | Native q | Nominal IoU | Frozen-mask box q | Box-only A | Box-only q | Box-only IoU |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in rows:
            if row['role'] != role or row['detected']:
                continue
            a, b = row['native'], row['box_only_reassigned']
            body.append(f'| {row["reference_id"]} | {a["anchor"]} | {a["p"]:.6f} | {a["q"]:.6f} | '
                        f'{a["evaluation_iou_nominal"]:.6f} | {a["box_only_q_with_native_mask_frozen"]:.6f} | '
                        f'{b["anchor"]} | {b["q"]:.6f} | {b["evaluation_iou_nominal"]:.6f} |')
        body.append('')
    body += ['## What this narrows down', '',
        f'For supplied new_000053/R022, the native positive A{a53["anchor"]} has p {a53["p"]:.6f}, nominal IoU {a53["evaluation_iou_nominal"]:.6f}, CIoU {a53["ciou_for_this_reference"]:.6f}, '
        f'OKS {a53["oks_for_this_reference"]:.6f}, and normalized q {a53["q"]:.6f}. Frozen-mask box-only q is {a53["box_only_q_with_native_mask_frozen"]:.6f}. '
        f'Full box-only reassignment selects A{b53["anchor"]} with nominal IoU {b53["evaluation_iou_nominal"]:.6f}, but its current p is only {b53["p"]:.6f}. '
        'The counterfactual demonstrates a selection/extent effect and simultaneously shows why better selected geometry alone is not an observed detection gain.', '',
        'For supplied new_000089/R048, the useful suppressed A9381 and higher-scoring suppressor A17089 are both native background. '
        f'The actual native positive is a different, tighter box A{a89["anchor"]} (nominal IoU {a89["evaluation_iou_nominal"]:.6f}; p {a89["p"]:.6f}; q {a89["q"]:.6f}), and box-only reassignment keeps it. '
        'The current assignment therefore already distinguishes the good foreground box from the bad suppressor, while their scores do not realize that distinction. '
        'This snapshot cannot attribute the mismatch to a particular historical optimizer step, loss term, or image property.', '',
        'CIoU in input coordinates and ordinary clipped-box evaluation IoU are different quantities. '
        'A high OKS term may raise quality when box extent is weak, but removing it also reduces targets on many valid positives and changes selection for correctly detected references. '
        'The cohort and fixed-mask controls are retained so the two motivating cases cannot be mistaken for proof of a generally better objective.', '',
        'The next useful trained test would require a preregistered fixed budget and an unchanged evaluation cohort. '
        'This analysis motivates inspecting assignment/extent alignment and real optimizer updates; it does not by itself justify adopting box-only quality or running another 200 epochs.', '',
        'Machine-readable evidence: `assignment-targets.json.gz` contains all 1316 reference/arm records; '
        '`assignment-cases.json` adds the preselected R105 candidates and suppressors; '
        '`assignment-validation.json` preserves the gate, this generation\'s call count, and the identities and call counts of any supplied earlier validation receipts.', '']
    return '\n'.join(body)


def run(args):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == '2.14.1+cpu', 'Pinned CPU Torch2.14.1+cpu required'
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / 'assignment-protocol.json', PROTOCOL)
    prior_runs = []
    for path in args.prior_validation:
        previous = read(path)
        assert previous['status'] == 'passed' and previous['decoded_npz_sha256'] == ARRAY_SHA
        prior_runs.append({'validation_file': path.name, 'sha256': sha(path),
                           'native_assignment_calls': previous['native_assignment_calls'],
                           'script_sha256': previous['script_sha256'], 'model_forwards': previous['model_forwards']})
    prior_calls = sum(row['native_assignment_calls'] for row in prior_runs)
    namespace, native_paths = native_formulas(args.native_root)
    preprocess_validation = verify_preprocessing()
    returned = args.return_root
    staging, summary, inventory = read(returned / 'staging.json'), read(returned / 'evaluation/summary.json'), read(returned / 'inventory.json')
    assert staging['source'] == summary['source'] == SOURCE
    assert sha(returned / 'evaluation/native-stage-arrays.npz') == ARRAY_SHA
    for name, value in summary['evidence_sha256'].items():
        assert sha(returned / 'evaluation' / name) == value
    for role in ('reference', 'candidate'):
        name = f'datasets/{role}/data.yaml'
        assert sha(returned / name) == inventory[name]['sha256']
        config = read(returned / name)
        assert config['kpt_shape'] == [2, 3] and config.get('kpt_oks_sigmas') is None
    assert 'self.model.kpt_oks_sigmas = self.data.get("kpt_oks_sigmas")' in Path(native_paths['models/yolo/pose/train.py']).read_text()
    assert 'torch.ones(nkpt, device=self.device) / nkpt' in Path(native_paths['utils/loss.py']).read_text()
    traces = read(returned / 'evaluation/traces.json')
    details = read(returned / 'evaluation/details.json.gz')
    stages = read(ROOT / 'docs/thesis/evidence/initialization-return-r105/cases-stage-ledger.json')
    stage_map = {(r['role'], r['reference_id']): r for r in stages if r['head'] == 'one2one'}
    assert sha(returned / 'references/r102/manifest.json') == 'd3d5c1b57cda17f6d39564c2d86daef6c8432f1bfd7e8d093c4813294a093d00'
    labels = staging['references']['r102']['labels']
    target_rows, selected_cases, validation = [], [], []
    arrays = np.load(returned / 'evaluation/native-stage-arrays.npz', allow_pickle=False)
    native_calls = 0
    overlap_check = {'assigned_box_comparisons': 0, 'max_abs_iou_difference': 0., 'eligibility_disagreements_at05': 0}
    for trace in [t for t in traces if t['head'] == 'one2one']:
        role, image = trace['role'], trace['image_id']
        decoded = arrays[trace['array_prefix'] + '/decoded']
        assert decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all()
        assert hashlib.sha256(decoded.tobytes()).hexdigest() == trace['full_decoded_sha256']
        label_path = returned / 'references/r102/labels' / (image + '.txt')
        assert sha(label_path) == labels[image]['sha256']
        gt_boxes, gt_points = reference_inputs(label_path.read_text())
        nominal_references = parse_pose_labels(label_path.read_text(), 1280, 720, image)
        assert len(nominal_references) == len(gt_boxes)
        boxes, scores = decoded[0, :4].T.copy(), decoded[0, 4].copy()
        points = decoded[0, 5:].T.reshape(-1, 2, 3)[:, :, :2].copy()
        results = {}
        for mode in ('native_pose', 'box_only_reassigned'):
            box_only = mode != 'native_pose'
            current = numpy_assignment(scores, boxes, points, gt_boxes, gt_points, box_only)
            native = native_assignment(namespace, scores, boxes, points, gt_boxes, gt_points, box_only)
            native_calls += 1
            delta = float(np.max(np.abs(current['q'] - native['q'])))
            record = {'role': role, 'image': image, 'mode': mode, 'native_foreground': int(native['fg'].sum()),
                      'foreground_equal': bool(np.array_equal(current['fg'], native['fg'])),
                      'foreground_owners_equal': bool(np.array_equal(current['owner'][native['fg']], native['owner'][native['fg']])),
                      'q_within_declared_tolerance': bool(np.allclose(current['q'], native['q'], atol=ATOL, rtol=RTOL)),
                      'q_max_abs_difference': delta, 'positive_top7_boundary_ties': current['positive_cutoff_ties']}
            validation.append(record)
            save(args.output / 'assignment-validation-progress.json', {'native_assignment_calls': native_calls, 'checks': validation})
            assert record['foreground_equal'] and record['foreground_owners_equal'] and record['q_within_declared_tolerance'], record
            # Report actual native q after the independent calculation passes.
            current['q'] = native['q']
            results[mode] = current
        original = boxes.copy(); original[:, [1, 3]] -= np.float32(8)
        original[:, [0, 2]] = np.clip(original[:, [0, 2]], 0, 1280)
        original[:, [1, 3]] = np.clip(original[:, [1, 3]], 0, 720)
        native, counter = results['native_pose'], results['box_only_reassigned']
        frozen_q = normalize(counter['alignment'], counter['quality'], native['mask']) if len(gt_boxes) else np.zeros(len(scores), np.float32)
        matches = details['references']['r102'][role]['one2one']['per_image'][image]['matches']
        detected = {m['gold_index'] for m in matches}
        for gi, target in enumerate(gt_boxes):
            rid = f'{image}/R{gi + 1:03d}'
            owned = np.flatnonzero(native['fg'] & (native['owner'] == gi))
            owned_counter = np.flatnonzero(counter['fg'] & (counter['owner'] == gi))
            assert len(owned) <= 1 and len(owned_counter) <= 1
            known = int((gt_points[gi, :, 2] > 0).sum())
            target_original = target.copy(); target_original[[1, 3]] -= np.float32(8)
            overlaps = eval_iou(original, target_original)

            def describe(anchor, mode):
                anchor = int(anchor); r = results[mode]
                c, oks, mixed = components(target[None], boxes[anchor:anchor + 1], gt_points[gi:gi + 1], points[anchor:anchor + 1])
                owner = int(r['owner'][anchor]) if r['fg'][anchor] else None
                return {'anchor': anchor, 'p': float(scores[anchor]), 'q': float(r['q'][anchor]),
                        'foreground': bool(r['fg'][anchor]), 'owner': f'{image}/R{owner + 1:03d}' if owner is not None else None,
                        'eligible_center_for_this_reference': bool(r['eligible'][gi, anchor]),
                        'ciou_for_this_reference': float(c[0]), 'oks_for_this_reference': float(oks[0]) if known else None,
                        'mixed_quality_for_this_reference': float(mixed[0]), 'evaluation_iou_float32_reference': float(overlaps[anchor]),
                        'evaluation_iou_nominal': _box_iou(original[anchor].tolist(), nominal_references[gi]['bbox_xyxy']),
                        'box_only_q_with_native_mask_frozen': float(frozen_q[anchor]),
                        'bbox_xyxy_input': boxes[anchor].tolist(), 'predicted_keypoints_xy_input': points[anchor].tolist()}

            base_anchor = describe(owned[0], 'native_pose') if len(owned) else None
            counter_anchor = describe(owned_counter[0], 'box_only_reassigned') if len(owned_counter) else None
            for anchor in (base_anchor, counter_anchor):
                if anchor is not None:
                    overlap_check['assigned_box_comparisons'] += 1
                    overlap_check['max_abs_iou_difference'] = max(overlap_check['max_abs_iou_difference'],
                        abs(anchor['evaluation_iou_float32_reference'] - anchor['evaluation_iou_nominal']))
                    overlap_check['eligibility_disagreements_at05'] += int((anchor['evaluation_iou_float32_reference'] >= .5) != (anchor['evaluation_iou_nominal'] >= .5))
            row = {'role': role, 'reference_id': rid, 'known_corners': known, 'detected': gi in detected,
                   'box_xyxy_input': target.tolist(), 'native': base_anchor, 'box_only_reassigned': counter_anchor,
                   'same_assigned_anchor': owned.tolist() == owned_counter.tolist()}
            target_rows.append(row)
            if (role, rid) in stage_map:
                stage = stage_map[role, rid]
                chosen = set(owned.tolist() + owned_counter.tolist())
                for candidate in stage['selected_candidates']:
                    chosen.add(candidate['anchor'])
                    chosen.update(b['anchor'] for b in candidate['blockers'])
                selected_cases.append({**row, 'r105_stage': stage['diagnostic_stage'],
                    'selected_anchors': [describe(a, 'native_pose') for a in sorted(chosen)]})
        print(role, image, 'native and box-only assignment validated', flush=True)
    assert native_calls == 80 and len(target_rows) == 1316
    groups = []
    for role in ('reference', 'candidate'):
        for known_group in ('all', 'partial', 'complete', 'missed'):
            rows = [r for r in target_rows if r['role'] == role and (known_group == 'all' or
                    known_group == 'partial' and r['known_corners'] < 2 or known_group == 'complete' and r['known_corners'] == 2 or
                    known_group == 'missed' and not r['detected'])]
            owned = [r['native'] for r in rows if r['native']]
            groups.append({'role': role, 'group': known_group, 'targets': len(rows), 'native_assigned': len(owned),
                           'box_only_assigned': sum(r['box_only_reassigned'] is not None for r in rows),
                           'changed_anchor': sum(not r['same_assigned_anchor'] for r in rows),
                           'native_p_below_q': sum(a['p'] < a['q'] for a in owned),
                           'native_p_below_box_only_frozen_q': sum(a['p'] < a['box_only_q_with_native_mask_frozen'] for a in owned),
                           'native_q_below_score_cutoff': sum(a['q'] <= .25 for a in owned),
                           'native_assigned_eval_iou_below05': sum(a['evaluation_iou_nominal'] < .5 for a in owned),
                           'native_p': statistics([a['p'] for a in owned]), 'native_q': statistics([a['q'] for a in owned]),
                           'box_only_q_frozen_mask': statistics([a['box_only_q_with_native_mask_frozen'] for a in owned])})
    assert overlap_check['eligibility_disagreements_at05'] == 0, overlap_check
    for group in (g for g in groups if g['group'] == 'missed'):
        assert group['native_p_below_q'] == group['native_p_below_box_only_frozen_q'] == group['targets']
    suppression_case = next(c for c in selected_cases if c['role'] == 'reference' and c['reference_id'] == 'new_000089/R048')
    assert all(not a['foreground'] for a in suppression_case['selected_anchors'] if a['anchor'] in (9381, 17089))
    save_packed(args.output / 'assignment-targets.json.gz', target_rows)
    save(args.output / 'assignment-cases.json', selected_cases)
    save(args.output / 'assignment-validation.json', {'status': 'passed', 'protocol': PROTOCOL,
        'numpy': np.__version__, 'torch': torch.__version__, 'python': platform.python_version(),
        'native_source_commit': NATIVE_COMMIT, 'native_source_hashes': NATIVE_HASHES,
        'native_AST_definitions_executed': ['empty_like', 'xyxy2xywh', 'xywh2xyxy', 'bbox_iou', 'TaskAlignedAssigner', 'PoseTaskAlignedAssigner'],
        'model_forwards': 0, 'model_deserializations': 0, 'optimizer_updates': 0,
        'native_assignment_calls': native_calls, 'preprocessing_validation': preprocess_validation,
        'nominal_evaluator_overlap_validation': overlap_check,
        'prior_runs': prior_runs, 'recorded_investigation_native_assignment_calls': native_calls + prior_calls,
        'sigma_contract': 'Both returned dataset configs omit kpt_oks_sigmas; pinned PoseTrainer assigns self.data.get to fresh model; pinned v8PoseLoss falls back to ones(2)/2.',
        'checks': validation, 'script_sha256': sha(__file__), 'decoded_npz_sha256': ARRAY_SHA,
        'nominal_evaluator_sources_sha256': {name: sha(ROOT / 'scripts' / name) for name in ('evaluate_pose.py', 'pose_scoring.py')}})
    save(args.output / 'assignment-summary.json', {'schema': 'r106-native-quality-summary-v1', 'status': 'completed',
        'result_commit': RESULT, 'source_commit': SOURCE, 'groups': groups, 'native_assignment_calls': native_calls,
        'recorded_investigation_native_assignment_calls': native_calls + prior_calls,
        'model_forwards': 0, 'optimizer_updates': 0, 'labels_changed': False,
        'limits': [PROTOCOL['interpretation'], PROTOCOL['r96_validation_not_used'],
                   'One2one only: its stored xyxy coordinates avoid one2many xywh inversion rounding.',
                   'Assignment uses un-clipped input coordinates; nominal evaluator IoU and float32-native-reference IoU are both recorded, with all assigned eligibility decisions checked.',
                   'Box-only reassignment changes both selected anchors and quality. Frozen-mask values isolate target-value changes. Neither predicts a trained recognition result.']})
    (args.output / 'assignment-note.md').write_text(assignment_note(target_rows, groups, validation, native_calls, prior_calls, overlap_check))
    (args.output / 'assignment-validation-progress.json').unlink()
    print(json.dumps({'status': 'passed', 'groups': groups, 'native_assignment_calls': native_calls}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--return-root', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior-validation', type=Path, action='append', default=[],
                        help='Preserved completed run validation, to retain an explicit cumulative investigation call count')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
