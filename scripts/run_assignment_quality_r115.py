#!/usr/bin/env python3
"""Frozen saved-output assignment contrast; no detector or autograd execution."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import pickle
import random
import resource
import sys
import time
from types import SimpleNamespace
import zipfile
import numpy as np

sys.dont_write_bytecode = True
MODEL_HASHES = {'reference': '43bbe3e276a91aa55e0ad7ceb88b268df324fa05971e605006b3519c5a77d8ff',
                'candidate': '8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f'}
ARRAY_SHA = '4a29fb16fabdf33aac58dcd81368863da7055b6f42a81158407fed5b7517daeb'
REFERENCE_SHA = '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
ROLES = ('candidate', 'reference')
CONDITIONS = ('native_pose', 'single_corner_ciou')
ATOL, RTOL = 2e-6, 2e-5


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    p = Path(path)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_text())


def encode(value):
    def convert(x):
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=convert) + '\n').encode()


def save(path, value, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(value)
    if path.suffix == '.gz': data = gzip.compress(data, mtime=0)
    with path.open('xb' if exclusive else 'wb') as stream: stream.write(data)


def dependencies(repo):
    pending = {'audit_native_quality_r106.py', 'analyze_training_label_return_r114.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen: continue
        path = repo / 'scripts' / name
        need(path.is_file(), 'Missing dependency: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [v.name for v in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                child = module.split('.')[0] + '.py'
                if (repo / 'scripts' / child).is_file(): pending.add(child)
    return [repo / 'scripts' / name for name in sorted(seen)]


def inputs(args):
    paths = {'arrays': args.evidence / 'evaluation/native-stage-arrays.npz',
             'details': args.evidence / 'evaluation/details.json.gz',
             'summary': args.evidence / 'evaluation/summary.json',
             'native_predictions': args.evidence / 'evaluation/native-predictions.json.gz',
             'traces': args.evidence / 'evaluation/traces.json',
             'reference_manifest': args.evidence / 'references/r111/manifest.json',
             'r114_stages': args.repo / 'docs/thesis/evidence/training-label-return-r114/all-reference-stages.json.gz',
             'r114_summary': args.repo / 'docs/thesis/evidence/training-label-return-r114/summary.json',
             'numpy_checker': Path(__file__).with_name('numpy_quality_r115.py'),
             'inert_reader': args.inspector / 'inspect_checkpoint_r114.py'}
    for role in ROLES: paths['model/' + role] = args.models / (role + '-last.pt')
    for image in sorted(read(paths['reference_manifest'])['files']):
        paths['label/' + image] = args.evidence / 'references/r111/labels' / (image + '.txt')
        paths['image/' + image] = args.images / (image + '.png')
    for path in dependencies(args.repo): paths['source/' + path.name] = path
    for name in old.NATIVE_HASHES: paths['native/' + name] = args.native / name
    return paths


def verify_static(args):
    paths = inputs(args)
    need(sha(paths['arrays']) == ARRAY_SHA, 'Returned dense arrays differ')
    need(sha(paths['reference_manifest']) == REFERENCE_SHA, 'Current reference differs')
    manifest = read(paths['reference_manifest'])
    gold, gt = {}, {}
    for image, entry in sorted(manifest['files'].items()):
        need(sha(paths['image/' + image]) == entry['image_sha256'], 'Original image differs: ' + image)
        need(sha(paths['label/' + image]) == entry['sha256'], 'Reference label differs: ' + image)
        text = paths['label/' + image].read_text()
        gold[image] = old.parse_pose_labels(text, 1280, 720, image)
        gt[image] = old.reference_inputs(text)
    counts = Counter(sum(p[2] > 0 for p in row['keypoints']) for rows in gold.values() for row in rows)
    need(len(gold) == 20 and counts == {0: 23, 1: 60, 2: 583}, 'Reference cohort/counts differ')
    for name, expected in old.NATIVE_HASHES.items(): need(sha(paths['native/' + name]) == expected, 'Native code changed: ' + name)
    sys.path.insert(0, str(args.inspector))
    from inspect_checkpoint_r114 import InertUnpickler
    metadata = {}
    for role in ROLES:
        path = paths['model/' + role]
        need(sha(path) == MODEL_HASHES[role], 'Checkpoint differs: ' + role)
        with zipfile.ZipFile(path) as archive:
            name, = [n for n in archive.namelist() if n.endswith('/data.pkl')]
            checkpoint = InertUnpickler(io.BytesIO(archive.read(name))).load()
            model = checkpoint['model']; head = model._modules['model']._modules['23']
            stride = head.stride
            dtype = {'torch.HalfStorage': '<f2', 'torch.FloatStorage': '<f4'}[stride.storage.kind]
            strides = np.frombuffer(archive.read(name[:-8] + 'data/' + stride.storage.key), dtype=dtype).astype(float).tolist()
            need(head.kpt_shape == [2, 3] and head.nc == 1 and head.reg_max == 1 and strides == [8., 16., 32.], 'Native head contract differs')
            need(model.__dict__.get('kpt_oks_sigmas') is None and model.__dict__.get('class_weights') is None, 'Custom sigma/class weights require a new protocol')
            need(checkpoint['train_args']['epochs'] == 200 and checkpoint['train_args']['cls'] == .5, 'Loss scaling differs')
            metadata[role] = {'checkpoint_sha256': MODEL_HASHES[role], 'head': 'Pose26', 'classes': 1, 'keypoint_shape': [2, 3],
                              'reg_max': 1, 'strides': strides, 'custom_sigmas': None, 'effective_sigmas': [.5, .5],
                              'class_weights': None, 'read_with_inert_pickle': True}
    return paths, gold, gt, metadata


def baseline_parity(paths, gold):
    details, summary, native = (read(paths[n]) for n in ('details', 'summary', 'native_predictions'))
    trace = {(r['role'], r['head'], r['image_id']): r for r in read(paths['traces'])}
    with np.load(paths['arrays'], allow_pickle=False) as arrays:
        for image in sorted(gold):
            need(len({(trace[r, 'one2one', image]['image_sha256'], trace[r, 'one2one', image]['input_tensor_sha256']) for r in ROLES}) == 1, 'Paired inputs differ')
            for role in ROLES:
                key = f'{role}/one2one/{image}'
                decoded, pool = arrays[key + '/decoded'], arrays[key + '/pool_anchor_ids']
                need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(), 'Dense tensor contract differs')
                need(hashlib.sha256(decoded.tobytes()).hexdigest() == trace[role, 'one2one', image]['full_decoded_sha256'], 'Dense per-image hash differs')
                stage = review.stage_rows(decoded, pool)
                need(np.array_equal(stage[None], arrays[key + '/stage_input']), 'Saved native pool row reconstruction differs')
                need(pool.shape == (300,) and len(set(pool.tolist())) == 300, 'Pool inventory differs')
                need(float(decoded[0, 4, pool].min()) >= float(np.delete(decoded[0, 4], pool).max()), 'Pool score order differs')
                mask = stage[:, 4] > .25
                rows, ids = stage[mask], pool[mask].tolist()
                need(np.array_equal(rows, arrays[key + '/preclip_rows']), 'Saved native selected rows differ')
                need(ids == arrays[key + '/selected_anchor_ids'].tolist() == native['anchor_ids'][role]['one2one'][image], 'Native selected identities differ')
                records = review.mapped_records(rows)
                need(records == native['predictions'][role]['one2one'][image], 'Mapped records differ')
                final, audit = review.fixed_suppression(records, 'one2one')
                need(final == details['predictions'][role]['one2one'][image] and audit == details['suppression'][role]['one2one'][image], 'Frozen suppression differs')
        for role in ROLES:
            measurement, cases = review.evaluate(gold, details['predictions'][role]['one2one'], details['final_anchor_ids'][role]['one2one'])
            need(measurement == summary['measurement']['references']['r111'][role]['one2one'] and cases == details['references']['r111'][role]['one2one'], 'Frozen primary scoring differs')
    return {'decoded_tensors_hash_exact': 40, 'native_pools_and_selected_rows_exact': 40, 'mapped_records_and_suppression_exact': 40,
            'original_primary_scoring_exact': True, 'native_assignment_calls': 0, 'detector_forwards': 0}


def level(anchor):
    return None if anchor is None else 0 if anchor < 14720 else 1 if anchor < 18400 else 2


def freeze_cohort(paths, gold):
    stages, details, report = (read(paths[n]) for n in ('r114_stages', 'details', 'r114_summary'))
    current = {r['reference_id']: r for r in stages['candidate']}
    cases = {r['reference_id']: r for r in details['references']['r111']['candidate']['one2one']['cases']}
    missed = sorted(k for k, row in current.items() if not row['detected'])
    transition = read(paths['summary'])['measurement']['paired_changes']['r111']['one2one']
    changed = sorted(transition['gained_reference_ids'] + transition['lost_reference_ids'])
    need(len(missed) == 10 and len(changed) == 3, 'Current highlighted outcome identities differ')
    subjects = sorted(set(missed + changed))
    probes = []
    for ref in subjects:
        row = current[ref]
        probes.append({'probe_id': ref + ':subject', 'image': row['image'], 'reference_id': ref,
            'anchor': row['best_eligible_anchor'] if not row['detected'] else row['matched_anchor'],
            'category': 'miss' if ref in missed else 'gain', 'stage': row['earliest_failure']})
    probes.append({'probe_id': 'new_000008/R001:suppressor', 'image': 'new_000008', 'reference_id': 'new_000008/R001',
                   'anchor': 14759, 'category': 'suppression_competitor'})
    need(current['new_000008/R001']['best_eligible_anchor'] == 239, 'Suppression-pair eligible anchor differs')
    extras = details['references']['r111']['candidate']['one2one']['unmatched']
    need(len(extras) == 15 and all(r['category'] == 'other' for r in extras), 'Current extras differ')
    for row in extras:
        probes.append({'probe_id': row['image'] + ':extra:A' + str(row['anchor']), 'image': row['image'],
                       'reference_id': None, 'anchor': row['anchor'], 'category': 'extra'})
    controls = []
    for image in sorted({r['image'] for r in probes if r['reference_id'] is not None}):
        target = current[min(ref for ref in subjects if ref.startswith(image + '/'))]
        box = target['reference_box']; width, height = box[2] - box[0], box[3] - box[1]
        target_anchor = target['best_eligible_anchor'] if not target['detected'] else target['matched_anchor']
        for kind in ('partial', 'complete'):
            eligible = []
            for ref, row in current.items():
                if row['image'] != image or not row['detected'] or ref in subjects: continue
                if (row['known_corners'] == 2) != (kind == 'complete'): continue
                b = row['reference_box']
                rank = (int(target_anchor is not None and level(row['matched_anchor']) != level(target_anchor)),
                        abs(row['known_corners'] - target['known_corners']) if kind == 'partial' else 0,
                        abs(math.log((b[2] - b[0]) / width)) + abs(math.log((b[3] - b[1]) / height)), ref)
                eligible.append((rank, ref))
            if not eligible:
                controls.append({'image': image, 'kind': kind, 'status': 'unavailable', 'subject': target['reference_id']})
                continue
            rank, ref = min(eligible)
            probes.append({'probe_id': ref + ':' + kind + '_control', 'image': image, 'reference_id': ref,
                           'anchor': current[ref]['matched_anchor'], 'category': kind + '_control'})
            controls.append({'image': image, 'kind': kind, 'status': 'selected', 'subject': target['reference_id'],
                             'selected_reference': ref, 'rank': list(rank)})
    return {'images': sorted(gold), 'roles': list(ROLES), 'conditions': list(CONDITIONS), 'references': 666,
            'known_corner_counts': {'0': 23, '1': 60, '2': 583}, 'candidate_misses': missed, 'candidate_transition_ids': changed,
            'candidate_extras': extras, 'probes': probes, 'controls': controls,
            'suppression_pair': {'image': 'new_000008', 'reference_id': 'new_000008/R001', 'eligible_anchor': 239, 'suppressor_anchor': 14759},
            'control_policy': 'One detected partial and complete control per subject image, relative to lowest subject R ID; exclude subjects, same feature level first, partial known-corner-count distance, absolute log width/height ratios, stable R ID. Absent controls remain absent. All666 references are analyzed regardless of highlight/control selection.'}


def prepare(args):
    need(not (args.output / 'freeze.json').exists(), 'Existing freeze preserved')
    paths, gold, _, metadata = verify_static(args)
    parity = baseline_parity(paths, gold)
    cohort = freeze_cohort(paths, gold)
    protocol = {'schema': 'r115-saved-output-native-assignment-protocol-v1',
        'question': 'Does current native pose-aware assignment reward incompatible visible extents, and what changes if exactly-one-known-corner targets use CIoU only?',
        'scope': 'Both completed R113 saved original-view one2one outputs, all20 images, all666 current R111 references. Candidate primary; fresh paired control context.',
        'roles': list(ROLES), 'conditions': list(CONDITIONS), 'model_metadata': metadata,
        'native_parameters': old.PARAMETERS, 'sigmas': [.5, .5],
        'intervention': 'Only for GT with exactly one visibility>0 corner, replace native pair overlap mean(clamped_CIoU,OKS) with clamped_CIoU BEFORE alignment/top7/conflict/top1/quality normalization. Zero-known uses native CIoU, two-known uses native mean unchanged. Reassign all competing GTs. No frozen-positive-mask treatment or other ablation.',
        'inference_training_distinction': 'Saved unclipped FP32 boxes, sigmoid class scores and decoded keypoint xy come from unfused eval-mode stored-normalization inference. Native assignment is recomputed against unaugmented current development labels; this is not historical TRAIN supervision, train-BN output, an optimizer step, or newly trained performance.',
        'gt_preprocessing': 'Established R106 float32 label roundtrip: original normalized xywh to pixel xyxy, +8 vertical pad, normalized padded xywh, native criterion pixel conversion; keypoint xy padded likewise. Unknown visibility stays zero. Current reference row ordering is retained.',
        'predicted_inputs': 'Use all19320 saved anchors BEFORE clipping/inverse-letterbox/NMS. Pose26 reg_max1 xyxy decode and keypoint xy decode match criterion assignment inputs; predicted keypoint confidence and RLE sigma are not used by PoseTaskAlignedAssigner. Anchor centers use grids92x160,46x80,23x40 and strides8,16,32 with offset0.5.',
        'parity_gates': {'saved_outputs': 'Exact per-image decoded hashes; native top300 pool/selected rows, inverse mapping, fixed suppression, and original primary scoring exact before assignment.',
                         'native_numpy': {'foreground_mask': 'exact', 'foreground_owner': 'exact', 'center_eligibility': 'exact',
                                          'q_atol': ATOL, 'q_rtol': RTOL, 'pair_quality_atol': ATOL, 'pair_quality_rtol': RTOL},
                         'zero_two_pair_formula': 'Exact pair-overlap equality between conditions for zero/two-known GTs, while ownership can change indirectly.',
                         'failure_policy': 'Stop on any mismatch without loosening tolerances or modifying input/cohort. Retain progress/error.'},
        'qfl_analysis': 'Detached beta2 QFL analytic own-logit derivative from archived p and reconstructed q, with class gain0.5, final one2one coefficient0.9, batch1, native max(sum(q),1) normalization. Report unscaled and scaled derivative plus p-q. At rounded p=0 or1 use the mathematical logit-limit derivative and report saturation counts. No autograd; this is not a shared-parameter gradient or AdamW update. Pair margin directions assume independent logit coordinates only.',
        'budget': {'detector_loads': 0, 'detector_forwards': 0, 'model_backwards': 0, 'autograd_calls': 0, 'optimizer_updates': 0,
                   'native_assignment_calls': 80, 'nonempty_assignment_calls': 68, 'empty_assignment_calls': 12,
                   'numpy_assignment_calls': 80, 'native_target_box_preprocess_calls': 20, 'native_target_keypoint_preprocess_calls': 20,
                   'conditions': 2, 'threshold_sweeps': 0, 'new_recognition_interventions': 0},
        'outputs': 'All GT assignment/owner/quality comparisons by known-corner count; all frozen highlights/controls and15extras; all10misses including no-geometry88/R057 without an invented probe anchor; sparse native pair components and full per-anchor q/foreground/owner; isolated-logit directions; pairing/rank changes and limitations.',
        'runtime': {'torch': '2.14.1+cpu', 'numpy': '2.4.6', 'ultralytics_metadata': '8.4.182', 'threads': 2, 'interop_threads': 1,
                    'maximum_image_loop_seconds': 300, 'minimum_available_memory_bytes': 2 * 1024**3},
        'sources': {name: {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size} for name, path in paths.items()},
        'limits': ['Single saved inference state per model on reused development photographs; not the training distribution or an independent test.',
                   'A changed assignment or positive-logit derivative is not a recognition improvement; no output scores/boxes are altered.',
                   'One-known-corner CIoU may lower quality targets and alter competition for zero/two-known targets; preserve adverse changes.',
                   'No-gradient targets alone cannot establish shared-classifier update direction, historical learning cause, or the benefit of a new loss.'],
        'automatic_promotion': False}
    save(args.output / 'cohort.json', cohort, True)
    save(args.output / 'protocol.json', protocol, True)
    save(args.output / 'baseline-parity.json', parity, True)
    freeze = {'schema': 'r115-assignment-freeze-v1', 'runner_sha256': sha(__file__), 'protocol_sha256': sha(args.output / 'protocol.json'),
              'cohort_sha256': sha(args.output / 'cohort.json'), 'baseline_parity_sha256': sha(args.output / 'baseline-parity.json'),
              'prepared_before_any_assignment': True, 'native_assignment_calls': 0, 'detector_forwards': 0,
              'prepared_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    save(args.output / 'freeze.json', freeze, True)
    print(encode({'freeze': freeze, 'highlight_probes': len(cohort['probes']), 'controls': cohort['controls'], 'budget': protocol['budget']}).decode())


def native_class(namespace, single_corner_ciou):
    torch = namespace['torch']; Pose = namespace['PoseTaskAlignedAssigner']; Box = namespace['TaskAlignedAssigner']
    class Observed(Pose):
        def __init__(self):
            super().__init__(torch.tensor([.5, .5]), **old.PARAMETERS)
            self.capture = {}
        def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts):
            native = super().pair_overlaps(indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts)
            ciou = Box.pair_overlaps(self, indices, gt_bboxes, pd_bboxes)
            b, g, a = indices; target = gt_kpts[b, g]; vis = target[..., 2] > 0
            area = (gt_bboxes[b, g, 2:] - gt_bboxes[b, g, :2]).prod(-1, keepdim=True) * .53
            distances = (pd_kpts[b, a].float() - target[..., :2]).pow(2).sum(-1)
            oks = ((-distances / ((2 * self.sigmas).pow(2) * (area + self.eps) * 2)).exp() * vis).sum(-1) / vis.sum(-1).clamp(min=1)
            result = torch.where(vis.sum(-1) == 1, ciou, native) if single_corner_ciou else native
            self.capture.update(pair_gt=g.detach().numpy().copy(), pair_anchor=a.detach().numpy().copy(),
                ciou=ciou.detach().numpy().copy(), oks=oks.detach().numpy().copy(), native_pair_quality=native.detach().numpy().copy(),
                pair_quality=result.detach().numpy().copy())
            return result
        def select_candidates_in_gts(self, *a, **kw):
            result = super().select_candidates_in_gts(*a, **kw)
            self.capture['eligible'] = result[0].detach().numpy().copy()
            return result
        def select_topk_candidates(self, *a, **kw):
            result = super().select_topk_candidates(*a, **kw)
            self.capture['top7'] = result[0].detach().numpy().copy().astype(bool)
            return result
        def get_pos_mask(self, *a, **kw):
            result = super().get_pos_mask(*a, **kw)
            self.capture['alignment'] = result[1][0].detach().numpy().copy()
            self.capture['quality'] = result[2][0].detach().numpy().copy()
            return result
        def select_highest_overlaps(self, *a, **kw):
            result = super().select_highest_overlaps(*a, **kw)
            self.capture['mask'] = result[2][0].detach().numpy().copy().astype(bool)
            return result
    return Observed


def assign(namespace, scores, boxes, points, gt_boxes, gt_points, alternative):
    torch = namespace['torch']; tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    observed = native_class(namespace, alternative)()
    with torch.no_grad():
        result = observed(tensor(scores[None, :, None]), tensor(boxes[None]), tensor(old.lattice()),
            torch.zeros((1, len(gt_boxes), 1)), tensor(gt_boxes[None]), tensor((gt_boxes.sum(1) > 0)[None, :, None]),
            pd_kpts=tensor(points[None]), gt_kpts=tensor(gt_points[None]))
    output = {**observed.capture, 'q': result[2][0, :, 0].numpy().copy(), 'fg': result[3][0].numpy().copy(),
              'owner': result[4][0].numpy().astype(np.int64), 'normalizer': float(result[2].sum().clamp(min=1))}
    if not len(gt_boxes):
        output.update(eligible=np.zeros((0, 19320), bool), mask=np.zeros((0, 19320), bool), top7=np.zeros((0, 19320), bool),
                      alignment=np.zeros((0, 19320), np.float32), quality=np.zeros((0, 19320), np.float32),
                      pair_gt=np.zeros(0, np.int64), pair_anchor=np.zeros(0, np.int64), ciou=np.zeros(0, np.float32),
                      oks=np.zeros(0, np.float32), native_pair_quality=np.zeros(0, np.float32), pair_quality=np.zeros(0, np.float32))
    return output


def verify_target_packing(namespace, native_root, text, expected_boxes, expected_points):
    torch = namespace['torch']
    tree = ast.parse((native_root / 'utils/loss.py').read_text())
    selected = {}
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name in ('v8DetectionLoss', 'v8PoseLoss'):
            for node in cls.body:
                if isinstance(node, ast.FunctionDef) and node.name in ('preprocess', '_batch_keypoints'):
                    selected[node.name] = node
    need(set(selected) == {'preprocess', '_batch_keypoints'}, 'Native target conversion functions absent')
    local = dict(namespace)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *selected.values()], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(native_root / 'utils/loss.py'), 'exec'), local)
    rows = np.asarray([list(map(float, line.split())) for line in text.splitlines() if line.strip()], np.float32).reshape(-1, 11)
    boxes = old.xywh_to_xyxy(rows[:, 1:5]); boxes *= np.array([1280, 720, 1280, 720], np.float32); boxes += np.array([0, 8, 0, 8], np.float32)
    boxes = old.xyxy_to_xywh(boxes) / np.array([1280, 736, 1280, 736], np.float32)
    points = rows[:, 5:].reshape(-1, 2, 3).copy(); points[..., :2] *= np.array([1280, 720], np.float32)
    points[..., :2] += np.array([0, 8], np.float32); points[..., :2] /= np.array([1280, 736], np.float32)
    batch_idx = torch.zeros(len(rows)); device = SimpleNamespace(device=torch.device('cpu'))
    targets = torch.cat((batch_idx[:, None], torch.from_numpy(rows[:, :1]), torch.from_numpy(boxes)), 1)
    native_boxes = local['preprocess'](device, targets, 1, torch.tensor([1280, 736, 1280, 736], dtype=torch.float32))[0, :, 1:]
    native_points = local['_batch_keypoints'](device, {'keypoints': torch.from_numpy(points), 'batch_idx': batch_idx}, 1, torch.tensor([736, 1280]))[0]
    need(np.array_equal(native_boxes.numpy(), expected_boxes) and np.array_equal(native_points.numpy(), expected_points), 'Native target packing differs')


def qfl_direction(scores, targets, normalizer):
    p, q = scores.astype(np.float64), targets.astype(np.float64)
    inside = (p > 0) & (p < 1)
    need(np.all((p >= 0) & (p <= 1)), 'Invalid sigmoid probabilities')
    bce = np.zeros_like(p)
    bce[inside] = -q[inside] * np.log(p[inside]) - (1 - q[inside]) * np.log1p(-p[inside])
    residual = p - q
    derivative = residual * (residual ** 2 + 2 * p * (1 - p) * bce)
    need(np.isfinite(derivative).all(), 'Nonfinite analytic derivative')
    return {'residual': residual, 'negative_unscaled_derivative': -derivative,
            'negative_scaled_derivative': -derivative * .45 / normalizer,
            'rounded_sigmoid_endpoints': int((~inside).sum())}


def anchor_row(anchor, gi, result, direction, decoded, gold_rows, image, final_ids):
    if anchor is None: return {'anchor': None, 'reason': 'no_evaluator_eligible_dense_anchor; no replacement probe'}
    fg = bool(result['fg'][anchor]); owner = int(result['owner'][anchor]) if fg else None
    value = {'anchor': anchor, 'level': level(anchor), 'score': float(decoded[4, anchor]), 'native_foreground': fg,
             'native_owner_reference': f'{image}/R{owner + 1:03}' if owner is not None else None,
             'quality_target': float(result['q'][anchor]), 'saved_final_selected': anchor in final_ids,
             'score_minus_target': float(direction['residual'][anchor]),
             'negative_own_logit_derivative_unscaled': float(direction['negative_unscaled_derivative'][anchor]),
             'negative_own_logit_derivative_scaled': float(direction['negative_scaled_derivative'][anchor])}
    if gi is not None:
        mask = (result['pair_gt'] == gi) & (result['pair_anchor'] == anchor)
        row = int(np.flatnonzero(mask)[0]) if mask.any() else None
        clipped = decoded[:4, anchor].copy(); clipped[[1, 3]] -= np.float32(8)
        clipped[[0, 2]] = np.clip(clipped[[0, 2]], 0, 1280); clipped[[1, 3]] = np.clip(clipped[[1, 3]], 0, 720)
        value.update(reference_id=f'{image}/R{gi + 1:03}', clipped_reference_iou=old._box_iou(clipped.astype(float).tolist(), gold_rows[gi]['bbox_xyxy']),
                     center_eligible=bool(result['eligible'][gi, anchor]), in_initial_top7=bool(result['top7'][gi, anchor]),
                     assigned_to_this_reference=fg and owner == gi,
                     pair_ciou=float(result['ciou'][row]) if row is not None else None,
                     pair_oks=float(result['oks'][row]) if row is not None else None,
                     pair_quality=float(result['pair_quality'][row]) if row is not None else None,
                     alignment_metric=float(result['alignment'][gi, anchor]))
    return value


def run(args):
    freeze = read(args.output / 'freeze.json'); protocol = read(args.output / 'protocol.json'); cohort = read(args.output / 'cohort.json')
    need(sha(__file__) == freeze['runner_sha256'] and sha(args.output / 'protocol.json') == freeze['protocol_sha256'] and sha(args.output / 'cohort.json') == freeze['cohort_sha256'], 'Frozen source/protocol/cohort changed')
    need(not (args.output / 'results.json').exists() and not (args.output / 'progress.json').exists(), 'Existing execution preserved')
    paths, gold, gt, _ = verify_static(args)
    need({n: {'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size} for n, p in paths.items()} == protocol['sources'], 'Frozen dependency/input inventory differs')
    need(baseline_parity(paths, gold) == read(args.output / 'baseline-parity.json'), 'Baseline parity differs')
    from numpy_quality_r115 import numpy_assignment
    import torch
    need(str(torch.__version__) == protocol['runtime']['torch'] and np.__version__ == protocol['runtime']['numpy'], 'CPU numerical runtime differs')
    need(importlib.metadata.version('ultralytics') == '8.4.182', 'Pinned native package metadata differs')
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    namespace, _ = old.native_formulas(args.native)
    counters = {k: 0 for k in protocol['budget'] if k not in ('conditions',)}
    arrays_out, reference_rows, probe_rows, checks, pair_rows = {}, [], [], [], []
    details, stages = read(paths['details']), read(paths['r114_stages'])
    stage_index = {r: {s['reference_id']: s for s in stages[r]} for r in ROLES}
    started = time.perf_counter()
    def progress(status, **extra): save(args.output / 'progress.json', {'status': status, 'counters': counters, 'elapsed_seconds': time.perf_counter() - started, **extra})
    progress('running')
    try:
        with np.load(paths['arrays'], allow_pickle=False) as arrays:
            for image in cohort['images']:
                need(time.perf_counter() - started <= 300, 'Frozen time budget exceeded')
                mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
                need(int(mem['MemAvailable'].split()[0]) * 1024 >= protocol['runtime']['minimum_available_memory_bytes'], 'Memory guard failed')
                gt_boxes, gt_points = gt[image]; known = (gt_points[..., 2] > 0).sum(-1)
                verify_target_packing(namespace, args.native, paths['label/' + image].read_text(), gt_boxes, gt_points)
                counters['native_target_box_preprocess_calls'] += 1; counters['native_target_keypoint_preprocess_calls'] += 1
                arrays_out[image + '/gt_boxes'] = gt_boxes; arrays_out[image + '/gt_keypoints'] = gt_points
                for role in ROLES:
                    decoded = arrays[f'{role}/one2one/{image}/decoded'][0]
                    scores, boxes, points = decoded[4], decoded[:4].T.copy(), decoded[5:].T.reshape(-1, 2, 3)[..., :2].copy()
                    modes = {}
                    for condition in CONDITIONS:
                        result = assign(namespace, scores, boxes, points, gt_boxes, gt_points, condition == 'single_corner_ciou')
                        counters['native_assignment_calls'] += 1
                        counters['nonempty_assignment_calls' if len(gt_boxes) else 'empty_assignment_calls'] += 1
                        independent = numpy_assignment(scores, boxes, points, gt_boxes, gt_points, condition == 'single_corner_ciou')
                        counters['numpy_assignment_calls'] += 1
                        need(np.array_equal(result['fg'], independent['fg']) and np.array_equal(result['owner'][result['fg']], independent['owner'][result['fg']]), 'Native/NumPy foreground or owner differs: ' + role + '/' + condition + '/' + image)
                        need(np.array_equal(result['eligible'], independent['eligible']) and np.array_equal(result['mask'], independent['mask']), 'Native/NumPy center or final mask differs')
                        for name in ('q', 'quality', 'alignment'):
                            need(np.allclose(result[name], independent[name], atol=ATOL, rtol=RTOL), 'Native/NumPy ' + name + ' differs')
                        gi, ai = result['pair_gt'], result['pair_anchor']
                        need(np.allclose(result['ciou'], independent['ciou'][gi, ai], atol=ATOL, rtol=RTOL) and np.allclose(result['oks'], independent['oks'][gi, ai], atol=ATOL, rtol=RTOL), 'Native/NumPy overlap component differs')
                        direction = qfl_direction(scores, result['q'], result['normalizer'])
                        check = {'role': role, 'image': image, 'condition': condition, 'foreground_and_owner_exact': True,
                            'center_and_final_masks_exact': True, 'q_max_abs_error': float(np.max(np.abs(result['q'] - independent['q']))),
                            'positive_top7_ties': independent['positive_cutoff_ties'], 'positive_top1_ties': independent['positive_final_ties'],
                            'target_score_sum_clamped': result['normalizer'], 'rounded_sigmoid_endpoints': direction['rounded_sigmoid_endpoints']}
                        checks.append(check)
                        prefix = role + '/' + condition + '/' + image
                        for key in ('q', 'fg', 'owner', 'pair_gt', 'pair_anchor', 'ciou', 'oks', 'native_pair_quality', 'pair_quality'):
                            arrays_out[prefix + '/' + key] = result[key]
                        arrays_out[prefix + '/pair_alignment'] = result['alignment'][gi, ai]
                        arrays_out[prefix + '/pair_initial_top7'] = result['top7'][gi, ai]
                        arrays_out[prefix + '/pair_final_mask'] = result['mask'][gi, ai]
                        final_ids = set(details['final_anchor_ids'][role]['one2one'][image])
                        for j, target in enumerate(gold[image]):
                            identity = f'{image}/R{j + 1:03}'; stage = stage_index[role][identity]
                            assigned = np.flatnonzero(result['fg'] & (result['owner'] == j)).tolist()
                            need(len(assigned) <= 1, 'Native top1 contract differs')
                            reference_rows.append({'role': role, 'condition': condition, 'image': image, 'reference_id': identity,
                                'known_corners': int(known[j]), 'saved_detected': stage['detected'], 'saved_failure_stage': stage['earliest_failure'],
                                'eligible_dense_count': stage['eligible_dense_count'],
                                'assigned': [anchor_row(a, j, result, direction, decoded, gold[image], image, final_ids) for a in assigned],
                                'best_eligible_probe': anchor_row(stage['best_eligible_anchor'], j, result, direction, decoded, gold[image], image, final_ids)})
                        for probe in [p for p in cohort['probes'] if p['image'] == image]:
                            j = int(probe['reference_id'].rsplit('/R', 1)[1]) - 1 if probe['reference_id'] else None
                            probe_rows.append({'role': role, 'condition': condition, **probe,
                                'observation': anchor_row(probe['anchor'], j, result, direction, decoded, gold[image], image, final_ids)})
                        if image == 'new_000008':
                            a, b = 239, 14759
                            pair_rows.append({'role': role, 'condition': condition, 'reference_id': 'new_000008/R001',
                                'eligible': anchor_row(a, 0, result, direction, decoded, gold[image], image, final_ids),
                                'suppressor': anchor_row(b, 0, result, direction, decoded, gold[image], image, final_ids),
                                'score_margin': float(scores[a] - scores[b]), 'target_quality_margin': float(result['q'][a] - result['q'][b]),
                                'independent_logit_margin_direction_unscaled': float(direction['negative_unscaled_derivative'][a] - direction['negative_unscaled_derivative'][b]),
                                'independent_logit_margin_direction_scaled': float(direction['negative_scaled_derivative'][a] - direction['negative_scaled_derivative'][b])})
                        modes[condition] = result
                    keep = known != 1
                    need(np.array_equal(modes['native_pose']['quality'][keep], modes['single_corner_ciou']['quality'][keep]), 'Zero/two-known pair quality changed')
                progress('running', completed_image=image)
                need(time.perf_counter() - started <= 300, 'Frozen time budget exceeded')
        expected = {k: v for k, v in protocol['budget'].items() if k != 'conditions'}
        need(counters == expected, 'Frozen call budget differs')
        now = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        need(now[0] == rng[0] and now[1][0] == rng[1][0] and np.array_equal(now[1][1], rng[1][1]) and now[1][2:] == rng[1][2:] and torch.equal(now[2], rng[2]), 'Unexpected RNG consumption')
        np.savez_compressed(args.output / 'assignment-arrays.npz', **arrays_out)
        save(args.output / 'all-reference-assignments.json.gz', reference_rows, True)
        save(args.output / 'highlighted-probes.json.gz', probe_rows, True)
        groups = {}
        for role in ROLES:
            groups[role] = {}
            for condition in CONDITIONS:
                groups[role][condition] = {}
                for count in (0, 1, 2):
                    rows = [r for r in reference_rows if r['role'] == role and r['condition'] == condition and r['known_corners'] == count]
                    assigned = [a for row in rows for a in row['assigned']]
                    groups[role][condition][str(count)] = {'references': len(rows), 'references_with_assignment': sum(bool(r['assigned']) for r in rows),
                        'assigned_geometrically_eligible': sum(a['clipped_reference_iou'] >= .5 for a in assigned),
                        'assigned_above_current_score_gate': sum(a['score'] > .25 for a in assigned),
                        'assigned_quality_targets': old.statistics([a['quality_target'] for a in assigned]),
                        'assigned_quality_targets_at_or_below_025': sum(a['quality_target'] <= .25 for a in assigned),
                        'assigned_positive_own_logit_direction': sum(a['negative_own_logit_derivative_scaled'] > 0 for a in assigned)}
        result = {'schema': 'r115-saved-output-native-assignment-results-v1', 'status': 'completed',
            'protocol_sha256': freeze['protocol_sha256'], 'cohort_sha256': freeze['cohort_sha256'], 'runner_sha256': freeze['runner_sha256'],
            'counters': counters, 'elapsed_image_loop_seconds': time.perf_counter() - started,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'groups': groups, 'suppression_pair': pair_rows, 'native_numpy_checks': checks,
            'rng_unchanged': True, 'automatic_promotion': False, 'limits': protocol['limits'],
            'artifacts': {name: sha(args.output / name) for name in ('assignment-arrays.npz', 'all-reference-assignments.json.gz', 'highlighted-probes.json.gz')}}
        save(args.output / 'results.json', result, True); progress('completed')
        print(encode({'status': 'completed', 'counters': counters, 'groups': groups, 'elapsed_seconds': result['elapsed_image_loop_seconds']}).decode())
    except BaseException as error:
        progress('failed', error_type=type(error).__name__, error=str(error)); raise
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    for item in ('repo', 'evidence', 'models', 'images', 'native', 'inspector', 'output'):
        parser.add_argument('--' + item, type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo / 'scripts'))
    import audit_native_quality_r106 as old
    import analyze_training_label_return_r114 as review
    (prepare if args.action == 'prepare' else run)(args)
