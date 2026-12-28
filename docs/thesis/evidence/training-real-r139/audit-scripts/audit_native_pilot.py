"""Independent R139 actual CPU trace audit and one bank-input replay.

No producer verifier or native trainer/model is imported. NumPy/OpenCV only
reconstruct the recorded bank input and targets from source bytes/parameters.
"""
import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--work', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
root, work = args.root.resolve(), args.work.resolve()
checks = Counter()

def need(ok, category):
    if not ok:
        raise AssertionError(category)
    checks[category] += 1

def encoded(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(v):
    return hashlib.sha256(encoded(v)).hexdigest()

def read(path):
    return json.loads(path.read_text())

def permute(ids, fields):
    result = list(ids)
    random.Random(int(digest(fields), 16)).shuffle(result)
    return result

def flatten(v):
    for x in v:
        if isinstance(x, list):
            yield from flatten(x)
        else:
            yield x

def float32_hash(values):
    values = list(flatten(values))
    return hashlib.sha256(struct.pack('<' + 'f' * len(values), *values)).hexdigest()

plan = read(work / 'staging.json')
need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == plan['source'], 'source_revision')
for name, checksum in plan['source_files_sha256'].items():
    need(sha(root / name) == checksum, 'source_closure_bytes')
s = plan['slot_schedule']
base, empty = s['base_image_ids'], s['empty_image_ids']
need(len(base) == len(set(base)) == 142 and len(empty) == len(set(empty)) == 13 and set(empty) <= set(base), 'base_inventory')
need(s['union_image_ids'] == sorted(base + ['frame_0127']), 'union143_inventory')
nonempty = sorted(set(base) - set(empty))
omissions = permute(nonempty, {'domain': 'r139/omission-order-v1', 'seed': 47, 'image_ids': nonempty})
need(omissions == s['omission_order'], 'independent_omission_order')
order = permute(base, {'domain': 'r139/base-order-v1', 'seed': 47, 'epoch': 1, 'base_image_ids': base})
omitted = omissions[0]
planned = {'reference': order, 'candidate': ['frame_0127' if i == omitted else i for i in order]}
need(omitted not in empty and digest(order) == s['per_pass'][0]['base_order_sha256'], 'independent_first_order')
need(digest({k: v for k, v in s.items() if k != 'sha256'}) == s['sha256'], 'schedule_binding')
updates, previous = [], -1
for i in range(36):
    accumulation = max(1, round(Fraction(1) + Fraction(i * 15, 108)))
    if i - previous >= accumulation:
        updates.append(i)
        previous = i
need(updates == [0, 1, 2, 3, 5, 7, 9, 12, 15, 19, 23, 28, 34], 'independent_update_indices')

receipts, traces, outcomes, bank = {}, {}, {}, None
for role in ('reference', 'candidate'):
    folder = work / ('cpu-pilot-' + role)
    r = receipts[role] = read(folder / 'receipt.json')
    need(r['status'] == 'pilot-complete' and r['role'] == role and r['mode'] == 'cpu-pilot', 'complete_cpu_receipt')
    need(r['source'] == plan['source'] and r['staging_sha256'] == sha(work / 'staging.json'), 'receipt_source_staging')
    need(r['recipe']['epochs'] == 200 and r['recipe']['batch'] == 4 and r['recipe']['imgsz'] == 320 and r['recipe']['degrees'] == 0, 'unchanged_full_recipe_horizon')
    need(r['epochs'] == [1] and r['images'] == 142 and r['batches'] == 36 and r['steps'] == 13 and r['optimizer_batch_indices'] == updates, 'actual_full_pass_budget')
    need(r['updated'] is True and r['model_forward_calls'] == {'train_model': 36, 'ema_validation_model': 3}, 'actual_forwards_and_updates')
    need(r['initial_state_sha256'] == r['construction_state_sha256'], 'setup_preserves_initial_tensors')
    need(sha(folder / 'consumed-batches.jsonl') == r['consumed_batches_sha256'], 'consumed_trace_binding')
    for name, checksum in r['artifacts'].items():
        need(sha(folder / name) == checksum, 'saved_native_artifact_bytes')
    labels = {}
    for entry in plan['roles'][role]:
        path = work / 'datasets' / role / entry['label']
        need(sha(path) == entry['label_sha256'], 'staged_txt_bytes')
        rows = [[float(v) for v in line.split()] for line in path.read_text().splitlines() if line.strip()]
        need(all(len(row) == 11 and row[0] == 0 for row in rows), 'source_pose_shape')
        for row in rows:
            for point in (row[5:8], row[8:11]):
                need(point[2] > 0 or point == [0, 0, 0], 'canonical_source_unknown_points')
        labels[entry['id']] = rows
    batches = traces[role] = [json.loads(line) for line in (folder / 'consumed-batches.jsonl').open()]
    need(len(batches) == 36 and [i for b in batches for i in b['image_ids']] == planned[role], 'actual_slot_order')
    need(len(batches[-1]['image_ids']) == 2, 'actual_final_two_image_batch')
    exposure = Counter(i for b in batches for i in b['image_ids'])
    need(all(exposure[i] == 1 for i in empty) and exposure['frame_0127'] == int(role == 'candidate'), 'empty_and_new_photo_exposure')
    counts = Counter()
    prev_global = prev_private = None
    for index, batch in enumerate(batches):
        ids = batch['image_ids']
        need(batch['batch_index'] == index and batch['epoch'] == 1, 'contiguous_batch_identity')
        need(set(ids) == set(batch['images_by_image']) == set(batch['labels_by_image']) and len(batch['target_trace']) == len(batch['augmentation_trace']) == len(ids), 'trace_membership')
        for offset, (identity, t, a) in enumerate(zip(ids, batch['target_trace'], batch['augmentation_trace'])):
            raw = labels[identity]
            source_v = [[row[7], row[10]] for row in raw]
            need(identity == t['image_id'] == a['image_id'] and a['image_index'] == index * 4 + offset, 'consumed_identity_binding')
            need(t['source_rows'] == len(raw) and t['source_visibility'] == source_v, 'exact_txt_visibility_row_order')
            kept, dropped = t['retained_source_rows_zero_based'], t['dropped_source_rows_zero_based']
            need(sorted(kept + dropped) == list(range(len(raw))) and not set(kept) & set(dropped) and kept == sorted(kept), 'complete_source_row_partition')
            av, flip_order = t['affine_visibility_all_source_rows'], t['flip_slot_order']
            need(len(av) == len(raw) and sorted(flip_order) == [0, 1], 'affine_and_flip_shape')
            for before, after in zip(source_v, av):
                need(len(after) == 2 and all(y == 0 or y == x for x, y in zip(before, after)), 'unknown_corner_never_invented')
            expected_v = [[av[i][j] for j in flip_order] for i in kept]
            need(t['final_visibility'] == expected_v, 'retained_and_flipped_visibility')
            desc = batch['labels_by_image'][identity]
            for name, shape in [('cls', [len(kept), 1]), ('bboxes', [len(kept), 4]), ('keypoints', [len(kept), 2, 3])]:
                need(desc[name]['shape'] == shape and desc[name]['dtype'] == 'torch.float32' and t['final_tensor_sha256'][name] == desc[name]['sha256'], 'target_tensor_descriptor_binding')
            need(len(a['albumentations']) == 1, 'single_private_augmentation_call')
            event = a['albumentations'][0]
            need(event['process_initial_seed'] == 47 and (prev_private is None or prev_private == event['before']), 'private_rng_continuity')
            prev_private = event['after']
            need(prev_global is None or prev_global == a['global_before'], 'global_rng_continuity')
            prev_global = a['global_after']
            draws = [d for d in a['native_draws'] if d['owner'] == 'RandomPerspective' and d['line'] == 1155]
            need(len(draws) == 1 and draws[0]['value'] == 0 and draws[0]['args'] == [0, 0], 'actual_zero_added_rotation')
            counts.update(source_rows=len(raw), retained_rows=len(kept), filtered_rows=len(dropped),
                          source_known=sum(v > 0 for pair in source_v for v in pair), final_known=sum(v > 0 for pair in expected_v for v in pair))
            if identity == 'frame_0127':
                need(t['final_targets'] is not None, 'bank_full_numeric_targets')
                for name, values in t['final_targets'].items():
                    need(float32_hash(values) == desc[name]['sha256'], 'bank_numeric_json_rehash')
                need(Counter(sum(v > 0 for v in pair) for pair in source_v) == Counter({2: 33, 1: 10}), 'bank_source_corner_groups')
                bank = dict(batch_index=index, global_slot=index * 4 + offset, source_rows=len(raw), retained_rows=len(kept), dropped_rows=len(dropped),
                            final_known=sum(v > 0 for pair in expected_v for v in pair), final_unknown=sum(v == 0 for pair in expected_v for v in pair),
                            tensor=batch['images_by_image'][identity], target=t, augmentation=a, raw=raw)
    native = r['slot_sampling']['native_loader']
    need(native['staged_images'] == 143 and sorted(native['staged_image_ids']) == s['union_image_ids'] and native['rectangular_batch_shape'] == [192, 320] and native['workers'] == 0, 'actual_native_union_loader')
    need(r['slot_sampling']['per_image'] == {i: exposure[i] for i in s['union_image_ids']}, 'actual_exposure_receipt')
    outcomes[role] = dict(images=142, batches=36, updates=13, training_forwards=36, validation_forwards=3,
                         targets=dict(counts), elapsed_seconds=r['elapsed_seconds'], receipt_sha256=sha(folder / 'receipt.json'))

need(receipts['reference']['runtime'] == receipts['candidate']['runtime'], 'paired_runtime_identity')
need(receipts['reference']['initial_state_sha256'] == receipts['candidate']['initial_state_sha256'], 'paired_initial_tensors')
shared = substitutions = 0
for old, new in zip(traces['reference'], traces['candidate']):
    changed = False
    for offset, (a, b) in enumerate(zip(old['augmentation_trace'], new['augmentation_trace'])):
        old_id, new_id = old['image_ids'][offset], new['image_ids'][offset]
        left, right = deepcopy(a), deepcopy(b)
        if old_id != new_id:
            need(old_id == omitted and new_id == 'frame_0127', 'only_predeclared_substitution')
            for item in (left, right):
                item['image_id'] = '<declared source difference>'
                item['source_image']['sha256'] = '<declared source difference>'
                item['source_labels_sha256'] = '<declared source difference>'
            substitutions += 1
            changed = True
        else:
            need(old['images_by_image'][old_id] == new['images_by_image'][new_id] and old['labels_by_image'][old_id] == new['labels_by_image'][new_id] and old['target_trace'][offset] == new['target_trace'][offset], 'exact_shared_pixels_targets_and_row_maps')
            shared += 1
        need(left == right, 'all_augmentation_controls_paired')
    if not changed:
        need(old['image_tensor'] == new['image_tensor'] and old['consumed_tensor_sha256'] == new['consumed_tensor_sha256'], 'exact_untreated_batch_tensors')
need(shared == 141 and substitutions == 1, 'paired_exposure_counts')

import numpy as np
import cv2
t, a = bank['target'], bank['augmentation']
raw = np.asarray(bank['raw'], dtype=np.float32)
h, w, _ = a['source_image']['shape']
outw, outh = t['output_size']
matrix = np.asarray(t['affine_matrix'], dtype=np.float32)
points = raw[:, 5:].reshape(-1, 2, 3).copy()
points[..., 0] *= w
points[..., 1] *= h
xy = np.ones((len(raw) * 2, 3), dtype=np.float32)
xy[:, :2] = points[..., :2].reshape(-1, 2)
xy = xy @ matrix.T
xy = xy[:, :2] / xy[:, 2:3]
visible = points[..., 2].reshape(-1, 1).copy()
outside = (xy[:, 0] < 0) | (xy[:, 0] > outw) | (xy[:, 1] < 0) | (xy[:, 1] > outh)
visible[outside] = 0
points = np.concatenate([xy, visible], axis=-1).reshape(-1, 2, 3)
points[..., 0] = points[..., 0].clip(0, outw)
points[..., 1] = points[..., 1].clip(0, outh)
for event in t['flip_events']:
    if event['applied']:
        coordinate, extent = (0, outw) if event['direction'] == 'horizontal' else (1, outh)
        points[..., coordinate] = extent - points[..., coordinate]
        points = points[:, event['slot_order']]
points = points[t['retained_source_rows_zero_based']]
points[..., 0] /= outw
points[..., 1] /= outh
need(np.array_equal(points, np.asarray(t['final_targets']['keypoints'], dtype=np.float32)), 'independent_bank_numeric_keypoint_reconstruction')
image_path = work / 'datasets/candidate/images/train/frame_0127.jpg'
need(sha(image_path) == plan['bank_manifest']['records'][0]['image_sha256'], 'bank_original_jpeg_bytes')
image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
need(image.shape == (720, 1280, 3), 'bank_original_shape')
image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
need(hashlib.sha256(image.tobytes()).hexdigest() == a['source_image']['sha256'], 'independent_bank_decoded_source_pixels')
image = cv2.warpAffine(image, matrix[:2], dsize=(outw, outh), borderValue=(114, 114, 114, 114))
need(not any(v['applied'] for v in a['albumentations'][0]['applied_params']), 'bank_private_noop_for_replay')
gains = np.asarray(next(d for d in a['native_draws'] if d['owner'] == 'RandomHSV')['value']['values']) * [.01, .2, .2]
x = np.arange(256, dtype=np.float64)
luts = [((x + gains[0] * 180) % 180).astype(np.uint8), np.clip(x * (gains[1] + 1), 0, 255).astype(np.uint8), np.clip(x * (gains[2] + 1), 0, 255).astype(np.uint8)]
luts[1][0] = 0
channels = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
image = cv2.cvtColor(cv2.merge(tuple(cv2.LUT(c, lut) for c, lut in zip(channels, luts))), cv2.COLOR_HSV2BGR)
for event in t['flip_events']:
    if event['applied']:
        image = np.flip(image, 1 if event['direction'] == 'horizontal' else 0)
tensor = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)).astype(np.float32) / np.float32(255)
need(hashlib.sha256(tensor.tobytes()).hexdigest() == bank['tensor']['sha256'], 'independent_bank_consumed_pixel_tensor_replay')
del bank['target'], bank['augmentation'], bank['raw']
report = dict(schema='r139-independent-native-pilot-audit-v1', status='pass', source=plan['source'],
              staging_sha256=sha(work / 'staging.json'), work=str(work), checks_passed=sum(checks.values()),
              check_categories=dict(sorted(checks.items())), actual_cpu_pilots=outcomes, shared_images=shared,
              substitutions=substitutions, omitted_old_photo=omitted, new_bank=bank,
              audit_execution=dict(native_trainer_imported=False, model_forwards=0, optimizer_updates=0, bank_pixel_replays=1, gpu_executed=False),
              limits=['CPU size320 one-pass engineering evidence only; no detection comparison.', 'GPU and 200-pass arms remain unexecuted in these artifacts.', 'One assistant-reviewed photo; not human adjudicated.'])
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
