"""Replay authenticated R139 pilot box/corner geometry with NumPy; no images or models.

Only four inspected, pure NumPy functions are AST-extracted from the authenticated
official Ultralytics wheel. Neither Ultralytics nor PyTorch/OpenCV is imported.
The replay is a label-geometry audit, not a training or recognition experiment.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np

ARCHIVE_SHA = '158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076'
WHEEL_SHA = '11b90b26fa30f878807b0b8c4ed1870eb3c54e7e876a17a936bd92065a7e743b'
AUGMENT_SHA = '802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3'
OPS_SHA = '499672757c9463187ce2b354585a9ada28325e57178f4bc3307d9548bd552089'
INSTANCE_SHA = 'ebc8b6337f4636c1457473c079d007693b3d8766c4891e2b5dd521c22c2e5527'

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive', type=Path, required=True)
p.add_argument('--wheel', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
checks = Counter()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def need(value, category):
    if not value:
        raise AssertionError(category)
    checks[category] += 1


def extract(source, class_name, method):
    tree = ast.parse(source)
    if class_name is not None:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == method)
    node.decorator_list = []
    mod = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = {'np': np, 'empty_like': np.empty_like}
    exec(compile(mod, '<authenticated-native-pure-numpy-method>', 'exec'), namespace)
    return namespace[method]


archive_raw, wheel_raw = a.archive.read_bytes(), a.wheel.read_bytes()
need(sha(archive_raw) == ARCHIVE_SHA, 'original_archive_sha256')
need(sha(wheel_raw) == WHEEL_SHA, 'official_pinned_wheel_sha256')
with zipfile.ZipFile(io.BytesIO(wheel_raw)) as wheel:
    native = {name: wheel.read('ultralytics/' + name).decode() for name in
              ('data/augment.py', 'utils/ops.py', 'utils/instance.py')}
need(sha(native['data/augment.py'].encode()) == AUGMENT_SHA, 'recorded_native_augment_sha256')
need(sha(native['utils/ops.py'].encode()) == OPS_SHA, 'native_coordinate_helper_sha256')
need(sha(native['utils/instance.py'].encode()) == INSTANCE_SHA, 'native_instance_source_sha256')
apply_bboxes = extract(native['data/augment.py'], 'RandomPerspective', 'apply_bboxes')
apply_keypoints = extract(native['data/augment.py'], 'RandomPerspective', 'apply_keypoints')
box_candidates = extract(native['data/augment.py'], 'RandomPerspective', 'box_candidates')
xywh2xyxy = extract(native['utils/ops.py'], None, 'xywh2xyxy')
rp = SimpleNamespace(perspective=0.0)


def matrix_from_draws(aug, output_size):
    draws = {event['line']: event['value'] for event in aug['native_draws']
             if event['owner'] == 'RandomPerspective'}
    need(all(draws[line] == 0.0 for line in (1150, 1151, 1155, 1164, 1165)), 'recorded_affine_is_scale_translation_only')
    height, width, _ = aug['source_image']['shape']
    center = np.eye(3, dtype=np.float32)
    center[0, 2], center[1, 2] = -width / 2, -height / 2
    perspective, rotation, shear, translation = [np.eye(3, dtype=np.float32) for _ in range(4)]
    rotation[0, 0] = rotation[1, 1] = draws[1159]
    translation[0, 2] = draws[1170] * output_size[0]
    translation[1, 2] = draws[1171] * output_size[1]
    return translation @ shear @ rotation @ perspective @ center, draws[1159]


def geometry(raw, aug, target, output_size=None, wh_thr=2):
    height, width, _ = aug['source_image']['shape']
    size = target['output_size'] if output_size is None else output_size
    matrix, scale = matrix_from_draws(aug, size)
    if output_size is None:
        need(np.array_equal(matrix, np.asarray(target['affine_matrix'], dtype=np.float32)), 'affine_matrix_reconstructed_exactly')
        need(scale == target['scale'], 'affine_scale_matches_recorded_draw')
    boxes = xywh2xyxy(raw[:, 1:5])
    for index, multiplier in enumerate((width, height, width, height)):
        boxes[:, index] *= multiplier
    before_clip = apply_bboxes(rp, boxes, matrix)
    clipped = before_clip.copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, size[0])
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, size[1])
    scaled = boxes.copy()
    for index in range(4):
        scaled[:, index] *= scale
    mask = box_candidates(scaled.T, clipped.T, wh_thr=wh_thr)
    points = raw[:, 5:].reshape(-1, 2, 3).copy()
    points[..., 0] *= width
    points[..., 1] *= height
    affine_points = apply_keypoints(rp, points, matrix, tuple(size))
    w1, h1 = scaled[:, 2] - scaled[:, 0], scaled[:, 3] - scaled[:, 1]
    w2, h2 = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
    area = w2 * h2 / (w1 * h1 + 1e-16)
    aspect = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
    gates = np.stack((w2 > wh_thr, h2 > wh_thr, area > .1, aspect < 100), axis=1)
    need(np.array_equal(mask, gates.all(axis=1)), 'native_predicate_decomposition')
    details = []
    for index in range(len(raw)):
        details.append({'source_row_one_based': index + 1, 'retained': bool(mask[index]),
            'source_known_corners': int((raw[index, [7, 10]] > 0).sum()),
            'preclip_xyxy': before_clip[index].tolist(), 'clipped_xyxy': clipped[index].tolist(),
            'clipped_width': float(w2[index]), 'clipped_height': float(h2[index]),
            'area_ratio': float(area[index]), 'aspect_ratio': float(aspect[index]),
            'failed_conditions': [condition for condition, passed in zip(
                ('width_gt_2px' if wh_thr == 2 else 'width_gt_8px',
                 'height_gt_2px' if wh_thr == 2 else 'height_gt_8px',
                 'area_ratio_gt_0.1', 'aspect_ratio_lt_100'), gates[index]) if not passed],
            'affine_known_corners_before_box_filter': int((affine_points[index, :, 2] > 0).sum()),
            'clipped_sides': [side for side, clipped_side in zip(('left', 'top', 'right', 'bottom'),
                (before_clip[index, 0] < 0, before_clip[index, 1] < 0,
                 before_clip[index, 2] > size[0], before_clip[index, 3] > size[1])) if clipped_side]})
    return {'mask': mask, 'affine_visibility': affine_points[..., 2], 'rows': details,
            'matrix': matrix.tolist(), 'output_size': list(size)}


with zipfile.ZipFile(io.BytesIO(archive_raw)) as archive:
    staging = json.loads(archive.read('staging.json'))
    records, all_replay = {}, {}
    for role in ('reference', 'candidate'):
        source = {entry['id']: np.asarray([[float(x) for x in line.split()] for line in
                  archive.read('datasets/' + role + '/' + entry['label']).decode().splitlines()],
                  dtype=np.float32).reshape(-1, 11)
                  for entry in staging['roles'][role] if entry['split'] == 'train'}
        for mode in ('cpu-pilot', 'gpu-pilot'):
            name = mode + '-' + role
            receipt = json.loads(archive.read(name + '/receipt.json'))
            need(receipt['runtime']['native']['data/augment.py'] == AUGMENT_SHA,
                 'replay_native_source_bound_to_actual_receipt')
            need(receipt['runtime']['packages']['numpy'] == '2.4.6', 'recorded_colab_numpy_version')
            trace = [json.loads(line) for line in archive.read(name + '/consumed-batches.jsonl').splitlines()]
            records[name], all_replay[name] = {}, {}
            for batch in trace:
                for identity, aug, target in zip(batch['image_ids'], batch['augmentation_trace'], batch['target_trace'], strict=True):
                    replay = geometry(source[identity], aug, target)
                    need(np.flatnonzero(replay['mask']).tolist() == target['retained_source_rows_zero_based'], 'native_retained_rows_exact')
                    need(np.flatnonzero(~replay['mask']).tolist() == target['dropped_source_rows_zero_based'], 'native_dropped_rows_exact')
                    recorded_visibility = np.asarray(target['affine_visibility_all_source_rows'], dtype=np.float32).reshape(-1, 2)
                    need(np.array_equal(replay['affine_visibility'], recorded_visibility), 'all_source_affine_corner_visibility_exact')
                    final_visibility = replay['affine_visibility'][replay['mask']][:, target['flip_slot_order']]
                    need(np.array_equal(final_visibility, np.asarray(target['final_visibility'], dtype=np.float32).reshape(-1, 2)),
                         'all_final_corner_visibility_exact')
                    records[name][identity] = (source[identity], aug, target)
                    all_replay[name][identity] = replay

    comparisons = {}
    for role in ('reference', 'candidate'):
        changes, modes = [], ('cpu-pilot-' + role, 'gpu-pilot-' + role)
        reason_counts = Counter()
        for identity in all_replay[modes[0]]:
            cpu, gpu = (all_replay[mode][identity] for mode in modes)
            left, right = (records[mode][identity] for mode in modes)
            need(left[1]['native_draws'] == right[1]['native_draws'], 'all_native_draws_equal_between_cpu_gpu')
            need(np.array_equal(left[0], right[0]), 'source_label_arrays_equal_between_cpu_gpu')
            need(left[1]['source_image']['shape'] == [180, 320, 3] and
                 right[1]['source_image']['shape'] == [720, 1280, 3] and
                 cpu['output_size'] == [320, 192] and gpu['output_size'] == [1280, 736], 'observed_resolution_and_canvas_dimensions')
            disagreements = np.flatnonzero(cpu['mask'] != gpu['mask'])
            if not len(disagreements):
                continue
            # Numerical intervention on LABEL GEOMETRY only: same GPU source, same
            # recorded random draws, output height changed from 736 to 768 (=192*4).
            # This holds source resolution fixed while reproducing the CPU canvas
            # aspect ratio. No image, model, loss, optimizer or recognition run.
            padded = geometry(*right, output_size=[1280, 768])
            padded_threshold_8 = geometry(*right, output_size=[1280, 768], wh_thr=8)
            need(np.array_equal(padded_threshold_8['mask'], cpu['mask']), 'cpu_filter_reproduced_by_scaled_canvas_and_pixel_threshold')
            for index in disagreements:
                c, g, pad = cpu['rows'][index], gpu['rows'][index], padded['rows'][index]
                if not c['retained'] and g['retained']:
                    need(pad['retained'] and all(f in ('width_gt_2px', 'height_gt_2px') for f in c['failed_conditions']),
                         'cpu_only_drop_is_fixed_pixel_size_gate')
                    reason = 'CPU fixed 2-pixel width/height gate; retained with same relative canvas at GPU scale'
                else:
                    need(pad['retained'], 'gpu_only_drop_reversed_by_canvas_height_intervention')
                    reason = 'GPU clipping geometry; retained when only its output canvas height changes 736 to 768 with the same normalized draws'
                reason_counts[reason] += 1
                changes.append({'image_id': identity, 'source_row_one_based': int(index) + 1,
                    'cpu': c, 'gpu': g, 'gpu_counterfactual_canvas_1280x768': pad,
                    'gpu_counterfactual_canvas_1280x768_threshold8_retained': bool(padded_threshold_8['mask'][index]),
                    'attribution': reason})
        comparisons[role] = {'changed_source_rows': changes, 'cause_counts': dict(reason_counts)}

need(comparisons['reference'] == comparisons['candidate'], 'same_cross_resolution_changed_rows_and_causes_in_both_arms')
report = {'schema': 'r140-native-affine-retention-label-replay-v1', 'status': 'pass',
    'archive_sha256': ARCHIVE_SHA, 'official_pinned_wheel_sha256': WHEEL_SHA,
    'native_source_sha256': {'data/augment.py': AUGMENT_SHA, 'utils/ops.py': OPS_SHA, 'utils/instance.py': INSTANCE_SHA},
    'local_numpy_version': np.__version__, 'colab_recorded_numpy_version': '2.4.6',
    'checks_passed': sum(checks.values()), 'check_categories': dict(sorted(checks.items())),
    'replayed_runs': {name: {'source_images': len(replay), 'source_rows': sum(len(r['mask']) for r in replay.values()),
       'retained_rows': sum(int(r['mask'].sum()) for r in replay.values()),
       'dropped_rows': sum(int((~r['mask']).sum()) for r in replay.values()),
       'all_masks_and_affine_visibility_match_exactly': True} for name, replay in all_replay.items()},
    'comparisons': comparisons,
    'scope': {'original_pixels_loaded': False, 'torch_or_ultralytics_imported': False,
              'model_forwards': 0, 'optimizer_updates': 0, 'new_training_or_recognition_experiment': False,
              'counterfactual': 'Label geometry only; no training recipe or archived evidence modified.'},
    'interpretation': [
        'All observed retain/drop decisions and all source/final known-corner masks replay exactly from source labels, recorded draws and pinned native geometry.',
        'The 17 retention disagreements are five CPU-only losses through the absolute two-pixel size test and twelve GPU-only losses reversed by the larger relative rectangular canvas.',
        'This establishes the computational target-filter mechanism for these returned first-pass rows, not a recognition effect or a reason to change the locked treatment.',
        'Source rows and known-corner masks do not measure effective positive-anchor assignment, gradient magnitude or learned accuracy.'
    ]}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
print(json.dumps({'status': report['status'], 'checks_passed': report['checks_passed'],
                  'runs': report['replayed_runs'], 'cause_counts': comparisons['reference']['cause_counts'],
                  'output': str(a.output)}, indent=2))
