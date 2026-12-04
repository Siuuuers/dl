#!/usr/bin/env python3
"""Regenerate exactly the frozen R116/R117 TRAIN tensors, without loading a detector.

All 142 sources, all 36 batch descriptors and all 142 affine/visibility records
must match. The seven selected full batches are copied to portable NPZ files.
Any mismatch stops this preparation; there is no seed or sample substitution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import resource
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
PROTOCOL_SHA = '69e6cda8f291af46ff92d450650845c2a907695a5519f5a849a67974c109cf4d'
EXPECTED_BATCHES = [3, 10, 16, 19, 20, 21, 29]
TENSOR_KEYS = ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints')


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(value))


def exact_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        need(sha(target) == sha(source), 'Different existing bytes preserved: ' + str(target))
    else:
        shutil.copyfile(source, target)


def desc(value):
    value = np.ascontiguousarray(value)
    return {'dtype': str(value.dtype), 'shape': list(value.shape),
            'sha256': hashlib.sha256(value.tobytes()).hexdigest()}


def filedesc(path):
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}


def available_memory():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def normalize_transform_repr(value):
    return re.sub(r' at 0x[0-9a-fA-F]+', '', value)


def prepare(args):
    started = time.monotonic()
    need(not (args.output / 'preparation-intent.json').exists(), 'Existing preparation preserved; no automatic replay')
    need(sha(args.protocol) == PROTOCOL_SHA, 'Frozen R117 protocol differs')
    protocol = read(args.protocol)
    need([r['batch_index'] for r in protocol['selected_batches']] == EXPECTED_BATCHES,
         'Frozen selected batches differ')
    for name, key in [('protocol.json', 'r116_protocol_sha256'),
                      ('input-validation.json', 'r116_input_validation_sha256'),
                      ('geometry-coverage.json', 'r116_geometry_coverage_sha256')]:
        need(sha(args.legacy / name) == protocol['sources'][key], 'Frozen R116 file differs: ' + name)
    need(sha(args.repo / 'scripts/probe_training_assignment_r116.py') ==
         protocol['sources']['r116_runner_sha256'], 'R116 runner bytes differ')
    thin_audit_path = args.protocol.parent / 'augmentation-audit.json'
    need(sha(thin_audit_path) == protocol['sources']['augmentation_audit_sha256'], 'R117 affine audit differs')
    thin_audit = read(thin_audit_path)
    prior = read(args.legacy / 'input-validation.json')
    old_protocol = read(args.legacy / 'protocol.json')
    recovery = read(args.output / 'byte-recovery.json')
    need(recovery['status'] == 'passed' and recovery['checkpoint_deserialization_performed'] is False,
         'Byte recovery prerequisite absent')
    stage = read(args.r113 / 'staging.json')
    recipe = stage['recipe']['settings']
    need(recipe == old_protocol['recipe'] == protocol['recipe'], 'Frozen native recipe differs')
    need(available_memory() >= protocol['resource_budget']['minimum_available_memory_bytes'],
         'Available memory below frozen budget')

    import torch
    denied_load_attempts = []
    def deny_checkpoint_load(*a, **kw):
        denied_load_attempts.append('torch.load')
        raise RuntimeError('Checkpoint deserialization is forbidden during input preparation')
    torch.load = deny_checkpoint_load
    torch.serialization.load = deny_checkpoint_load
    import probe_training_assignment_r116 as legacy
    legacy.runtime()
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset, build_dataloader
    from ultralytics.data.augment import RandomPerspective, RandomFlip
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.utils.torch_utils import init_seeds

    source_args = SimpleNamespace(evidence=args.r113, repo=args.repo, models=args.work / 'models')
    sources = legacy.source_inventory(source_args)
    expected_sources = old_protocol['sources']
    need(set(sources) == set(expected_sources), 'Pinned source inventory names differ')
    need(all((d['bytes'], d['sha256']) == (expected_sources[k]['bytes'], expected_sources[k]['sha256'])
             for k, d in sources.items()), 'Pinned native/helper/checkpoint bytes differ')
    environment = {'python': sys.version, 'executable': sys.executable,
                   'packages': {k: metadata.version(k) for k in ['torch', 'ultralytics', 'numpy', 'opencv-python', 'pillow']},
                   'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
                   'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}
    exact_copy(args.legacy / 'protocol.json', args.output / 'r116-protocol.json')
    save(args.output / 'preparation-intent.json', {
        'schema': 'r120-frozen-input-materialization-intent-v1', 'protocol_sha256': PROTOCOL_SHA,
        'script_sha256': sha(__file__), 'byte_recovery_sha256': sha(args.output / 'byte-recovery.json'),
        'recipe': recipe, 'selected_batch_indices': EXPECTED_BATCHES, 'environment': environment,
        'sources': sources, 'all_sources_match_r116_by_name_size_sha256': True,
        'available_memory_bytes': available_memory(), 'checkpoint_load_guard_active': True,
        'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0,
        'paths': {k: str(getattr(args, k)) for k in ['repo', 'r113', 'originals', 'work', 'legacy', 'protocol', 'output']}})

    dataset = args.work / 'dataset'
    rows = [r for r in stage['roles']['candidate'] if r['split'] == 'train']
    need(len(rows) == 142, 'TRAIN source count differs')
    prior_sources = {r['id']: r for r in prior['source_images_and_labels']}
    verified, census, source_values, discovered_cohort = [], Counter(), {}, []
    for row in rows:
        image = (args.originals / row['image_source'] if row['source_kind'] == 'original'
                 else args.work / 'cache' / row['image_source'])
        label = args.r113 / 'datasets/candidate' / row['label']
        need(sha(image) == row['image_sha256'] and sha(label) == row['label_sha256'],
             'TRAIN bytes differ: ' + row['id'])
        values = np.asarray([list(map(float, line.split())) for line in label.read_text().splitlines()],
                            dtype=np.float32).reshape(-1, 11)
        known = (values[:, [7, 10]] > 0).sum(1)
        counts = np.bincount(known, minlength=3).tolist()
        census.update(known.tolist())
        expected = prior_sources[row['id']]
        need(all(expected[k] == v for k, v in row.items()) and expected['source_known_counts'] == counts,
             'Source staging record differs from R116: ' + row['id'])
        with Image.open(image) as im:
            width, height = im.size
        short = np.minimum(values[:, 3] * width, values[:, 4] * height)
        for i in np.flatnonzero((known == 1) & (short <= 12)):
            discovered_cohort.append((row['id'], int(i)))
        source_values[row['id']] = values
        for source, relative in [(image, row['image']), (label, row['label'])]:
            exact_copy(source, dataset / relative)
        verified.append({**row, 'actual_image_source': str(image), 'actual_label_source': str(label),
                         'source_known_counts': counts, 'source_dimensions_wh': [width, height]})
    need(census == {0: 136, 1: 465, 2: 3397}, 'TRAIN corner census differs')
    need(sorted(discovered_cohort) == sorted((r['image'], r['source_row_zero_based'])
                                           for r in protocol['source_cohort']['rows']), 'Thin source cohort differs')
    need(sum(not len(v) for v in source_values.values()) == 13, 'Source empty-photo count differs')
    cfg = get_cfg(overrides={**recipe, 'task': 'pose', 'mode': 'train', 'workers': 0, 'plots': False, 'verbose': False})
    need(dict(vars(cfg)) == prior['resolved_cfg'], 'Resolved loader configuration differs')
    data = {'names': {0: 'cassette_front'}, 'nc': 1, 'kpt_shape': [2, 3], 'flip_idx': [1, 0]}
    init_seeds(46, deterministic=True)
    ds = build_yolo_dataset(cfg, str(dataset / 'images/train'), 4, data, mode='train', stride=32)
    need(len(ds) == 142 and ds.augment and ds.rect, 'Native dataset contract differs')
    need(Counter(Path(p).stem for p in ds.im_files) == Counter(r['id'] for r in rows), 'Dataset identities differ')
    need(ds.batch_shapes.tolist() == prior['rectangular_batch_shapes'], 'Rectangular shapes differ')
    need(normalize_transform_repr(str(ds.transforms)) == normalize_transform_repr(prior['dataset_transform_repr']),
         'Native transform sequence differs')
    shuffle = bool(np.all(ds.batch_shapes == ds.batch_shapes[0]))
    need(shuffle == prior['shuffle'], 'Shuffle decision differs')
    loader = build_dataloader(ds, batch=4, workers=0, shuffle=shuffle, rank=-1,
                             drop_last=False, device=torch.device('cpu'))
    # The precise R113/R116 seed reset occurs after the loader is constructed.
    init_seeds(46, deterministic=True)
    observations, active = [], {}
    original_affine, original_keypoints = RandomPerspective.apply_instances, RandomPerspective.apply_keypoints
    original_candidates, original_flip = RandomPerspective.box_candidates, RandomFlip.apply_instances
    def observed_keypoints(self, keypoints, M, size):
        before = keypoints[..., 2].copy()
        result = original_keypoints(self, keypoints, M, size)
        after = result[..., 2].copy()
        need(not np.any((before == 0) & (after > 0)), 'Native augmentation invented a known corner')
        active.update(before=before, after=after)
        return result
    def observed_candidates(*a, **kw):
        result = original_candidates(*a, **kw)
        active['keep'] = result.copy()
        return result
    def observed_affine(self, labels, params=None):
        active.clear()
        identity = Path(labels['im_file']).stem
        result = original_affine(self, labels, params)
        before, after, keep = active['before'], active['after'], active['keep']
        need(np.array_equal(result['instances'].keypoints[..., 2], after[keep]), 'Retained visibility differs')
        observation = {'image': identity, 'source_rows': len(before),
                       'retained_source_rows_zero_based': np.flatnonzero(keep).tolist(),
                       'source_visibility': before.tolist(), 'affine_visibility_all_source_rows': after.tolist(),
                       'affine_matrix': params['M'].tolist(), 'scale': float(params['scale']),
                       'output_size': list(params['size'])}
        need(observation == prior['augmentation_audit'][len(observations)],
             'R116 affine/visibility record differs at image ' + identity)
        observations.append(observation)
        return result
    def observed_flip(self, labels, params=None):
        before = labels['instances'].keypoints[..., 2].copy()
        result = original_flip(self, labels, params)
        need(np.array_equal(np.sort(before, 1), np.sort(result['instances'].keypoints[..., 2], 1)),
             'Flip changed known-corner availability')
        return result
    RandomPerspective.apply_keypoints = observed_keypoints
    RandomPerspective.box_candidates = staticmethod(observed_candidates)
    RandomPerspective.apply_instances = observed_affine
    RandomFlip.apply_instances = observed_flip
    selected, pass_rows = [], []
    expected_selected = {r['batch_index']: r for r in protocol['selected_batches']}
    batches = args.work / 'batches'
    batches.mkdir(parents=True, exist_ok=True)
    try:
        for number, batch in enumerate(loader):
            batch = DetectionTrainer.preprocess_batch(SimpleNamespace(device=torch.device('cpu'), args=cfg), batch)
            ids = [Path(p).stem for p in batch['im_file']]
            arrays = {k: batch[k].cpu().numpy().copy() for k in TENSOR_KEYS}
            known = (arrays['keypoints'][..., 2] > 0).sum(-1)
            counts = np.bincount(arrays['batch_idx'].astype(int), minlength=len(ids))
            entry = {'batch_index': number, 'image_ids': ids, 'target_counts': counts.tolist(),
                     'known_corner_counts': np.bincount(known, minlength=3).tolist(),
                     'arrays': {k: desc(v) for k, v in arrays.items()}}
            need(number < len(prior['native_loader_pass']) and entry == prior['native_loader_pass'][number],
                 'R116 batch identity/tensors differ at batch ' + str(number))
            pass_rows.append(entry)
            if number in expected_selected:
                need(entry == expected_selected[number], 'R117 selected batch differs: ' + str(number))
                path = batches / f'batch-{number:03d}.npz'
                need(not path.exists(), 'Existing selected batch preserved: ' + str(path))
                np.savez_compressed(path, **arrays)
                with np.load(path, allow_pickle=False) as saved:
                    need(set(saved.files) == set(TENSOR_KEYS) and
                         {k: desc(saved[k]) for k in TENSOR_KEYS} == entry['arrays'], 'Saved batch readback differs')
                selected.append({**entry, 'file': path.name, 'file_bytes': path.stat().st_size, 'file_sha256': sha(path)})
                print('Verified and saved batch ' + str(number), flush=True)
    finally:
        RandomPerspective.apply_keypoints = original_keypoints
        RandomPerspective.box_candidates = staticmethod(original_candidates)
        RandomPerspective.apply_instances = original_affine
        RandomFlip.apply_instances = original_flip
    need(len(pass_rows) == 36 and len(observations) == 142, 'Native pass coverage differs')
    need(Counter(i for r in pass_rows for i in r['image_ids']) == Counter(r['id'] for r in rows), 'Pass exposure differs')
    need([r['batch_index'] for r in selected] == EXPECTED_BATCHES, 'Prescribed selected batches absent')
    need(observations == prior['augmentation_audit'] and pass_rows == prior['native_loader_pass'],
         'Complete pass equality failed')
    observation_by_image = {r['image']: r for r in observations}
    geometry_by_source = {r['source_id']: r for r in thin_audit['thin_source_rows']}
    mapped = []
    for row in protocol['source_cohort']['rows']:
        batch = pass_rows[row['traced_pass_batch_index']]
        image_index = batch['image_ids'].index(row['image'])
        need(image_index == row['traced_pass_image_index'], 'Thin image order differs')
        obs = observation_by_image[row['image']]
        source_row = row['source_row_zero_based']
        retained = obs['retained_source_rows_zero_based']
        survives = source_row in retained
        retained_row = retained.index(source_row) if survives else None
        one_known = survives and sum(v > 0 for v in obs['affine_visibility_all_source_rows'][source_row]) == 1
        need(survives == row['survives_native_affine'] and retained_row == row['retained_target_row_zero_based']
             and one_known == row['survives_as_one_known_target'], 'Thin source-to-retained mapping differs')
        global_row = sum(batch['target_counts'][:image_index]) + retained_row if survives else None
        geometry = geometry_by_source[row['source_id']]
        if survives:
            with np.load(batches / f"batch-{batch['batch_index']:03d}.npz", allow_pickle=False) as saved:
                need(int(saved['batch_idx'][global_row]) == image_index and
                     int((saved['keypoints'][global_row, :, 2] > 0).sum()) == 1,
                     'Materialized thin target position differs')
        else:
            box = geometry['reconstructed_bbox_after_clipping']
            need(box[3] - box[1] == 0 and geometry['reconstructed_bbox_before_clipping'][3] < 0,
                 'Previously audited dropped-row disposition differs')
        mapped.append({**row, 'batch_target_row_zero_based': global_row,
                       'source_visibility': obs['source_visibility'][source_row],
                       'affine_visibility': obs['affine_visibility_all_source_rows'][source_row],
                       'source_bbox_xyxy': geometry['source_bbox_xyxy'],
                       'reconstructed_bbox_before_clipping': geometry['reconstructed_bbox_before_clipping'],
                       'reconstructed_bbox_after_clipping': geometry['reconstructed_bbox_after_clipping'],
                       'drop_interpretation': geometry['drop_interpretation']})
    need(len(mapped) == 10 and sum(r['survives_as_one_known_target'] for r in mapped) == 8, 'Thin cohort accounting differs')
    groups = np.sum([r['known_corner_counts'] for r in selected], axis=0).tolist()
    need(groups == [26, 112, 769] and sum(groups) == 907, 'Full selected population differs')
    need(not denied_load_attempts, 'A checkpoint load was attempted')
    save(args.output / 'source-to-retained.json', {
        'schema': 'r120-exact-thin-source-to-retained-map-v1', 'status': 'passed', 'rows': mapped,
        'source_targets': 10, 'retained_one_known_targets': 8, 'dropped_targets': 2,
        'geometry_source_sha256': sha(thin_audit_path),
        'coordinate_note': 'Clipping extents copy the independently reconstructed R117 audit; all native R116 affine matrices, retained rows and visibility values have just reproduced exactly.',
        'dropped_rows_are_not_model_false_negatives': True})
    save(args.output / 'input-validation.json', {
        'schema': 'r120-exact-train-input-validation-v1', 'status': 'passed',
        'source_images_and_labels': verified, 'source_known_counts': dict(census), 'source_empty_photos': 13,
        'photos': 142, 'fronts': 3998, 'native_loader_pass': pass_rows, 'augmentation_audit': observations,
        'shuffle': shuffle, 'rectangular_batch_shapes': ds.batch_shapes.tolist(),
        'resolved_cfg': dict(vars(cfg)), 'dataset_transform_repr_without_addresses': normalize_transform_repr(str(ds.transforms)),
        'all_source_bytes_and_census_match_r116': True, 'all_36_batch_descriptors_match_r116': True,
        'all_180_tensor_descriptors_match_r116': True, 'all_142_affine_visibility_records_match_r116': True,
        'selected_7_full_batches_match_r117': True, 'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0})
    save(args.output / 'materialization.json', {
        'schema': 'r120-frozen-thin-input-materialization-v1', 'status': 'passed',
        'protocol_sha256': PROTOCOL_SHA, 'script_sha256': sha(__file__), 'environment': environment,
        'verified_source_images': 142, 'verified_source_labels': 142, 'verified_native_batches': 36,
        'verified_batch_array_descriptors': 180, 'verified_affine_visibility_records': 142,
        'verified_native_source_files': sum(k.startswith('native/') for k in sources),
        'verified_source_inventory_entries': len(sources), 'verified_checkpoint_files': 2,
        'selected_batch_indices': EXPECTED_BATCHES, 'selected_batches': selected,
        'selected_population': protocol['selected_population'], 'source_cohort': protocol['source_cohort'],
        'files': {name: filedesc(args.output / name) for name in
                  ['byte-recovery.json', 'preparation-intent.json', 'r116-protocol.json',
                   'input-validation.json', 'source-to-retained.json']},
        'portable_batch_path_contract': 'Resolve selected_batches[].file under --batches; every array is bound independently of the NPZ container.',
        'model_files': {role: {'file': role + '-last.pt', 'bytes': (args.work / 'models' / (role + '-last.pt')).stat().st_size,
                              'sha256': sha(args.work / 'models' / (role + '-last.pt'))} for role in protocol['roles']},
        'preparation_seconds': time.monotonic() - started,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'available_memory_after_bytes': available_memory(),
        'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0, 'optimizer_updates': 0,
        'checkpoint_load_attempts': denied_load_attempts, 'prepared_before_any_r120_detector_load': True})
    print(json.dumps({'status': 'passed', 'sources': 142, 'batches': 36, 'selected': EXPECTED_BATCHES,
                      'thin_retained': 8, 'thin_dropped': 2,
                      'materialization_sha256': sha(args.output / 'materialization.json')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['repo', 'r113', 'originals', 'work', 'legacy', 'protocol', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args)
    except Exception as exc:
        failure = args.output / 'preparation-failure.json'
        if not failure.exists():
            save(failure, {'schema': 'r120-input-preparation-failure-v1', 'status': 'failed',
                           'exception_type': type(exc).__name__, 'message': str(exc),
                           'script_sha256': sha(__file__), 'no_retry_or_substitution_performed': True,
                           'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0})
        raise


if __name__ == '__main__':
    main()
