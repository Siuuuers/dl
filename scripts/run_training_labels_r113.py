#!/usr/bin/env python3
"""Compare actual R104 training labels with the two-file R113 correction.

Both arms start from identical supplied epoch-173 tensors and retain the R104
200-epoch recipe, beta-two QFL, native normalization and inference policy.
The fixed final-epoch comparison uses the common R111 development reference.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import run_partial_classification_r51 as cohort
import run_one2one_background_r94 as historical
import run_training_label_comparison_r61 as shared
import rebuild_additional_front_pilot_r45 as util
import run_additional_front_pilot_r47 as r47
import audit_additional_front_pilot_r47_results as prior
from pose_checkpoint import get_recipe, PINNED_TRAINER_DEFAULTS, check_loaded_pose_model

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ('r113', 'r121-seed47')
PROFILE = 'r113'
PREFIX = 'baomai-training-labels-r113'
PROTOCOL_PATH = 'docs/thesis/evidence/training-labels-r113/protocol.json'
EXPERIMENT = 'training-labels-r113'
RECIPE_ID = 'paired-training-labels-r113-v1'
REFERENCE = 'data/reviews/fronts-2026-12-03-r111'
REFERENCE_SHA = '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
CURRENT_REFERENCE = 'data/reviews/fronts-2026-12-03-r116'
CURRENT_REFERENCE_SHA = 'db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d'
OVERLAY = 'data/reviews/training-fronts-2026-12-03-r113/manifest.json'
OVERLAY_SHA = 'ddfce8ed6c9d0cae43648739cbc5f19a25ff2280bbc0a58fed7bc513f16dfa97'
CHANGED_IMAGES = ('new_000041', 'new_000114')
ROLES = ('reference', 'candidate')
INITIALIZERS = {'reference': {'file': 'cassette_lower_epoch173.pt', 'sha256': cohort.INIT},
                'candidate': {'file': 'cassette_lower_epoch173.pt', 'sha256': cohort.INIT}}
need, digest, sha, checked = util.need, util.digest, util.sha, util.checked
encoded, put, save, read, rev = util.encoded, util.put, util.save, util.read, util.rev


def configure_profile(profile):
    """Select one published experiment; arbitrary seed/recipe overrides are absent."""
    global PROFILE, PREFIX, PROTOCOL_PATH, EXPERIMENT, RECIPE_ID
    need(profile in PROFILES, 'Unknown fixed training profile')
    PROFILE = profile
    if profile == 'r113':
        PREFIX = 'baomai-training-labels-r113'
        PROTOCOL_PATH = 'docs/thesis/evidence/training-labels-r113/protocol.json'
        EXPERIMENT = 'training-labels-r113'
        RECIPE_ID = 'paired-training-labels-r113-v1'
    else:
        PREFIX = 'baomai-training-seed-r121'
        PROTOCOL_PATH = 'docs/thesis/evidence/training-seed-r121/protocol.json'
        EXPERIMENT = 'training-seed-r121'
        RECIPE_ID = 'paired-training-labels-seed47-r121-v1'


def reference_specs():
    legacy = ('r111', REFERENCE, REFERENCE_SHA)
    if PROFILE == 'r113':
        return (legacy,)
    return (('r116', CURRENT_REFERENCE, CURRENT_REFERENCE_SHA), legacy)


def recipe():
    settings = {**get_recipe(cohort.RECIPE), 'epochs': 200, 'lr0': .001,
                'warmup_bias_lr': .001, 'save_period': -1}
    if PROFILE == 'r121-seed47':
        settings['seed'] = 47
    return settings


def expected_budget(photographs=142, settings=None):
    settings = settings or recipe()
    batch, epochs = settings['batch'], settings['epochs']
    nb = math.ceil(photographs / batch)
    warmup = round(min(settings['warmup_epochs'], max(epochs - 1, 0)) * nb)
    accumulate, last, indices = max(round(settings['nbs'] / batch), 1), -1, []
    for ni in range(nb * epochs):
        if ni < warmup:
            accumulate = max(1, round(1 + (settings['nbs'] / batch - 1) * ni / warmup))
        if ni - last >= accumulate:
            indices.append(ni)
            last = ni
    return dict(epochs=epochs, batch=batch, batches_per_epoch=nb, batches=nb * epochs,
                images=photographs * epochs, steps=len(indices), optimizer_batch_indices=indices,
                warmup_batches=warmup, ordinary_once_per_image_per_epoch=True)


def protocol():
    from quality_focal_r61 import CRITERION_CONTRACT, SPEC
    budget = expected_budget()
    need((budget['batches'], budget['steps'], budget['images']) == (7200, 463, 28400), 'Budget arithmetic changed')
    result = {'schema': 'training-labels-r113-protocol-v1',
        'question': 'Effect of the two frozen R113 TRAIN corrections under the established R104 recipe',
        'arms': {'reference': 'actual R104 TRAIN labels', 'candidate': 'R113 two-file TRAIN overlay'},
        'training_overlay': {'manifest': OVERLAY, 'sha256': OVERLAY_SHA, 'changed_images': list(CHANGED_IMAGES)},
        'initializers': INITIALIZERS, 'final_architecture': 'same scale-s nc1 kpt_shape[2,3] Pose26',
        'recipe': recipe(), 'native_resolved_defaults': PINNED_TRAINER_DEFAULTS,
        'loss': {**SPEC, 'control_beta': 2, 'candidate_beta': 2}, 'criterion_contract': CRITERION_CONTRACT,
        'cohort': {'training_photos': 142, 'fronts_by_role': {'reference': 3999, 'candidate': 3998}, 'known_corners': 7259, 'empty_photos': 13,
                   'development_photos': 20, 'native_validation_reference': 'supplied664'},
        'per_arm_budget': budget, 'precision': 'FP32', 'single_gpu': True,
        'paired_consumed_image_tensors_required': True, 'identical_initial_states_required': True,
        'paired_labels': 'All unaffected image label tensors must agree. Only the two frozen TRAIN images may differ. Both complete label traces are retained.',
        'checkpoint_selection': 'fixed_final_epoch_200_native_EMA_last_pt',
        'cpu_prefix': {'imgsz': 320, 'batch': 2, 'consumed_batches': 2, 'both_label_arms': True,
                       'not_a_full_resolution_or_recognition_result': True},
        'gpu_prefix': {'imgsz': 1280, 'batch': 4, 'consumed_batches': 4, 'both_label_arms': True},
        'evaluation': {'primary_reference': 'r111', 'fronts': 666, 'complete_pairs': 583,
            'heads': ['one2many', 'one2one'], 'primary_head': 'one2one', 'views': ['original'],
            'confidence_strictly_greater_than': .25, 'matching_iou_at_least': .50,
            'endpoint_confidence_at_least': .50, 'complete_pair_denominator_includes_misses_and_unusable_pairs': True,
            'native_one2many_nms_iou': .70, 'native_one2many_score_floor': .001,
            'one2many_postclip_prepass_iou': .70, 'both_heads_postclip_nms_iou_strictly_greater_than': .50,
            'native_one2one': 'top300_no_ordinary_NMS', 'maximum_native_outputs': 300,
            'preprocessing': 'unfused FP32 native LetterBox1280 auto stride32 scaleupFalse RGB/255 736x1280'},
        'automatic_promotion': False, 'development_only': True,
        'convergence_or_random_initialization_claim': False, 'label_changes': True,
        'schedule_rationale': 'Preserve the completed R104 200-epoch recipe. Fresh optimization from the same supplied checkpoint in both arms, not random initialization or historical optimizer continuation.',
        'anticipated_t4_training_minutes_per_arm': [105, 120], 'anticipated_t4_pair_hours': [3.5, 4.0]}
    if PROFILE == 'r121-seed47':
        result.update(
            schema='training-seed-r121-protocol-v1', profile=PROFILE, experiment=EXPERIMENT,
            question='Repeatability of the two frozen TRAIN annotation corrections under fixed seed 47, conditional on the same supplied initializer and training recipe',
            seed_comparison={'previous': 46, 'new': 47, 'new_pairs': 1,
                'fixed_before_execution': True, 'same_seed_within_pair': True,
                'independent_initialization_claim': False, 'independent_scene_claim': False,
                'no_automatic_best_seed_selection': True},
            references={name: {'manifest': path + '/manifest.json', 'sha256': checksum,
                'purpose': ('current accepted reference and operating-choice report' if name == 'r116'
                            else 'frozen reference for replication of the seed-46 comparison')}
                for name, path, checksum in reference_specs()},
            outcome_policy={'primary': ['misses', 'total_extras'],
                'retain': ['duplicate_extras', 'other_extras', 'gained_and_lost_reference_ids',
                           'all_corner_outcomes', 'empty_image_outputs', 'invalid_outputs'],
                'tradeoffs_reported': True, 'numerical_exchange_rate': None,
                'reference_selection_after_results': False,
                'paired_seed_effects_reported_separately': True},
            recording_scope={'new_images': 'one user-confirmed source video with trimmed intervals and unknown-duration jumps; chronological exported order preserved',
                'training_new_images': 106, 'development_new_images': 20,
                'other_training_images_recording_unknown': 36,
                'timestamps_or_continuous_motion_inferred': False,
                'split_changes': False},
            extra_trajectory_forwards=0,
            recorded_previous_l4_training_seconds_per_arm=[6561.952645793, 6572.771011683])
        result['evaluation'].update(primary_reference='r116', replication_reference='r111',
            scored_references=['r116', 'r111'], shared_predictions_across_references=True,
            detector_forwards_for_both_roles=40)
    return result


def local_source_files(root):
    pending = {Path(__file__).name, 'initialization_r104.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file() and not path.is_symlink(), 'Missing source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([v.name for v in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                child = module.split('.')[0] + '.py'
                if (root / 'scripts' / child).is_file() and child not in seen:
                    pending.add(child)
    return {'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)}


def references_and_sources(root, entries=None):
    from evaluate_pose import parse_pose_labels
    original = read(checked(root / 'data/manifest.json', r47.ORIGINAL_MANIFEST_SHA))
    images = {r['id']: r['image_sha256'] for r in original['records'] if r['split'] == 'val'}
    if entries is not None:
        need({r['id']: r['image_sha256'] for r in entries if r['split'] == 'val'} == images,
             'Development photograph membership changed')
    references, sources = {}, {}
    for name, directory, manifest_sha in reference_specs():
        manifest = read(checked(root / directory / 'manifest.json', manifest_sha))
        need(set(manifest['files']) == set(images), name + ' membership changed')
        gold, source = {}, {'manifest_path': directory + '/manifest.json', 'manifest_sha256': manifest_sha,
                           'objects': 666, 'labels': {}}
        for identity, row in sorted(manifest['files'].items()):
            need(row['image_sha256'] == images[identity], name + ' image identity differs')
            path = directory + '/' + row['path']
            data = checked(root / path, row['sha256']).read_text()
            gold[identity] = parse_pose_labels(data, 1280, 720, identity)
            source['labels'][identity] = {'path': path, 'sha256': row['sha256']}
        need(sum(map(len, gold.values())) == 666 and
             sum(sum(p[2] == 2 for p in g['keypoints']) == 2 for rows in gold.values() for g in rows) == 583,
             name + ' target or complete-pair count differs')
        references[name], sources[name] = gold, source
    return references, sources


def read_refs(root, entries=None):
    return references_and_sources(root, entries)[0]


def verify_role_inputs(plan):
    old = {row['id']: row for row in plan['roles']['reference']}
    new = {row['id']: row for row in plan['roles']['candidate']}
    need(set(old) == set(new), 'Paired image membership differs')
    changed = []
    for identity, row in old.items():
        candidate = new[identity]
        need({k: v for k, v in row.items() if k not in ('label_sha256', 'label_source')} ==
             {k: v for k, v in candidate.items() if k not in ('label_sha256', 'label_source')},
             'Image, split or staged label identity changed: ' + identity)
        if row['label_sha256'] != candidate['label_sha256']:
            need(row['split'] == 'train', 'Development supervision changed')
            changed.append(identity)
        else:
            need(row == candidate, 'Unchanged entry metadata drifted')
    need(sorted(changed) == list(CHANGED_IMAGES), 'Training treatment is not exactly the two frozen files')


def label_plan(root, archive):
    plan, payload, provenance = cohort.label_plan(root, archive)
    _, sources = references_and_sources(root, plan['roles']['reference'])
    patch_bytes = checked(root / OVERLAY, OVERLAY_SHA).read_bytes()
    patch = json.loads(patch_bytes)
    need(patch['schema'] == 'training-fronts-r113-v1' and
         sorted(row['image_id'] for row in patch['images']) == list(CHANGED_IMAGES),
         'Training overlay identity differs')
    need(patch['source']['r104_staging_sha256'] == '0dc05dc79a7b877cbb26925067fd95db5fad00d9ad758a060292fc056565edca',
         'Actual R104 source inventory differs')
    staged = {role: dict(payload) for role in ROLES}
    original = {row['id']: row for row in plan['roles']['reference']}
    candidate = {row['id']: row for row in plan['roles']['candidate']}
    provenance['r113-training-overlay.json'] = patch_bytes
    for change in patch['images']:
        identity = change['image_id']
        before, after = original[identity], candidate[identity]
        need(before['split'] == 'train' and before['image_sha256'] == change['image_sha256'] and
             before['label_sha256'] == change['base_label_sha256'] and
             digest(payload[identity]) == change['base_label_sha256'],
             'Amendment does not target the consumed TRAIN bytes: ' + identity)
        path = change['candidate_label_path']
        need(path.startswith('data/reviews/training-fronts-2026-12-03-r113/labels/') and '..' not in Path(path).parts,
             'Unexpected candidate label path')
        amended = checked(root / path, change['candidate_label_sha256']).read_bytes()
        need(len(util.labels(payload[identity], identity)) == change['base_row_count'] and
             len(util.labels(amended, identity)) == change['candidate_row_count'], 'Amendment row count differs')
        staged['candidate'][identity] = amended
        after['label_sha256'], after['label_source'] = change['candidate_label_sha256'], path
        provenance['r113-labels/' + identity + '.txt'] = amended
    for role in ROLES:
        plan['counts'][role] = {split: list(util.counts([util.labels(staged[role][row['id']], row['id'])
            for row in plan['roles'][role] if row['split'] == split])) for split in ('train', 'val')}
    need(plan['counts']['reference']['train'] == [142, 3999, 7259, 739, 13] and
         plan['counts']['candidate']['train'] == [142, 3998, 7259, 737, 13] and
         plan['counts']['reference']['val'] == plan['counts']['candidate']['val'], 'Frozen TRAIN treatment counts differ')
    verify_role_inputs(plan)
    plan.pop('initializer', None)
    plan.update(schema='baomai-training-labels-r113-v1', experiment=EXPERIMENT,
        source_files_sha256=local_source_files(root), initializers=INITIALIZERS,
        recipe={'id': RECIPE_ID, 'settings': recipe()},
        references=sources, protocol=protocol(), protocol_sha256=sha(root / PROTOCOL_PATH),
        provenance_sha256={name: digest(data) for name, data in provenance.items()},
        evaluation_protocol=protocol()['evaluation'], budgets={role: expected_budget() for role in ROLES},
        treatment={'training_overlay_path': OVERLAY, 'training_overlay_sha256': OVERLAY_SHA,
            'changed_train_image_ids': list(CHANGED_IMAGES), 'same_images': True,
            'same_final_architecture': True, 'same_initializer': True, 'both_arms_focal_beta': 2,
            'same_consumed_augmented_image_tensors_required': True, 'unchanged_image_label_tensors_equal_required': True,
            'equal_image_exposure': True, 'equal_optimizer_updates': True,
            'train_label_changes_only': True, 'automatic_promotion': False})
    if PROFILE != 'r113':
        plan.update(schema='baomai-training-seed-r121-v1', profile=PROFILE)
    return json.loads(encoded(plan)), staged, provenance


def source_check(root, revision, script_sha):
    need(re.fullmatch(r'[0-9a-f]{40}', revision or '') and re.fullmatch(r'[0-9a-f]{64}', script_sha or ''),
         'Published source and script pins are required')
    need(rev(root) == revision, 'Different source checkout preserved')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(),
         'Changed source checkout preserved')
    need(Path(__file__).resolve() == (root / 'scripts' / Path(__file__).name).resolve(), 'Wrong driver location')
    checked(Path(__file__), script_sha)
    closure = local_source_files(root)
    for path, expected in closure.items():
        original = subprocess.check_output(['git', 'show', 'HEAD:' + path], cwd=root)
        need(digest(original) == expected, 'Untracked or changed local dependency: ' + path)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    checked(root / OVERLAY, OVERLAY_SHA)
    references_and_sources(root)
    from initialization_r104 import TARGET_YAML, TARGET_YAML_SHA
    checked(root / TARGET_YAML, TARGET_YAML_SHA)
    print(PROFILE, 'source and fixed protocol verified:', revision, flush=True)
    return {'source': revision, 'script_sha256': script_sha, 'source_files_sha256': closure}


def prepare(root, work, archive, inputs, source_contract=None):
    plan, payload, provenance = label_plan(root, archive)
    if source_contract:
        need(plan['source'] == source_contract['source'] and plan['source_files_sha256'] == source_contract['source_files_sha256'],
             'Prepared source differs')
    need(root.resolve() != work.resolve() and not work.resolve().is_relative_to(root.resolve()) and
         not root.resolve().is_relative_to(work.resolve()), 'Source and work must be separate')
    original = read(root / 'data/manifest.json')
    for role in ROLES:
        source = inputs / original['model_checkpoint']
        item = INITIALIZERS[role]
        put(work / 'initializer' / item['file'], checked(source, item['sha256']).read_bytes())
    for role in ROLES:
        folder = work / 'datasets' / role
        for entry in plan['roles'][role]:
            data = checked(inputs / entry['image_source'], entry['image_sha256']).read_bytes()
            need(cohort.image_size(data) == (1280, 720), 'Original image size differs')
            put(folder / entry['image'], data)
            put(folder / entry['label'], payload[role][entry['id']])
        put(folder / 'data.yaml', encoded(cohort.dataset_config(folder)))
    for name, data in provenance.items():
        put(work / 'inputs' / name, data)
    put(work / 'staging.json', encoded(plan))
    verify_stage(root, work, archive)
    print(PROFILE, 'staged: identical142 TRAIN images;3999 control fronts versus3998 corrected fronts;20 fixed development images', flush=True)
    return plan


def verify_stage(root, work, archive):
    expected, _, provenance = label_plan(root, archive)
    plan = read(work / 'staging.json')
    need(plan == expected, 'Staged source, data or protocol differs')
    for item in INITIALIZERS.values():
        checked(work / 'initializer' / item['file'], item['sha256'])
    for name, data in provenance.items():
        checked(work / 'inputs' / name, digest(data))
    verify_role_inputs(plan)
    for role in ROLES:
        folder = work / 'datasets' / role
        groups = {'train': [], 'val': []}
        for row in plan['roles'][role]:
            need(cohort.image_size(checked(folder / row['image'], row['image_sha256']).read_bytes()) == (1280, 720),
                 'Staged image size differs')
            groups[row['split']].append(util.labels(checked(folder / row['label'], row['label_sha256']).read_bytes(), row['id']))
        need({split: list(util.counts(items)) for split, items in groups.items()} == plan['counts'][role], 'Staged counts differ')
        for field, sub, suffixes in [('image', 'images', {'.png', '.jpg', '.jpeg'}), ('label', 'labels', {'.txt'})]:
            found = {p.relative_to(folder).as_posix() for p in (folder / sub).rglob('*') if p.is_file() and p.suffix.lower() in suffixes}
            need(found == {r[field] for r in plan['roles'][role]}, 'Staged file membership differs')
        need(read(folder / 'data.yaml') == cohort.dataset_config(folder), 'Staged configuration differs')
    return plan


def get_runtime(device):
    import torch
    import cv2
    from quality_focal_r61 import verify_native_sources
    need(device in ('cpu', '0'), 'Only CPU preflight or one GPU supported')
    need(device == 'cpu' or torch.cuda.is_available(), 'A CUDA GPU is required for the declared experiment')
    try:
        opencv_provider = 'opencv-python'
        opencv_version = importlib.metadata.version(opencv_provider)
    except importlib.metadata.PackageNotFoundError:
        opencv_provider = 'opencv-python-headless'
        opencv_version = importlib.metadata.version(opencv_provider)
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'device': device,
            'gpu': torch.cuda.get_device_name(0) if device == '0' else None,
            'native': verify_native_sources(),
            'opencv_module_version': cv2.__version__, 'opencv_distribution': opencv_provider,
            'packages': {**{n: importlib.metadata.version(n) for n in ('ultralytics', 'torchvision', 'numpy', 'Pillow', 'psutil')},
                         opencv_provider: opencv_version}}


def tensor_description(value):
    value = value.detach().cpu().contiguous()
    return {'dtype': str(value.dtype), 'shape': list(value.shape), 'sha256': digest(value.numpy().tobytes())}


def consumed_trace(batch):
    ids = [Path(path).stem for path in batch['im_file']]
    labels = {}
    for index, identity in enumerate(ids):
        selection = batch['batch_idx'] == index
        labels[identity] = {key: tensor_description(batch[key][selection]) for key in ('cls', 'bboxes', 'keypoints')}
    need(len(ids) == len(set(ids)) and sum(value['cls']['shape'][0] for value in labels.values()) == len(batch['cls']),
         'Consumed label-to-image association differs')
    all_tensors = {key: tensor_description(batch[key]) for key in ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints')}
    return {'image_tensor': all_tensors['img'], 'labels_by_image': labels,
            'consumed_tensor_sha256': digest(encoded(all_tensors))}


def verify_trace_pair(control, candidate, full=False):
    need(len(control) == len(candidate), 'Paired consumed batch counts differ')
    changed_counts, exposed = Counter(), Counter()
    for old, new in zip(control, candidate):
        need({k: old[k] for k in ('batch_index', 'epoch', 'image_ids', 'image_tensor')} ==
             {k: new[k] for k in ('batch_index', 'epoch', 'image_ids', 'image_tensor')},
             'Paired consumed image order or augmented pixels differ')
        need(set(old['labels_by_image']) == set(new['labels_by_image']) == set(old['image_ids']),
             'Consumed label membership differs')
        exposed.update(old['image_ids'])
        for identity in old['image_ids']:
            if old['labels_by_image'][identity] != new['labels_by_image'][identity]:
                need(identity in CHANGED_IMAGES, 'Unamended image supervision differs: ' + identity)
                changed_counts[identity] += 1
        if not set(old['image_ids']) & set(CHANGED_IMAGES):
            need(old['consumed_tensor_sha256'] == new['consumed_tensor_sha256'],
                 'Untreated complete batch tensor differs')
    if full:
        need(all(exposed[identity] == 200 for identity in CHANGED_IMAGES) and
             set(changed_counts) == set(CHANGED_IMAGES), 'Frozen corrections were not both consumed')
    return {'batches': len(control), 'same_augmented_image_tensors': True,
            'unamended_image_labels_equal': True, 'amended_image_label_different_batches': dict(changed_counts),
            'amended_image_exposures': {identity: exposed[identity] for identity in CHANGED_IMAGES}}


def state_digest(model):
    result = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        result.update(name.encode() + str(value.dtype).encode() + str(tuple(value.shape)).encode() + value.numpy().tobytes())
    return result.hexdigest()


def run_name(role, mode):
    return role if mode == 'train' else mode + '-' + role


def trace_rows(folder):
    with (folder / 'consumed-batches.jsonl').open() as stream:
        return [json.loads(line) for line in stream]


def verify_run(root, work, plan, role, mode='train', current=None):
    folder = work / run_name(role, mode)
    result = read(folder / 'receipt.json')
    if PROFILE != 'r113':
        need(result.get('experiment') == EXPERIMENT and result.get('profile') == PROFILE,
             'Training profile differs')
    need(result['status'] == ('complete' if mode == 'train' else 'prefix-complete') and
         result['role'] == role and result['mode'] == mode and result['source'] == plan['source'] and
         result['staging_sha256'] == sha(work / 'staging.json') and result['focal_beta'] == 2 and result['updated'],
         'Run receipt identity differs')
    if current is not None:
        need(result['runtime'] == current, 'Runtime changed')
    need(result['initializer_source'] == INITIALIZERS[role], 'Shared initialization policy differs')
    need(result['recipe'] == execution_recipe(mode), 'Run schedule differs')
    need(result['initial_state_sha256'] == result['construction_state_sha256'], 'Trainer changed initial weights or buffers')
    checked(folder / 'consumed-batches.jsonl', result['consumed_batches_sha256'])
    trace = trace_rows(folder)
    need(len(trace) == result['batches'] and sum(len(r['image_ids']) for r in trace) == result['images'] and
         [r['batch_index'] for r in trace] == list(range(result['batches'])), 'Consumed-input trace count differs')
    budget = expected_budget(settings=execution_recipe(mode))
    if mode == 'train':
        need(result['epochs'] == list(range(1, 201)) and all(result[k] == budget[k] for k in ('batches', 'images', 'steps', 'optimizer_batch_indices')),
             'Completed training budget differs')
        need(set(result['artifacts']) == {'fit/weights/last.pt', 'fit/results.csv'}, 'Completed artifact set differs')
    else:
        limit = protocol()['cpu_prefix' if mode == 'cpu-prefix' else 'gpu_prefix']['consumed_batches']
        need(result['epochs'] == [] and result['batches'] == limit and result['steps'] == limit and result['images'] == limit * execution_recipe(mode)['batch'],
             'Prefix budget differs')
    for path, expected in result['artifacts'].items():
        checked(folder / path, expected)
    for split in ('train', 'val'):
        ev = result['actual_loader'][split]
        need(ev['counts'] == plan['counts'][role][split] and ev['exact_image_and_label_bytes'], 'Actual loader inventory differs')
    return result


def execution_recipe(mode):
    return {**recipe(), **({'imgsz': 320, 'batch': 2} if mode == 'cpu-prefix' else {})}


def verify_prefix_pair(root, work, plan, mode):
    results = {r: verify_run(root, work, plan, r, mode) for r in ROLES}
    need(results['reference']['runtime'] == results['candidate']['runtime'], 'Prefix runtimes differ')
    need(results['reference']['initial_state_sha256'] == results['candidate']['initial_state_sha256'], 'Paired initial states differ')
    a, b = [trace_rows(work / run_name(r, mode)) for r in ROLES]
    verify_trace_pair(a, b)
    return {r: sha(work / run_name(r, mode) / 'receipt.json') for r in ROLES}


def train(root, work, archive, role, mode='train'):
    import torch
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.torch_utils import init_seeds
    from quality_focal_r61 import make_criterion
    from initialization_r104 import build_initialized_model, TARGET_YAML
    plan = verify_stage(root, work, archive)
    device = 'cpu' if mode == 'cpu-prefix' else '0'
    current = get_runtime(device)
    settings = execution_recipe(mode)
    gate_hashes = {}
    if mode != 'cpu-prefix':
        gate_hashes['cpu'] = verify_prefix_pair(root, work, plan, 'cpu-prefix')
    if mode == 'train':
        gate_hashes['gpu'] = verify_prefix_pair(root, work, plan, 'trial')
        if role == 'candidate':
            verify_run(root, work, plan, 'reference', current=current)
    folder, out = work / 'datasets' / role, work / run_name(role, mode)
    if (out / 'receipt.json').exists():
        verify_run(root, work, plan, role, mode, current)
        print('Reusing verified completed', out.name, flush=True)
        return
    need(not out.exists(), 'Preserved incomplete run. Select a new work directory or explicitly relocate it: ' + str(out))
    out.mkdir(parents=True)
    checkpoint = checked(work / 'initializer' / INITIALIZERS[role]['file'], INITIALIZERS[role]['sha256'])
    budget = expected_budget(settings=settings)
    progress = {'schema': 'training-labels-r113-training-receipt-v1', 'role': role, 'mode': mode,
        'source': plan['source'], 'staging_sha256': sha(work / 'staging.json'), 'runtime': current,
        'recipe': settings, 'initializer_source': INITIALIZERS[role], 'focal_beta': 2,
        'gates': gate_hashes, 'status': 'starting', 'epochs': [], 'batches': 0, 'images': 0,
        'steps': 0, 'optimizer_batch_indices': [], 'updated': False, 'artifacts': {}}
    if PROFILE != 'r113':
        progress.update(experiment=EXPERIMENT, profile=PROFILE)
    start_time = time.monotonic()
    def record():
        save(out / 'progress.json', progress)
    class PrefixDone(Exception):
        pass
    class Trainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp, 'One-device execution required')
            self.r104_criterion = None
            for event, callback in [('on_train_start', self.started), ('on_train_epoch_start', self.epoch_start),
                                    ('on_train_batch_end', self.batch_done), ('on_train_epoch_end', self.epoch_done),
                                    ('on_model_save', self.saved)]:
                self.add_callback(event, callback)
        def get_model(self, cfg=None, weights=None, verbose=True):
            need(weights is None and Path(str(cfg)).resolve() == (root / TARGET_YAML).resolve(), 'Native implicit initialization is forbidden')
            model, receipt = build_initialized_model(root, checkpoint, 'reference', seed=settings['seed'], verbose=False)
            progress['initialization'] = receipt
            progress['construction_state_sha256'] = state_digest(model)
            return model
        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            need(self.batch_size == settings['batch'] and len(self.train_loader) == budget['batches_per_epoch'], 'Actual batch size changed')
            progress['actual_loader'] = {split: cohort.verify_loader(folder, plan, role, split, loader.dataset)
                                         for split, loader in [('train', self.train_loader), ('val', self.test_loader)]}
            expected = {**PINNED_TRAINER_DEFAULTS, **settings, 'model': str(root / TARGET_YAML),
                'data': str(folder / 'data.yaml'), 'device': device, 'project': str(out), 'save_dir': str(out / 'fit')}
            actual = dict(vars(self.args))
            need(actual == expected, 'Resolved training settings differ: ' + str({k: [actual.get(k), expected.get(k)] for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)}))
            progress['settings'] = actual
            init_seeds(settings['seed'], deterministic=True)
            record()
        def started(self, trainer):
            progress['initial_state_sha256'] = state_digest(self.model)
            need(progress['initial_state_sha256'] == progress['construction_state_sha256'], 'Setup changed initial tensors')
            record()
        def epoch_start(self, trainer):
            self.seen, self.nb = Counter(), 0
            if self.r104_criterion is None:
                need(self.model is not self.ema.ema, 'EMA must remain free of training hooks')
                self.r104_criterion = make_criterion(self.model, 2)
                self.model.criterion = self.r104_criterion
            need(self.model.criterion is self.r104_criterion, 'QFL criterion changed')
        def preprocess_batch(self, batch):
            result = super().preprocess_batch(batch)
            self.ids = [Path(x).stem for x in result['im_file']]
            row = {'batch_index': progress['batches'], 'epoch': self.epoch + 1,
                   'image_ids': self.ids, **consumed_trace(result)}
            trace.write(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n')
            trace.flush()
            return result
        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite loss')
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(grads and all(bool(torch.isfinite(g).all()) for g in grads), 'Nonfinite/missing gradients')
            selected = next((p for group in self.optimizer.param_groups if group['lr'] > 0 for p in group['params']
                             if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
            need(selected is not None, 'No nonzero gradient at a positive learning rate')
            before = selected.detach().clone()
            super().optimizer_step()
            need(bool(torch.isfinite(selected).all()), 'Nonfinite updated parameter')
            progress['updated'] |= bool(torch.any(before != selected.detach()))
            progress['steps'] += 1
            progress['optimizer_batch_indices'].append(progress['batches'])
        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite batch loss')
            self.seen.update(self.ids)
            self.nb += 1
            progress['batches'] += 1
            progress['images'] += len(self.ids)
            limit = 2 if mode == 'cpu-prefix' else 4
            if mode != 'train' and progress['batches'] == limit:
                need(progress['updated'] and progress['steps'] == limit, 'Prefix performed no actual updates')
                raise PrefixDone()
        def epoch_done(self, trainer):
            ids = [r['id'] for r in plan['roles'][role] if r['split'] == 'train']
            need(self.nb == budget['batches_per_epoch'] and self.seen == Counter(ids), 'Epoch exposure differs')
        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress['epochs']) + 1, 'Saved epoch sequence differs')
            progress['epochs'].append(self.epoch + 1)
            record()
    SETTINGS.update({k: False for k in ('sync', 'clearml', 'comet', 'dvc', 'mlflow', 'raytune', 'tensorboard', 'wandb')})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    trace = (out / 'consumed-batches.jsonl').open('x')
    try:
        trainer = Trainer(overrides={**settings, 'model': str(root / TARGET_YAML), 'data': str(folder / 'data.yaml'),
            'device': device, 'workers': 0, 'plots': False, 'verbose': False, 'project': str(out), 'name': 'fit', 'exist_ok': False})
        trainer.train()
        need(mode == 'train', 'Prefix failed to stop')
        need(progress['epochs'] == list(range(1, 201)) and progress['updated'] and
             all(progress[k] == budget[k] for k in ('batches', 'images', 'steps', 'optimizer_batch_indices')), 'Measured full budget differs')
        with (out / 'fit/results.csv').open() as stream:
            need([int(r['epoch']) for r in csv.DictReader(stream)] == list(range(1, 201)), 'Training CSV epochs differ')
        progress['artifacts'] = {p: sha(out / p) for p in ('fit/weights/last.pt', 'fit/results.csv')}
        progress['status'] = 'complete'
    except PrefixDone:
        progress['status'] = 'prefix-complete'
    except Exception as error:
        progress['status'], progress['error'] = 'failed', str(error)
        record()
        raise
    finally:
        trace.close()
    progress['elapsed_seconds'] = time.monotonic() - start_time
    progress['consumed_batches_sha256'] = sha(out / 'consumed-batches.jsonl')
    progress['peak_cuda_memory_allocated_bytes'] = torch.cuda.max_memory_allocated() if device == '0' else None
    record()
    save(out / 'receipt.json', progress)
    verify_run(root, work, plan, role, mode, current)
    print(role, mode, 'verified', progress['steps'], 'updates', flush=True)


def verify_pair(root, work, plan, current=None):
    result = {r: verify_run(root, work, plan, r, current=current) for r in ROLES}
    need(result['reference']['runtime'] == result['candidate']['runtime'], 'Paired runtime differs')
    need(result['reference']['initial_state_sha256'] == result['candidate']['initial_state_sha256'], 'Paired initial states differ')
    pairing = verify_trace_pair(trace_rows(work / 'reference'), trace_rows(work / 'candidate'), full=True)
    put(work / 'paired-training-trace.json', encoded(pairing))
    need(result['reference']['gates'] == result['candidate']['gates'], 'Paired preflight identities differ')
    return result


def backup_paths(mode):
    return ['receipt.json', 'progress.json', 'consumed-batches.jsonl'] + (['fit/results.csv', 'fit/weights/last.pt', 'fit/args.yaml'] if mode == 'train' else ['fit/args.yaml'])


def backup_marker(folder, plan, work, mode):
    marker = read(folder / 'backup.json')
    need(marker['source'] == plan['source'] and marker['staging_sha256'] == sha(work / 'staging.json') and
         set(marker['files']) == set(backup_paths(mode)), 'Backup identity differs')
    for path, expected in marker['files'].items():
        checked(folder / path, expected)
    return marker


def restore_completed_backup(root, work, backup, plan, role, mode):
    if backup is None:
        return
    name = run_name(role, mode)
    if (work / name).exists() or not (backup / name / 'backup.json').exists():
        return
    backup_marker(backup / name, plan, work, mode)
    for path in backup_paths(mode):
        target = work / name / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup / name / path, target)
    verify_run(root, work, plan, role, mode)
    print('Restored verified completed', name, flush=True)


def save_completed_backup(root, work, backup, plan, role, mode):
    if backup is None:
        return
    verify_run(root, work, plan, role, mode)
    name = run_name(role, mode)
    destination = backup / name
    if (destination / 'backup.json').exists():
        marker = backup_marker(destination, plan, work, mode)
        need(marker['files'] == {p: sha(work / name / p) for p in backup_paths(mode)},
             'Different completed backup preserved')
        return
    need(not destination.exists(), 'Incomplete backup preserved: ' + str(destination))
    destination.mkdir(parents=True)
    for path in backup_paths(mode):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / name / path, target)
    save(destination / 'backup.json', {'source': plan['source'], 'staging_sha256': sha(work / 'staging.json'),
        'files': {p: sha(destination / p) for p in backup_paths(mode)}})
    backup_marker(destination, plan, work, mode)
    print('Saved verified completed', name, flush=True)


def run_pair(root, work, archive, backup=None):
    plan = verify_stage(root, work, archive)
    # CPU prefixes are restored/saved by cell 2 before GPU work. Their exact
    # receipt bytes are retained so completed arms retain the same gate hashes.
    verify_prefix_pair(root, work, plan, 'cpu-prefix')
    script = Path(__file__).resolve()
    for mode, role in [('trial', 'reference'), ('trial', 'candidate'), ('train', 'reference'), ('train', 'candidate')]:
        name = run_name(role, mode)
        restore_completed_backup(root, work, backup, plan, role, mode)
        command = [sys.executable, '-B', str(script), mode, '--root', str(root), '--work', str(work),
            '--archive', str(archive), '--role', role, '--source-revision', plan['source'], '--script-sha256', sha(script),
            '--profile', PROFILE]
        with (work / (name + '.log')).open('a') as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                need(process.wait() == 0, name + ' failed. Partial work is preserved and is not resumed automatically.')
        save_completed_backup(root, work, backup, plan, role, mode)
    verify_pair(root, work, plan)


def save_gzip(path, value):
    put(path, gzip.compress(encoded(value), mtime=0))


def load_gzip(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def score_outputs(root, native, anchors):
    from run_corner_average_r58 import report, clipped_prediction_indices
    from analyze_corner_suppression_r69 import known_corners
    from pose_scoring import _box_iou
    refs = read_refs(root)
    details = {'native_predictions': native, 'native_anchor_ids': anchors, 'predictions': {},
               'final_anchor_ids': {}, 'suppression': {}, 'references': {}}
    measurement = {'references': {}, 'paired_changes': {}}
    for role in ROLES:
        for key in ('predictions', 'final_anchor_ids', 'suppression'):
            details[key][role] = {h: {} for h in ('one2many', 'one2one')}
        for head in ('one2many', 'one2one'):
            for identity, records in native[role][head].items():
                need(all(p['confidence'] > .25 for p in records), 'Strict score cutoff differs')
                rows, audit = historical.fixed_suppression(records, head)
                details['predictions'][role][head][identity] = rows
                details['final_anchor_ids'][role][head][identity] = [anchors[role][head][identity][i] for i in audit['retained_native_prediction_indices']]
                details['suppression'][role][head][identity] = audit
    for ref, gold in refs.items():
        measurement['references'][ref], details['references'][ref] = {}, {}
        for role in ROLES:
            measurement['references'][ref][role], details['references'][ref][role] = {}, {}
            for head in ('one2many', 'one2one'):
                preds = details['predictions'][role][head]
                summary, images, cases = report(gold, preds)
                summary['detection'].pop('endpoint_errors_px', None)
                summary['invalid_outputs'] = sum(len(clipped_prediction_indices(rows)) for rows in preds.values())
                summary['empty_image_outputs'] = sum(len(preds[i]) for i, rows in gold.items() if not rows)
                summary['known_corner_groups'] = {str(n): {'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
                    'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)} for n in (0, 1, 2)}
                owners, extras = [], []
                for identity, result in images.items():
                    matched = {p['gold_index']: p['prediction_index'] for p in result['matches']}
                    for pi in result['duplicate_prediction_indices']:
                        eligible = [gi for gi in matched if _box_iou(preds[identity][pi]['bbox_xyxy'], gold[identity][gi]['bbox_xyxy']) >= .5]
                        owners.append({'image': identity, 'prediction_index': pi,
                            'anchor': details['final_anchor_ids'][role][head][identity][pi],
                            'matched_reference_owners': [identity + '/R' + str(gi + 1).zfill(3) for gi in eligible]})
                    for pi in result['unmatched_prediction_indices']:
                        extras.append({'image': identity, 'prediction_index': pi,
                            'anchor': details['final_anchor_ids'][role][head][identity][pi],
                            'category': 'duplicate' if pi in result['duplicate_prediction_indices'] else 'other', 'prediction': preds[identity][pi]})
                for case in cases:
                    identity, gi, pi = case['image'], case['reference_index'], case['prediction_index']
                    case['reference_id'] = identity + '/R' + str(gi + 1).zfill(3)
                    case['anchor'] = details['final_anchor_ids'][role][head][identity][pi] if pi is not None else None
                    case['known_corner_outcomes'] = known_corners(gold[identity][gi], preds[identity][pi]) if pi is not None else []
                measurement['references'][ref][role][head] = summary
                details['references'][ref][role][head] = {'per_image': images, 'cases': cases, 'duplicate_owners': owners, 'unmatched': extras}
        measurement['paired_changes'][ref] = {}
        for head in ('one2many', 'one2one'):
            old, new = [{r['reference_id']: r for r in details['references'][ref][role][head]['cases']} for role in ROLES]
            need(set(old) == set(new), 'Reference identities differ')
            measurement['paired_changes'][ref][head] = {
                'gained_reference_ids': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
                'lost_reference_ids': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
                'complete_pair_changes': {str(n): {'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
                    'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])} for n in (5, 10)}}
    return measurement, details


def evaluate(root, work, archive):
    if (work / 'evaluation/summary.json').exists():
        verify_evaluation(root, work, archive)
        print('Reusing verified completed evaluation', flush=True)
        return
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from run_current_heads_r75 import mapped_records, EXTRA_NATIVE
    from audit_score_assignment_r65 import NATIVE_FILES, state_hash
    plan, runtime = verify_stage(root, work, archive), get_runtime('0')
    receipts = verify_pair(root, work, plan, runtime)
    for relative, expected in {**NATIVE_FILES, **EXTRA_NATIVE}.items():
        checked(Path(ultralytics.__file__).parent / relative, expected)
    folder = work / 'evaluation'
    need(not folder.exists(), 'Partial evaluation preserved; choose a separate verified work directory')
    folder.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    entries = [row for row in plan['roles']['reference'] if row['split'] == 'val']
    arrays, traces, native, anchors, states = {}, [], {}, {}, {}
    letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
    for role in ROLES:
        path = checked(work / role / 'fit/weights/last.pt', receipts[role]['artifacts']['fit/weights/last.pt'])
        wrapper = YOLO(str(path))
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().to('cuda:0').eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == 'Pose26' and head.nc == 1 and head.reg_max == 1 and list(head.kpt_shape) == [2, 3], 'Head architecture differs')
        need(all(v is not None for branch in (head.one2many, head.one2one) for v in branch.values()), 'Final checkpoint lacks either trained head')
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        before = state_hash(model)
        calls = []
        hook = model.register_forward_pre_hook(lambda module, args: calls.append(list(args[0].shape)))
        native[role], anchors[role] = {h: {} for h in ('one2many', 'one2one')}, {h: {} for h in ('one2many', 'one2one')}
        with torch.inference_mode():
            for row in entries:
                raster = cv2.imread(str(work / 'datasets/reference' / row['image']))
                need(raster is not None and raster.shape == (720, 1280, 3), 'Original image shape differs')
                processed = letterbox(image=raster)
                tensor = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
                need(list(tensor.shape) == [1, 3, 736, 1280], 'Input tensor shape differs')
                input_sha = digest(tensor.numpy().tobytes())
                head.end2end = False
                primary, raw = model(tensor.to('cuda:0'))
                need(set(raw) == {'one2many', 'one2one'}, 'Unfused forward lacks both raw heads')
                for branch in ('one2many', 'one2one'):
                    head.end2end = branch == 'one2one'
                    decoded = head._inference(raw[branch])
                    need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32
                         and bool(torch.isfinite(decoded).all()), 'Native decoded tensor contract differs')
                    if branch == 'one2many':
                        need(torch.equal(primary, decoded), 'Auxiliary-head native decode differs')
                        stage = decoded.detach().cpu().numpy()
                        pool_ids = torch.arange(19320, dtype=torch.long)
                    else:
                        stage_tensor = head.postprocess(decoded.permute(0, 2, 1))
                        _, _, top_ids = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                        pool_ids = top_ids[0].cpu()
                        reconstructed = torch.cat([decoded[0, :4, top_ids[0]].T, decoded[0, 4, top_ids[0], None],
                            torch.zeros((300, 1), device=decoded.device), decoded[0, 5:, top_ids[0]].T], dim=1)
                        need(torch.equal(stage_tensor[0], reconstructed), 'Native top-k anchor mapping differs')
                        stage = stage_tensor.detach().cpu().numpy()
                    rows, selected, low_count = historical.native_stage(stage, branch)
                    records = mapped_records(rows.numpy())
                    selected_anchors = pool_ids[selected].tolist()
                    native[role][branch][row['id']] = records
                    anchors[role][branch][row['id']] = selected_anchors
                    key = role + '/' + branch + '/' + row['id']
                    arrays[key + '/decoded'] = decoded.detach().cpu().numpy()
                    arrays[key + '/stage_input'] = stage
                    arrays[key + '/pool_anchor_ids'] = pool_ids.numpy()
                    arrays[key + '/selected_anchor_ids'] = np.asarray(selected_anchors, dtype=np.int64)
                    arrays[key + '/preclip_rows'] = rows.numpy()
                    traces.append({'role': role, 'head': branch, 'image_id': row['id'], 'array_prefix': key,
                        'image_sha256': row['image_sha256'], 'input_tensor_sha256': input_sha,
                        'full_decoded_sha256': digest(arrays[key + '/decoded'].tobytes()),
                        'native_outputs_above_025': len(records), 'native_low_floor_outputs': low_count,
                        'native_output_cap_reached': low_count == 300, 'model_forward_number': len(calls)})
                head.end2end = False
                print(role, len(calls), '/20 shared original-view forwards, both heads recorded', flush=True)
        hook.remove()
        after = state_hash(model)
        need(before == after and calls == [[1, 3, 736, 1280]] * 20
             and all(not module.training for module in model.modules())
             and all(p.grad is None and not p.requires_grad for p in model.parameters()), 'Frozen evaluation state changed')
        states[role] = {'before_sha256': before, 'after_sha256': after, 'image_forwards': len(calls),
                        'warmup_forwards': 0, 'optimizer_updates': 0, 'model_backwards': 0}
        del model, wrapper
    np.savez_compressed(folder / 'native-stage-arrays.npz', **arrays)
    save_gzip(folder / 'native-predictions.json.gz', {'predictions': native, 'anchor_ids': anchors})
    put(folder / 'traces.json', encoded(traces))
    measurement, details = score_outputs(root, native, anchors)
    save_gzip(folder / 'details.json.gz', details)
    summary = {'schema': 'training-labels-r113-results-v1', 'source': plan['source'],
        'staging_sha256': sha(work / 'staging.json'), 'protocol': protocol(), 'runtime': runtime,
        'model_sha256': {role: receipts[role]['artifacts']['fit/weights/last.pt'] for role in ROLES},
        'budgets': plan['budgets'], 'treatment': plan['treatment'], 'states': states,
        'actual_forward_calls': 40, 'native_evaluation_sources': {**NATIVE_FILES, **EXTRA_NATIVE},
        'evidence_sha256': {name: sha(folder / name) for name in ('native-stage-arrays.npz', 'native-predictions.json.gz', 'traces.json', 'details.json.gz')},
        'measurement': measurement, 'automatic_promotion': False, 'development_only': True}
    if PROFILE != 'r113':
        summary.update(experiment=EXPERIMENT, profile=PROFILE)
    put(folder / 'summary.json', encoded(summary))
    verify_evaluation(root, work, archive)


def verify_evaluation(root, work, archive):
    import numpy as np
    from run_current_heads_r75 import mapped_records, EXTRA_NATIVE
    from audit_score_assignment_r65 import NATIVE_FILES
    plan = verify_stage(root, work, archive)
    receipts = verify_pair(root, work, plan)
    folder = work / 'evaluation'
    summary, traces = read(folder / 'summary.json'), read(folder / 'traces.json')
    if PROFILE != 'r113':
        need(summary.get('experiment') == EXPERIMENT and summary.get('profile') == PROFILE,
             'Evaluation profile differs')
    need(summary['source'] == plan['source'] and summary['staging_sha256'] == sha(work / 'staging.json')
         and summary['protocol'] == protocol() and summary['runtime'] == receipts['reference']['runtime']
         and summary['model_sha256'] == {role: receipts[role]['artifacts']['fit/weights/last.pt'] for role in ROLES}
         and summary['treatment'] == plan['treatment'] and summary['budgets'] == plan['budgets']
         and summary['actual_forward_calls'] == 40 and summary['native_evaluation_sources'] == {**NATIVE_FILES, **EXTRA_NATIVE},
         'Evaluation provenance or scope differs')
    for name, expected in summary['evidence_sha256'].items():
        checked(folder / name, expected)
    need(set(summary['states']) == set(ROLES), 'Evaluation model inventory differs')
    for state in summary['states'].values():
        need(state['before_sha256'] == state['after_sha256'] and state['image_forwards'] == 20
             and state['warmup_forwards'] == state['optimizer_updates'] == state['model_backwards'] == 0,
             'Frozen evaluation receipt differs')
    saved = load_gzip(folder / 'native-predictions.json.gz')
    need(len(traces) == 80, 'Evaluation trace membership differs')
    expected_images = {r['id'] for r in plan['roles']['reference'] if r['split'] == 'val'}
    expected_keys = {(role, head, image) for role in ROLES for head in ('one2many', 'one2one') for image in expected_images}
    need({(t['role'], t['head'], t['image_id']) for t in traces} == expected_keys, 'Trace membership differs')
    inputs = {}
    with np.load(folder / 'native-stage-arrays.npz', allow_pickle=False) as raw:
        need(len(raw.files) == 80 * 5, 'Raw array inventory differs')
        for trace in traces:
            role, head, image, key = trace['role'], trace['head'], trace['image_id'], trace['array_prefix']
            decoded, stage, pool = raw[key + '/decoded'], raw[key + '/stage_input'], raw[key + '/pool_anchor_ids']
            need(decoded.shape == (1, 11, 19320) and np.isfinite(decoded).all()
                 and digest(decoded.tobytes()) == trace['full_decoded_sha256'], 'Raw decoded tensor differs')
            if head == 'one2many':
                need(np.array_equal(stage, decoded) and np.array_equal(pool, np.arange(19320)), 'Ordinary decoded pool differs')
            else:
                need(stage.shape == (1, 300, 12) and pool.shape == (300,) and len(set(pool.tolist())) == 300,
                     'Top300 pool inventory differs')
                reconstructed = np.concatenate([decoded[0, :4, :][:, pool].T, decoded[0, 4, pool, None],
                    np.zeros((300, 1), dtype=np.float32), decoded[0, 5:, :][:, pool].T], axis=1)
                need(np.array_equal(stage[0], reconstructed), 'Top300 row-to-anchor mapping differs')
                excluded = np.delete(decoded[0, 4], pool)
                need(float(decoded[0, 4, pool].min()) >= float(excluded.max()), 'Recorded top300 omitted a larger score')
            rows, selected, low_count = historical.native_stage(stage, head)
            anchors = pool[selected.numpy()].tolist()
            need(np.array_equal(rows.numpy(), raw[key + '/preclip_rows'])
                 and anchors == raw[key + '/selected_anchor_ids'].tolist()
                 and anchors == saved['anchor_ids'][role][head][image]
                 and mapped_records(rows.numpy()) == saved['predictions'][role][head][image]
                 and low_count == trace['native_low_floor_outputs'], 'Native-stage and coordinate replay differs')
            inputs.setdefault(image, set()).add(trace['input_tensor_sha256'])
    need(all(len(values) == 1 for values in inputs.values()), 'Paired evaluation inputs differed')
    measurement, details = score_outputs(root, saved['predictions'], saved['anchor_ids'])
    need(measurement == summary['measurement'] and details == load_gzip(folder / 'details.json.gz'),
         'Fresh matching, duplicate owners or summary replay differs')
    return plan


def package_return(work, files, checkpoints, upload_limit_bytes=20 * 1024 * 1024):
    """Reuse the verified R61 core, wrapping both evidence and model parts below the limit."""
    from zipfile import ZIP_STORED, ZipFile
    import package_qfl_assignment_return_r90 as wrapping
    core = work / 'return-assembly'
    core.mkdir(parents=True, exist_ok=True)
    old = shared.package_evidence(core, files, checkpoints, prefix=PREFIX)
    evidence = checked(core / old['evidence_file'], old['evidence_sha256'])
    manifest = {'schema': 'training-labels-r113-return-v1', 'status': 'completed', 'upload_limit_bytes': upload_limit_bytes,
        'models': old['models'], 'evidence': {'file': evidence.name, 'bytes': evidence.stat().st_size,
            'sha256': sha(evidence), 'parts': []},
        'instructions': 'Upload every extracted member of the outer ZIP together. Use manifest part order. No manual splitting is needed.'}
    if PROFILE != 'r113':
        manifest.update(experiment=EXPERIMENT, profile=PROFILE, seed=recipe()['seed'])
    capacity = min(16 * 1024 * 1024, upload_limit_bytes - len(wrapping.wrapped(evidence.name + '.part000001', b'')))
    need(capacity > 0, 'Upload limit too small')
    with evidence.open('rb') as stream:
        index = 1
        while payload := stream.read(capacity):
            member = evidence.name + f'.part{index:06d}'
            filename = PREFIX + f'-results.part{index:06d}.zip'
            wrapper = wrapping.wrapped(member, payload)
            need(len(wrapper) <= upload_limit_bytes, 'Evidence wrapper too large')
            put(work / filename, wrapper)
            manifest['evidence']['parts'].append({'index': index, 'file': filename, 'bytes': len(wrapper),
                'sha256': digest(wrapper), 'member': member, 'member_bytes': len(payload), 'member_sha256': digest(payload)})
            index += 1
    for model in manifest['models'].values():
        for part in model['parts']:
            put(work / part['file'], checked(core / part['file'], part['sha256']).read_bytes())
    put(work / 'return-manifest.json', encoded(manifest))
    names = {'return-manifest.json'} | {p['file'] for p in manifest['evidence']['parts']}
    names |= {p['file'] for model in manifest['models'].values() for p in model['parts']}
    need(all((work / name).stat().st_size <= upload_limit_bytes for name in names), 'Upload member exceeds limit')
    target = work / (PREFIX + '-upload.zip')
    if not target.exists():
        temporary = target.with_suffix('.tmp')
        need(not temporary.exists(), 'Incomplete archive preserved')
        with ZipFile(temporary, 'w', compression=ZIP_STORED) as archive:
            for name in sorted(names):
                entry = wrapping.info(name)
                entry.file_size = (work / name).stat().st_size
                with (work / name).open('rb') as incoming, archive.open(entry, 'w') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        temporary.rename(target)
    return verify_package(work)


def verify_package(work):
    import io
    from zipfile import ZipFile
    manifest = read(work / 'return-manifest.json')
    if PROFILE != 'r113':
        need(manifest.get('experiment') == EXPERIMENT and manifest.get('profile') == PROFILE
             and manifest.get('seed') == recipe()['seed'], 'Return profile differs')
    need(manifest['schema'] == 'training-labels-r113-return-v1' and manifest['status'] == 'completed' and
         set(manifest['models']) == set(ROLES), 'Return identity differs')
    names = {'return-manifest.json'}
    for role, item in [('evidence', manifest['evidence']), *manifest['models'].items()]:
        model = role != 'evidence'
        filename = item['model_file'] if model else item['file']
        need(filename == (role + '-last.pt' if model else PREFIX + '-results.zip'), 'Return filename differs')
        content = io.BytesIO() if not model else None
        total, checksum = 0, hashlib.sha256()
        need(item['parts'], 'Missing return component parts')
        for index, part in enumerate(item['parts']):
            member = filename + ('.part' + str(index).zfill(2) if model else f'.part{index + 1:06d}')
            need(part['member'] == member and part['file'] == (member + '.zip' if model else PREFIX + f'-results.part{index + 1:06d}.zip'),
                 'Part order or filename differs')
            path = checked(work / part['file'], part['sha256'])
            need(path.stat().st_size == part['bytes'] and part['bytes'] <= manifest['upload_limit_bytes'], 'Part size differs')
            with ZipFile(path) as archive:
                need(archive.namelist() == [member] and archive.testzip() is None, 'Part wrapper differs')
                payload = archive.read(member)
            need(len(payload) == part['member_bytes'] and digest(payload) == part['member_sha256'], 'Part payload differs')
            total += len(payload)
            checksum.update(payload)
            if content is not None:
                content.write(payload)
            names.add(part['file'])
        need(total == item['model_bytes' if model else 'bytes'] and checksum.hexdigest() == item['model_sha256' if model else 'sha256'],
             'Reconstructed return component differs')
        if content is not None:
            content.seek(0)
            with ZipFile(content) as archive:
                inventory = json.loads(archive.read('inventory.json'))
                need(set(archive.namelist()) == set(inventory) | {'inventory.json'} and len(archive.namelist()) == len(inventory) + 1 and archive.testzip() is None,
                     'Evidence archive membership differs')
                for name, record in inventory.items():
                    payload = archive.read(name)
                    need(record == {'bytes': len(payload), 'sha256': digest(payload)}, 'Evidence member differs')
    with ZipFile(work / (PREFIX + '-upload.zip')) as archive:
        need(set(archive.namelist()) == names and len(archive.namelist()) == len(names) and archive.testzip() is None, 'Outer archive differs')
        for name in names:
            need(digest(archive.read(name)) == sha(work / name), 'Outer member differs')
    return manifest


def package_fixture(work):
    """Small independent wrapper-integrity check, with explicitly synthetic payloads."""
    from copy import deepcopy
    import random
    import tempfile
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='r113-return-fixture-', dir=work) as name:
        folder = Path(name)
        generator = random.Random(46)
        files = {'fixture.bin': generator.randbytes(40000), 'README.txt': b'Synthetic package check. No trained weights.\n'}
        checkpoints = {}
        for role, size in [('reference', 4096), ('candidate', 6144)]:
            checkpoints[role] = folder / (role + '.pt')
            checkpoints[role].write_bytes(generator.randbytes(size))
        manifest = package_return(folder, files, checkpoints, upload_limit_bytes=8192)
        need(len(manifest['evidence']['parts']) > 1, 'Fixture failed to span wrappers')
        original = (folder / 'return-manifest.json').read_bytes()
        negative = {}
        for tag in ('missing_evidence_part', 'reordered_evidence_parts', 'wrong_model_hash'):
            broken = deepcopy(manifest)
            if tag == 'missing_evidence_part':
                broken['evidence']['parts'].pop()
            elif tag == 'reordered_evidence_parts':
                broken['evidence']['parts'][:2] = reversed(broken['evidence']['parts'][:2])
            else:
                broken['models']['candidate']['model_sha256'] = '0' * 64
            (folder / 'return-manifest.json').write_bytes(encoded(broken))
            try:
                verify_package(folder)
            except (RuntimeError, ValueError) as error:
                negative[tag] = str(error)
            else:
                raise RuntimeError('Malformed wrapper accepted: ' + tag)
            finally:
                (folder / 'return-manifest.json').write_bytes(original)
        need(package_return(folder, files, checkpoints, upload_limit_bytes=8192) == manifest, 'Compatible package rerun changed')
        return {'schema': 'training-labels-r113-packaging-fixture-v1', 'status': 'passed',
                'fixture_limit_bytes': 8192, 'evidence_parts': len(manifest['evidence']['parts']),
                'negative_cases_rejected': negative, 'compatible_rerun_exact': True,
                'scope': 'Synthetic bytes verify bounded evidence and modelpart wrappers. No model or inference result.'}


def package(root, work, archive):
    plan = verify_evaluation(root, work, archive)
    files = {name: (work / name).read_bytes() for name in ['staging.json', 'paired-training-trace.json', 'evaluation/summary.json',
        'evaluation/details.json.gz', 'evaluation/native-predictions.json.gz', 'evaluation/native-stage-arrays.npz', 'evaluation/traces.json']}
    for mode in ('cpu-prefix', 'trial', 'train'):
        for role in ROLES:
            name = run_name(role, mode)
            for path in backup_paths(mode):
                if path != 'fit/weights/last.pt':
                    files[name + '/' + path] = (work / name / path).read_bytes()
            log = work / (name + '.log')
            if log.is_file():
                files['logs/' + name + '.txt'] = log.read_bytes()
    for role, entries in plan['roles'].items():
        folder = work / 'datasets' / role
        files['datasets/' + role + '/data.yaml'] = (folder / 'data.yaml').read_bytes()
        for row in entries:
            files['datasets/' + role + '/' + row['label']] = checked(folder / row['label'], row['label_sha256']).read_bytes()
    for name, expected in plan['source_files_sha256'].items():
        files['source/' + name] = checked(root / name, expected).read_bytes()
    for name, expected in plan['provenance_sha256'].items():
        files['inputs/' + name] = checked(work / 'inputs' / name, expected).read_bytes()
    files['inputs/source-manifest.json'] = checked(root / 'data/manifest.json', r47.ORIGINAL_MANIFEST_SHA).read_bytes()
    for name, item in plan['references'].items():
        files['references/' + name + '/manifest.json'] = checked(root / item['manifest_path'], item['manifest_sha256']).read_bytes()
        for identity, row in item['labels'].items():
            files['references/' + name + '/labels/' + identity + '.txt'] = checked(root / row['path'], row['sha256']).read_bytes()
    files['protocol.json'] = (root / PROTOCOL_PATH).read_bytes()
    from initialization_r104 import TARGET_YAML
    files['source/' + TARGET_YAML] = (root / TARGET_YAML).read_bytes()
    files['README.txt'] = ('Actual R104 TRAIN labels versus the frozen two-file R113 amendment. Same142images and beta2QFL.\n'
        'Fixed200epochs,463updates,28400image presentations perarm. Identical initial states and consumed image pixels.\n'
        'R111666-front development evaluation. One-to-one primary, one-to-many secondary. No automatic model promotion.\n'
        'CPU/GPU prefixes are separate execution checks. Final metrics do not prove independent-scene generalization or convergence.\n').encode()
    if PROFILE == 'r121-seed47':
        files['README.txt'] = ('Fixed seed47 confirmation of the original versus two-file corrected TRAIN labels.\n'
            'Same142images, identical supplied epoch173 initial tensors, beta2QFL and existing output settings.\n'
            'Fixed200epochs,463updates,28400image presentations perarm; final epoch native EMA only.\n'
            'R116666-front current reference is primary; frozen R111666-front reference measures replication.\n'
            'Both references use the same40detector forwards; no added learning-trajectory forwards.\n'
            'Report misses,total extras,duplicate/other extras,and all corner outcomes. No automatic promotion or best-seed selection.\n'
            'All20development and106TRAIN new_* photographs share one trimmed video; other36TRAIN origins remain unknown.\n'
            'This is conditional training repeatability on reused development images, not independent-video validation.\n').encode()
    return package_return(work, files, {r: work / r / 'fit/weights/last.pt' for r in ROLES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('source-check', 'prepare', 'verify', 'cpu-prefix', 'trial', 'train',
        'run-pair', 'evaluate', 'verify-evaluation', 'package', 'verify-package', 'package-fixture'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--source-revision', required=True)
    parser.add_argument('--script-sha256', required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--inputs-dir', type=Path)
    parser.add_argument('--download-inputs', action='store_true')
    parser.add_argument('--role', choices=ROLES, default='candidate')
    parser.add_argument('--backup-dir', type=Path)
    parser.add_argument('--profile', choices=PROFILES, default='r113')
    args = parser.parse_args()
    configure_profile(args.profile)
    root, work = args.root.resolve(), args.work.resolve()
    contract = source_check(root, args.source_revision, args.script_sha256)
    if args.command == 'source-check':
        return
    need(root != work and not work.is_relative_to(root) and not root.is_relative_to(work), 'Source and work must be separate')
    if args.command == 'package-fixture':
        print(json.dumps(package_fixture(work), indent=2))
        return
    backup = args.backup_dir.resolve() if args.backup_dir else None
    if backup is not None:
        need(all(backup != p and not backup.is_relative_to(p) and not p.is_relative_to(backup) for p in (root, work)),
             'Backup, source and work must be separate')
        backup.mkdir(parents=True, exist_ok=True)
    if args.command == 'verify-package':
        print(json.dumps(verify_package(work), indent=2))
        return
    archive = args.archive.resolve() if args.archive else prior.obtain_archive(work / 'cache/pr137')
    if args.command == 'prepare':
        inputs = (args.inputs_dir or work / 'cache/assets').resolve()
        if args.download_inputs:
            plan, _, _ = label_plan(root, archive)
            r47.obtain_inputs(root, inputs)
            cohort.obtain_supplementary(root, inputs, plan['roles']['reference'])
        prepare(root, work, archive, inputs, contract)
    elif args.command == 'verify':
        verify_stage(root, work, archive)
    elif args.command in ('cpu-prefix', 'trial', 'train'):
        plan = verify_stage(root, work, archive)
        restore_completed_backup(root, work, backup, plan, args.role, args.command)
        train(root, work, archive, args.role, args.command)
        save_completed_backup(root, work, backup, plan, args.role, args.command)
    elif args.command == 'run-pair':
        run_pair(root, work, archive, backup)
    elif args.command in ('evaluate', 'verify-evaluation'):
        (evaluate if args.command == 'evaluate' else verify_evaluation)(root, work, archive)
    else:
        print(json.dumps(package(root, work, archive), indent=2))


if __name__ == '__main__':
    main()
