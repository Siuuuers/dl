#!/usr/bin/env python3
"""Fixed R139 bank, equal inventories, and source-bound staging for a slot study."""
from __future__ import annotations
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

sys.dont_write_bytecode = True
import run_training_rotation_r127 as rotation
import run_training_labels_r113 as frozen
import real_front_slots_r139 as slots
from evaluate_pose import parse_pose_labels
from verify_pose_candidate import check_geometry

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = 'training-real-r139'
PREFIX = 'baomai-training-real-r139'
PROFILE = 'r139-real-data'
PROTOCOL_PATH = 'docs/thesis/evidence/training-real-r139/protocol.json'
BANK_PATH = 'docs/thesis/evidence/training-real-r139/bank-manifest.json'
BANK_SHA = 'b1830d6594d183a47c6c544cd08ad57dbffaad1517725e5be515269e0db0938e'
BASE_REVISION = 'eec1471846a93324f3e8386f694b8e6195068137'
ROLES = ('reference', 'candidate')
INITIALIZERS = deepcopy(frozen.INITIALIZERS)
need, digest, sha, checked = frozen.need, frozen.digest, frozen.sha, frozen.checked
encoded, put, read, rev = frozen.encoded, frozen.put, frozen.read, frozen.rev


def bank(root=ROOT):
    result = read(checked(root / BANK_PATH, BANK_SHA))
    need(result['schema'] == 'r139-reviewed-real-bank-v1' and
         [r['id'] for r in result['records']] == ['frame_0127'], 'Fixed bank membership changed')
    need(result['accepted_global_train_manifest_changed'] is False and
         result['human_adjudicated'] is False and result['no_held_photo_inclusion'] is True,
         'Bank qualification scope changed')
    ledger = read(checked(root / result['review_ledger_path'], result['review_ledger_sha256']))
    reviewed = {r['image_id']: r for r in ledger['images']}
    for entry in result['records']:
        decision = reviewed[entry['id']]
        need(decision['annotation_complete'] and decision['whole_photo_status'] == 'complete_candidate'
             and not decision['holds'] and not any(r['decision'] == 'hold' for r in decision['rows']),
             'Held photograph cannot enter the bank')
        data = checked(root / entry['label_source'], entry['label_sha256']).read_text()
        objects = parse_pose_labels(data, 1280, 720, entry['id'])
        check_geometry(objects, 1280, 720, entry['id'])
        groups = {str(i): sum(sum(p[2] == 2 for p in obj['keypoints']) == i for obj in objects)
                  for i in range(3)}
        need(len(objects) == 43 and groups == {'0': 0, '1': 10, '2': 33} and
             decision['image_sha256'] == entry['image_sha256'] and
             decision['candidate_label_sha256'] == entry['label_sha256'], 'Bank content differs')
    return result


def recipe(role='reference'):
    need(role in ROLES, 'Unknown role')
    return deepcopy(rotation.recipe('candidate'))


def reference_specs():
    return rotation.reference_specs()


def budget():
    result = frozen.expected_budget(142, recipe())
    need((result['batches'], result['images'], result['steps']) == (7200, 28400, 463), 'Budget changed')
    result['ordinary_once_per_image_per_epoch'] = False
    result['staged_train_images'] = 143
    result['consumed_image_slots_per_pass'] = 142
    return result


def protocol():
    parent = rotation.protocol()
    return {
        'schema': 'training-real-r139-protocol-v1', 'experiment': EXPERIMENT, 'profile': PROFILE,
        'question': 'Effect of replacing one of 142 training-image slots per pass with the fixed reviewed frame_0127, at equal optimizer budget.',
        'base_revision': BASE_REVISION,
        'bank': {'manifest': BANK_PATH, 'sha256': BANK_SHA, 'ids': ['frame_0127'],
                 'global_train_manifest_changed': False, 'human_adjudicated': False},
        'arms': {'reference': '142 existing photographs consumed each pass',
                 'candidate': 'same 142 slots, one declared nonempty old identity replaced with frame_0127'},
        'recipes': {role: recipe(role) for role in ROLES}, 'recipe': recipe(),
        'initializers': INITIALIZERS, 'architecture': parent['architecture'],
        'native_resolved_defaults': deepcopy(frozen.PINNED_TRAINER_DEFAULTS),
        'loss': parent['loss'], 'criterion_contract': parent['criterion_contract'],
        'runtime': parent['runtime'], 'per_arm_budget': budget(),
        'seed': 47, 'precision': 'FP32', 'workers': 0, 'single_gpu': True,
        'pilot': {'cpu': {'imgsz': 320, 'batch': 4, 'passes': 1, 'configured_epochs': 200},
                  'gpu': {'imgsz': 1280, 'batch': 4, 'passes': 1, 'configured_epochs': 200},
                  'all_bank_images_and_source_rows_required': True,
                  'stop_after_native_validation_and_save': True,
                  'fresh_measured_initialization_after_pilots': True,
                  'recognition_result': False},
        'exposure': {'staged_inventory_each_arm': 143, 'slots_per_pass': 142,
                     'new_presentations_per_candidate_pass': 1, 'passes': 200,
                     'protected_empty_images': 13, 'balanced_omission_nonempty_images': 129,
                     'base_order': 'isolated deterministic 142-ID permutation shared by both arms; not expanded 143 sampling',
                     'old_image_exposure_intentionally_reduced': True,
                     'historical_R127_order_reproduction_claim': False},
        'pairing': {'same_initial_model': True, 'same_optimizer_update_indices': True,
                    'shared_slots_equal_source_images_labels_and_augmented_tensors': True,
                    'substitution_slots_allow_only_declared_source_supervision_differences': True,
                    'realized_transform_draws_and_rng_positions_equal_required': True,
                    'unknown_source_points_canonical_zero': True,
                    'transformed_unknown_point_xy_may_move_visibility_must_remain_zero': True},
        'evaluation': parent['evaluation'], 'references': parent['references'],
        'outcome_policy': parent['outcomes'], 'recording_scope': parent['recording_scope'],
        'checkpoint_selection': 'fixed_final_epoch200_native_EMA_last_pt',
        'continuation': {'fresh_measured_arms': True, 'partial_optimizer_resume': False,
                         'preserve_incomplete_runs': True, 'private_R128_overlay_available': False,
                         'optional_per_epoch_latest_checkpoint_backup': True,
                         'epoch_trace_chunks_retained': True},
        'automatic_promotion': False, 'development_only': True, 'new_threshold_search': False,
        'full_run_runtime_estimate_requires_actual_gpu_pilot': True,
        'source_review_does_not_establish_independent_video_generalization': True,
    }


def local_source_files(root):
    pending = {'real_front_data_r139.py', 'real_front_slots_r139.py',
               'run_training_real_r139.py', 'initialization_r104.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file() and not path.is_symlink(), 'Missing local source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([x.name for x in node.names] if isinstance(node, ast.Import) else
                       [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                child = module.split('.')[0] + '.py'
                if (root / 'scripts' / child).is_file() and child not in seen:
                    pending.add(child)
    return {'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)}


def source_check(root, revision, script_sha):
    need(re.fullmatch(r'[0-9a-f]{40}', revision or '') and
         re.fullmatch(r'[0-9a-f]{64}', script_sha or ''), 'Full source and runner pins required')
    need(rev(root) == revision, 'Source checkout differs')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'],
                                    cwd=root, text=True).strip(), 'Changed source checkout preserved')
    checked(root / 'scripts/run_training_real_r139.py', script_sha)
    closure = local_source_files(root)
    for path, expected in closure.items():
        need(digest(subprocess.check_output(['git', 'show', 'HEAD:' + path], cwd=root)) == expected,
             'Uncommitted source dependency: ' + path)
    bank(root)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    from initialization_r104 import TARGET_YAML, TARGET_YAML_SHA
    checked(root / TARGET_YAML, TARGET_YAML_SHA)
    return {'source': revision, 'script_sha256': script_sha, 'source_files_sha256': closure}


def label_plan(root, archive):
    # Preserve the complete historical byte audit and accepted two-file correction.
    old, old_payload, provenance = rotation.label_plan(root, archive)
    base = deepcopy(old['roles']['reference'])
    need(old['roles']['reference'] == old['roles']['candidate'] and
         old['counts']['reference']['train'] == [142, 3998, 7259, 737, 13], 'Accepted base cohort changed')
    selected = bank(root)
    union = deepcopy(base)
    payload = dict(old_payload['reference'])
    for entry in selected['records']:
        identity = entry['id']
        need(identity not in {r['id'] for r in base} and
             entry['image_sha256'] not in {r['image_sha256'] for r in base}, 'Bank duplicates accepted data')
        label = checked(root / entry['label_source'], entry['label_sha256']).read_bytes()
        union.append({'id': identity, 'split': 'train', 'source_kind': 'r138_reviewed_complete',
                      'image_source': entry['image_source'], 'image': 'images/train/' + identity + '.jpg',
                      'label': 'labels/train/' + identity + '.txt', 'label_source': entry['label_source'],
                      'image_sha256': entry['image_sha256'], 'label_sha256': entry['label_sha256']})
        payload[identity] = label
    train = [r for r in base if r['split'] == 'train']
    empty_ids = [r['id'] for r in train if not parse_pose_labels(payload[r['id']].decode(),1280,720,r['id'])]
    inventory = sorted(train, key=lambda r:r['id'])
    schedule = slots.build_schedule([r['id'] for r in train], empty_ids,
                                    source_inventory_sha256=digest(encoded(inventory)),
                                    bank_manifest_sha256=BANK_SHA, seed=47, passes=200)
    counts = {split: list(frozen.util.counts([frozen.util.labels(payload[r['id']],r['id'])
                                           for r in union if r['split'] == split])) for split in ('train','val')}
    need(counts['train'] == [143, 4041, 7335, 747, 13], 'Union inventory census differs')
    plan = deepcopy(old)
    plan.update(schema='baomai-training-real-r139-v1', source=rev(root), experiment=EXPERIMENT, profile=PROFILE,
                source_files_sha256=local_source_files(root), bank_manifest=selected, bank_manifest_sha256=BANK_SHA,
                base_train_inventory=inventory, base_train_inventory_sha256=digest(encoded(inventory)),
                slot_schedule=schedule, roles={r:deepcopy(union) for r in ROLES},
                counts={r:deepcopy(counts) for r in ROLES},
                recipe={'id':'fixed-real-front-slot-r139-v1','settings_by_role':{r:recipe(r) for r in ROLES}},
                protocol=protocol(), protocol_sha256=sha(root / PROTOCOL_PATH),
                budgets={r:budget() for r in ROLES}, evaluation_protocol=protocol()['evaluation'],
                treatment=protocol()['exposure'])
    provenance['r139-bank-manifest.json'] = checked(root / BANK_PATH, BANK_SHA).read_bytes()
    plan['provenance_sha256'] = {name:digest(raw) for name,raw in provenance.items()}
    return json.loads(encoded(plan)), {r:dict(payload) for r in ROLES}, provenance


def obtain_inputs(root, cache, archive):
    frozen.r47.obtain_inputs(root, cache)
    old, _, _ = rotation.label_plan(root, archive)
    frozen.cohort.obtain_supplementary(root, cache, old['roles']['reference'])
    selected = bank(root)
    for entry in selected['records']:
        path = cache / entry['image_source']
        if path.exists():
            checked(path, entry['image_sha256'])
            continue
        url = ('https://media.githubusercontent.com/media/' + selected['source_repository'] + '/' +
               selected['source_commit'] + '/' + entry['source_image_path'])
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
        need(digest(raw) == entry['image_sha256'], 'Downloaded bank image differs')
        put(path, raw)


def prepare(root, work, archive, inputs, source_contract=None):
    root, work = root.resolve(), work.resolve()
    need(root != work and not work.is_relative_to(root) and not root.is_relative_to(work),
         'Keep source and execution work separate')
    actual_contract = source_check(root, rev(root), sha(root / 'scripts/run_training_real_r139.py'))
    if source_contract is not None:
        need(source_contract == actual_contract, 'Provided source contract differs')
    plan, payload, provenance = label_plan(root, archive)
    need(plan['source'] == actual_contract['source'] and
         plan['source_files_sha256'] == actual_contract['source_files_sha256'], 'Source contract differs')
    original = read(root / 'data/manifest.json')
    for entry in INITIALIZERS.values():
        put(work / 'initializer' / entry['file'],
            checked(inputs / original['model_checkpoint'], entry['sha256']).read_bytes())
    for role in ROLES:
        folder = work / 'datasets' / role
        for entry in plan['roles'][role]:
            raw = checked(inputs / entry['image_source'], entry['image_sha256']).read_bytes()
            need(frozen.cohort.image_size(raw) == (1280,720), 'Original image size differs')
            put(folder / entry['image'], raw)
            put(folder / entry['label'], payload[role][entry['id']])
        put(folder / 'data.yaml', encoded(frozen.cohort.dataset_config(folder)))
    for name, raw in provenance.items():
        put(work / 'inputs' / name, raw)
    put(work / 'staging.json', encoded(plan))
    put(work / 'source-contract.json', encoded(actual_contract))
    return verify_stage(root, work, archive)


def verify_stage(root, work, archive):
    expected, payload, provenance = label_plan(root, archive)
    plan = read(work / 'staging.json')
    need(plan == expected, 'Staging manifest differs from frozen sources')
    need(read(work / 'source-contract.json') == {
        'source': plan['source'],
        'script_sha256': plan['source_files_sha256']['scripts/run_training_real_r139.py'],
        'source_files_sha256': plan['source_files_sha256'],
    }, 'Saved source contract differs from staged sources')
    need(plan['roles']['reference'] == plan['roles']['candidate'], 'Union inventories differ')
    for role in ROLES:
        folder = work / 'datasets' / role
        need(read(folder/'data.yaml') == frozen.cohort.dataset_config(folder), 'Dataset YAML differs')
        for entry in plan['roles'][role]:
            checked(folder/entry['image'],entry['image_sha256'])
            label = checked(folder/entry['label'],entry['label_sha256']).read_bytes()
            need(label == payload[role][entry['id']], 'Staged label bytes differ')
            objects = parse_pose_labels(label.decode(),1280,720,entry['id'])
            check_geometry(objects,1280,720,entry['id'])
        for split in ('train','val'):
            for kind,key in [('images','image'),('labels','label')]:
                actual={p.relative_to(folder).as_posix() for p in (folder/kind/split).iterdir() if p.is_file()}
                want={r[key] for r in plan['roles'][role] if r['split']==split}
                need(actual == want, 'Unexpected staged file membership: '+role+'/'+kind+'/'+split)
    for name, raw in provenance.items():
        need((work/'inputs'/name).read_bytes() == raw, 'Provenance bytes differ: '+name)
    for entry in INITIALIZERS.values():
        checked(work/'initializer'/entry['file'],entry['sha256'])
    return plan
