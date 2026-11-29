#!/usr/bin/env python3
"""Audit R77 return identities and recorded execution contract without model code.

Uses the Python standard library only. It does not import the training/evaluation
implementation, unpickle checkpoints, run inference, or change existing evidence.

Adapted from the frozen R76 independent verifier: R77 pins and metadata are
explicitly bound; the seed-46 input archive is checked before deriving seed47.
New checks independently enumerate source imports, compare frozen sources,
validate complete settings, and contrast recorded seed order/input identities.
"""
import argparse
import ast
from collections import Counter
import csv
import datetime
import gzip
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
from zipfile import ZipFile

SOURCE = '4587a24b1b94d8668f2665a6a26a73e29b57d293'
RETURN = 'f81fa28d41b189cb961467558190c193ca5cf72c'
NOTEBOOK_COMMIT = 'fb19fa16499f0eabefe54e187342b14f15e0f454'
NOTEBOOK_SHA = 'badac46a63c41e5a2905ad18166b9f6fe40c0bf048c6b48801cb893b85037b2c'
DRIVER = '07a15c6aaa2455c0960eebe634c39679eef601f6e094798796b2ad07de3e7191'
EVIDENCE = '40b48566cb148213c651718b3545e1323f23e98cd4c099b222f856add801c7b9'
PLAN = '3e3c5f061e711c2d5096b7728061128c16c32c8a6d388019d92c7626de15af7d'
SOURCE_JSON = '52a231c7113063a4eeefadf0377b80804528b5e6a3288485d79a307f58c43143'
INITIALIZER = 'e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e'
PR158 = '33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974'
PR158_PLAN = '2eb13bd2cb4b7741ea6825da58158f1f43bd0ca6660098b2de1707434146d642'
ROWS = 'c280d9dd1ead78d60ba5fd7aefd0ccb7c18eed924e2f032f420db94c7de40d4f'
R73_MANIFEST = '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
ARMS = ('native_decay', 'constant_many')
RETURN_FOLDER = 'results/t4/baomai-branch-schedule-r77-t4-001'
R73_FOLDER = 'data/reviews/fronts-2026-11-29-r73'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def git_tree(repo, commit):
    raw = subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-rz', commit])
    result = {}
    for row in raw.split(b'\0'):
        if not row:
            continue
        header, name = row.split(b'\t', 1)
        mode, kind, identity = header.decode().split()
        result[name.decode()] = {'mode': mode, 'kind': kind, 'git_blob': identity}
    return result


def check_zip(archive):
    names = archive.namelist()
    need(len(names) == len(set(names)), 'Duplicate archive member names')
    need(all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names), 'Unsafe archive member path')
    need(archive.testzip() is None, 'Archive CRC check failed')
    return names


def label_counts(payloads):
    objects = known = empty = 0
    for payload in payloads:
        rows = [[float(x) for x in row.split()] for row in payload.decode().splitlines() if row.strip()]
        empty += not rows
        for row in rows:
            need(len(row) == 11 and all(math.isfinite(x) for x in row), 'Invalid pose label row')
            need(row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2), 'Unexpected class or visibility')
            known += (row[7] == 2) + (row[10] == 2)
        objects += len(rows)
    return {'images': len(payloads), 'objects': objects, 'known_corners': known,
            'unavailable_corners': objects * 2 - known, 'empty_images': empty}


def independent_schedule(arm, epoch):
    final = .1 if arm == 'native_decay' else .8
    many = .8 if epoch == 1 else (1 - (epoch - 1) / 29) * (.8 - final) + final
    return {'updates': epoch - 1, 'one2many': many, 'one2one': 1 - many, 'final_o2m': final}


def optimizer_indices(epochs=30, photographs=137, batch=4, nominal_batch=64):
    batches_per_epoch = math.ceil(photographs / batch)
    warmup_batches = max(round(3.0 * batches_per_epoch), 100)
    last = -1
    result = []
    for step in range(epochs * batches_per_epoch):
        accumulation = max(1, round(1 + (nominal_batch / batch - 1) * min(step, warmup_batches) / warmup_batches))
        if step - last >= accumulation:
            result.append(step)
            last = step
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source_tree, return_tree = git_tree(args.repo, SOURCE), git_tree(args.repo, RETURN)
    manifest_bytes = (args.pack / 'return-manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    need(manifest['status'] == 'completed' and manifest['schema'] == 'paired-model-return-r61-v1', 'Return manifest status/schema differs')
    expected_pack = {name[len(RETURN_FOLDER) + 1:]: row for name, row in return_tree.items() if name.startswith(RETURN_FOLDER + '/')}
    need(set(p.name for p in args.pack.iterdir() if p.is_file()) == set(expected_pack), 'Returned pack file set differs from pinned Git commit')
    pack_inventory = {}
    for name, tree_row in expected_pack.items():
        data = (args.pack / name).read_bytes()
        need(tree_row['mode'] == '100644' and tree_row['kind'] == 'blob' and git_blob(data) == tree_row['git_blob'], 'Git return blob mismatch: ' + name)
        pack_inventory[name] = {'bytes': len(data), 'sha256': sha(data), **tree_row}
    evidence = (args.pack / manifest['evidence_file']).read_bytes()
    need(len(evidence) == manifest['evidence_bytes'] == 3806365 and sha(evidence) == manifest['evidence_sha256'] == EVIDENCE, 'Evidence ZIP identity differs')
    models = {}
    for arm in ARMS:
        item = manifest['models'][arm]
        chunks = []
        for part in item['parts']:
            raw = (args.pack / part['file']).read_bytes()
            need(len(raw) == part['bytes'] and sha(raw) == part['sha256'], 'Checkpoint wrapper identity differs')
            with ZipFile(io.BytesIO(raw)) as wrapper:
                need(check_zip(wrapper) == [part['member']], 'Checkpoint wrapper members differ')
                chunk = wrapper.read(part['member'])
            need(len(chunk) == part['member_bytes'] and sha(chunk) == part['member_sha256'], 'Checkpoint member identity differs')
            chunks.append(chunk)
        model_bytes = b''.join(chunks)
        need(len(model_bytes) == item['model_bytes'] == 21704750 and sha(model_bytes) == item['model_sha256'], 'Reconstructed checkpoint differs')
        with ZipFile(io.BytesIO(model_bytes)) as model_archive:
            model_member_count = len(check_zip(model_archive))
        models[arm] = {'bytes': len(model_bytes), 'sha256': sha(model_bytes), 'parts': len(chunks),
                       'checkpoint_zip_members': model_member_count, 'checkpoint_unpickled': False}
    with ZipFile(io.BytesIO(evidence)) as z:
        names = check_zip(z)
        inventory = json.loads(z.read('inventory.json'))
        need(set(inventory) == set(names) - {'inventory.json'}, 'Evidence inventory membership differs')
        for name, expected in inventory.items():
            raw = z.read(name)
            need(len(raw) == expected['bytes'] and sha(raw) == expected['sha256'], 'Evidence member identity differs: ' + name)
        source = json.loads(z.read('source.json'))
        need(source['commit'] == SOURCE and source['driver_sha256'] == DRIVER and sha(z.read('source.json')) == SOURCE_JSON, 'Source pin differs')
        need(set(n[7:] for n in names if n.startswith('source/')) == set(source['files_sha256']), 'Packaged source file set differs')
        source_bindings = {}
        for name, identity in source['files_sha256'].items():
            raw = z.read('source/' + name)
            need(sha(raw) == identity and git_blob(raw) == source_tree[name]['git_blob'], 'Published source blob differs: ' + name)
            source_bindings[name] = {'sha256': identity, 'git_blob': git_blob(raw)}
        need(source['files_sha256']['scripts/run_branch_schedule_r77.py'] == DRIVER, 'Driver differs')
        # Reconstruct transitive local source closure without executing any source.
        pending = {'run_branch_schedule_r77.py', 'check_branch_schedule_r77.py',
                   'build_branch_schedule_r77_notebook.py', 'validate_branch_schedule_r77.py',
                   'run_branch_schedule_r76.py', 'branch_schedule_r76.py',
                   'check_branch_schedule_r76.py', 'build_branch_schedule_r76_notebook.py'}
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            need('scripts/' + name in source['files_sha256'], 'Missing source dependency: ' + name)
            seen.add(name)
            for node in ast.walk(ast.parse(z.read('source/scripts/' + name))):
                modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
                for module in modules:
                    candidate = module.split('.')[0] + '.py'
                    if 'scripts/' + candidate in source_tree:
                        pending.add(candidate)
        non_script_files = {R73_FOLDER + '/manifest.json',
                            'docs/thesis/evidence/branch-schedule-r76/protocol.json',
                            'docs/thesis/evidence/branch-schedule-r77/protocol.json'}
        non_script_files |= {n for n in source_tree if n.startswith(R73_FOLDER + '/labels/') and n.endswith('.txt')}
        need(set(source['files_sha256']) == {'scripts/' + n for n in seen} | non_script_files,
             'Transitive source closure differs')
        need(len(seen) == 100 and len(source_bindings) == 123, 'Source closure count differs')
        def published_bytes(relative):
            return subprocess.check_output(['git', '-C', str(args.repo), 'show', NOTEBOOK_COMMIT + ':' + relative])
        previous_dir = 'docs/thesis/evidence/branch-schedule-r76-return/'
        previous_source_bytes = published_bytes(previous_dir + 'source.json')
        need(sha(previous_source_bytes) == '3f3041c62ad3a5e86c30b66d74962bd68835f2982a2b0bf5e57472b396be6ab8', 'Previous source identity differs')
        previous_source = json.loads(previous_source_bytes)
        need(all(source['files_sha256'].get(n) == h for n, h in previous_source['files_sha256'].items()),
             'Inherited R76 source changed')
        need(len(previous_source['files_sha256']) == 118, 'Inherited source count differs')
        literals = {}
        for node in ast.parse(z.read('source/scripts/pose_checkpoint.py')).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('ULTRALYTICS_VERSION', 'PINNED_TRAINER_DEFAULTS'):
                    literals[node.targets[0].id] = ast.literal_eval(node.value)
        need(set(literals) == {'ULTRALYTICS_VERSION', 'PINNED_TRAINER_DEFAULTS'}, 'Recipe literal declarations absent')
        plan = json.loads(z.read('plan.json'))
        need(sha(z.read('plan.json')) == PLAN, 'Frozen plan differs')
        protocol = json.loads(z.read('source/docs/thesis/evidence/branch-schedule-r77/protocol.json'))
        need(plan['protocol'] == protocol, 'Plan protocol differs from source')
        need(plan['initial_model']['sha256'] == protocol['initializer_sha256'] == INITIALIZER, 'Initializer pin differs')
        need(plan['final_epoch_selection'] and not plan['automatic_promotion'] and not plan['annotation_values_modified'], 'Selection or annotation contract differs')
        prior_bytes = z.read('inputs/training-labels-pr158.zip')
        need(sha(prior_bytes) == plan['PR158_archive_sha256'] == protocol['PR158_archive_sha256'] == PR158, 'PR158 archive differs')
        with ZipFile(io.BytesIO(prior_bytes)) as old:
            check_zip(old)
            old_plan_bytes = old.read('plan.json')
            need(sha(old_plan_bytes) == PR158_PLAN == plan['PR158_plan_sha256'], 'PR158 plan differs')
            old_plan = json.loads(old_plan_bytes)
            need(sha(encoded(old_plan['roles']['reviewed_labels'])) == ROWS, 'PR158 reviewed role identity differs')
            counts = {}
            for arm in ARMS:
                need(plan['roles'][arm] == old_plan['roles']['reviewed_labels'], 'Reviewed labels or photograph inventory differs')
                counts[arm] = {}
                for split in ('train', 'val'):
                    rows = [r for r in plan['roles'][arm] if r['split'] == split]
                    need(len({r['id'] for r in rows}) == len(rows), 'Duplicate photograph ID')
                    payloads = []
                    for row in rows:
                        raw = old.read('source/' + row['label_source'])
                        need(sha(raw) == row['label_sha256'], 'Reviewed label bytes differ')
                        payloads.append(raw)
                    counts[arm][split] = label_counts(payloads)
                need(counts[arm] == plan['counts'][arm] == old_plan['counts']['reviewed_labels'], 'Independent label counts differ')
            need(old_plan['recipe_settings']['seed'] == 46 and plan['recipe_settings']['seed'] == 47, 'Training seed differs')
            recipe_delta = {key: {'r76': old_plan['recipe_settings'].get(key), 'r77': plan['recipe_settings'].get(key)}
                            for key in set(old_plan['recipe_settings']) | set(plan['recipe_settings'])
                            if old_plan['recipe_settings'].get(key) != plan['recipe_settings'].get(key)}
            need(recipe_delta == {'seed': {'r76': 46, 'r77': 47}}, 'Recipe change exceeds the predeclared seed')
            need(plan['recipe_settings'] == protocol['recipe_settings'] and plan['recipe'] == protocol['recipe'], 'Published recipe differs')
            need(plan['archived_input_recipe'] == old_plan['recipe'] == {
                'recipe_id': 'reviewed-incremental-fronts-seed46-v1',
                'recipe_sha256': 'f18e0a813a1057e1b3ab3a44ea3ce9b2a3e7673cc2bf04ca09b394bfdd8c51b8'}, 'Archived recipe identity differs')
            need(plan['recipe'] == {'recipe_id': 'reviewed-incremental-fronts-seed47-v1',
                'recipe_sha256': 'f65470a7e7f1ff066480cf6fd320fb28883fef2367d92846c2a1a3ca60cecd67'}, 'R77 recipe identity differs')
            for current in (old_plan, plan):
                payload = {'ultralytics_version': literals['ULTRALYTICS_VERSION'], 'recipe': current['recipe_settings'],
                           'resolved_defaults': literals['PINNED_TRAINER_DEFAULTS']}
                need(sha(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()) ==
                     current['recipe']['recipe_sha256'], 'Independent recipe hash differs')

            need(plan['references'] == old_plan['references'], 'Sensitivity reference identities differ')
            reference_counts = {}
            for ref, descriptor in plan['references'].items():
                payloads = []
                for identity, row in descriptor['labels'].items():
                    raw = old.read('source/' + row['path'])
                    need(sha(raw) == row['sha256'], 'Sensitivity label bytes differ')
                    payloads.append(raw)
                reference_counts[ref] = label_counts(payloads)
                need(reference_counts[ref]['objects'] == descriptor['objects'], 'Sensitivity reference count differs')
        r73_raw = z.read('source/' + R73_FOLDER + '/manifest.json')
        need(sha(r73_raw) == R73_MANIFEST == plan['r73_manifest_sha256'], 'R73 manifest differs')
        r73 = json.loads(r73_raw)
        r73_payloads = []
        for identity, row in r73['files'].items():
            raw = z.read('source/' + R73_FOLDER + '/' + row['path'])
            need(sha(raw) == row['sha256'], 'R73 label differs')
            r73_payloads.append(raw)
        reference_counts['r73'] = label_counts(r73_payloads)
        need(reference_counts['r73']['objects'] == 658, 'Primary reference count differs')
        budget = {'batch': 4, 'batches': 1050, 'batches_per_epoch': 35, 'epochs': 30, 'images': 4110,
                  'optimizer_batch_indices': optimizer_indices(), 'steps': 78}
        need(plan['budget_per_arm'] == protocol['budget_per_arm'] == budget, 'Independent training budget differs')
        summary = json.loads(z.read('summary.json'))
        need(summary['schema'] == 'branch-schedule-r77-result-v1' and summary['status'] == 'completed', 'Summary status differs')
        need(summary['training'] and summary['fresh_inference'] and summary['development_only'] and not summary['automatic_promotion'], 'Summary scope flags differ')
        need(summary['plan_sha256'] == PLAN and summary['source_sha256'] == SOURCE_JSON, 'Summary identity differs')
        preflight = json.loads(z.read('preflight.json'))
        need(preflight['status'] == 'passed' and preflight['source'] == source and preflight['plan_sha256'] == PLAN and preflight['counts'] == counts, 'Preflight binding differs')
        guard = json.loads(z.read('cpu-guard.json'))
        need(guard['status'] == 'passed' and guard['optimizer_updates'] == 0 and guard['model_forwards'] == 3, 'CPU guard scope differs')
        for key in ('initial_native_control_candidate_loss_and_gradients_bitwise_equal', 'assignments_unchanged_at_fixed_predictions', 'model_state_restored'):
            need(guard[key] is True, 'CPU guard invariant failed: ' + key)
        need(guard['initializer_sha256'] == INITIALIZER, 'Guard initializer differs')
        for name, identity in guard['source_sha256'].items():
            need(identity == source['files_sha256']['scripts/' + name], 'Guard source differs')
        need(guard['schema'] == 'branch-schedule-r77-cpu-guard-v1' and
             guard['reused_guard_schema'] == 'branch-schedule-r76-cpu-guard-v1' and
             guard['guard_fixture_seed'] == 46 and guard['training_seed'] == 47,
             'R77 guard fixture or training seed binding differs')
        need(guard['plan_sha256'] == PLAN and guard['source_sha256_file'] == SOURCE_JSON,
             'R77 guard plan/source binding differs')
        need(summary['reused_producer_schema'] == 'branch-schedule-r76-result-v1', 'Reused result schema differs')
        replication = plan['replication']
        need(all(d['replication'] == replication for d in (protocol, source, guard, summary)), 'Replication metadata binding differs')
        need(replication['recipe_delta_from_r76'] == recipe_delta and replication['training_seed'] == 47 and
             replication['guard_fixture_seed'] == 46 and replication['new_paired_seeds'] == [47] and
             replication['parent_source_commit'] == previous_source['commit'] and
             replication['parent_recipe'] == old_plan['recipe'] and
             replication['seed_selected_before_r77_training'] is True and
             replication['initializer_fixed_across_arms_and_seeds'] is True and
             replication['guard_fixture_is_training_or_accuracy_run'] is False and
             guard['guard_is_training_or_accuracy_run'] is False, 'Replication scope differs')
        for name, identity in replication['frozen_parent_source_sha256'].items():
            need(identity == source['files_sha256'][name] == previous_source['files_sha256'][name], 'Frozen parent binding differs')
        for arm in ARMS:
            expected_schedule = [independent_schedule(arm, epoch) for epoch in range(1, 31)]
            need(protocol['arms'][arm]['epochs'] == guard['native_schedules'][arm] == expected_schedule, 'Protocol/guard schedule differs')
        need(guard['final_epoch_branch_gradient_ratios'] == {'one2many': 8.0, 'one2one': (1-.8)/(1-.1)}, 'Guard branch ratios differ')
        need(all(math.isfinite(x) and x >= 0 for x in guard['final_epoch_gradient_scaling_max_abs_errors'].values()), 'Nonfinite gradient scaling record')
        need({row['arm'] for row in guard['finite_full_network_final_epoch_gradients']} == set(ARMS), 'Guard gradient arms differ')
        for row in guard['finite_full_network_final_epoch_gradients']:
            need(math.isfinite(row['gradient_l2']) and row['gradient_l2'] > 0 and row['parameter_tensors_with_gradient'] > 0 and
                 all(math.isfinite(x) for x in row['loss_components']), 'Invalid full-network gradient record')
        receipts = {}
        arm_checks = {}
        path_settings = {'data', 'project', 'save_dir'}
        for role in (*ARMS, 'resource-trial'):
            raw = z.read('training/' + role + '/receipt.json')
            receipt = json.loads(raw)
            receipts[role] = receipt
            need(z.read('training/' + role + '/progress.json') == raw, 'Final progress and receipt differ')
            is_trial = role == 'resource-trial'
            arm = 'constant_many' if is_trial else role
            need(receipt['role'] == arm and receipt['trial'] == is_trial and receipt['updated'] is True, 'Training role or updates flag differs')
            need(receipt['status'] == ('trial-complete' if is_trial else 'complete'), 'Training completion differs')
            need(receipt['runtime'] == summary['runtime'] and receipt['plan_sha256'] == PLAN and receipt['source_sha256'] == SOURCE_JSON, 'Runtime or identity binding differs')
            need(all(receipt['settings'][k] == v for k, v in plan['recipe_settings'].items()), 'Actual training settings differ from plan')
            need(all(receipt['settings'][k] == v for k, v in literals['PINNED_TRAINER_DEFAULTS'].items()), 'Resolved trainer defaults differ')
            need(set(receipt['settings']) == set(plan['recipe_settings']) | set(literals['PINNED_TRAINER_DEFAULTS']) |
                 {'model', 'data', 'device', 'project', 'save_dir'}, 'Unexpected trainer setting keys')
            need(receipt['settings']['device'] == '0' and receipt['settings']['workers'] == 0 and receipt['settings']['task'] == 'pose', 'Runtime training routing differs')
            for key in path_settings:
                need((arm if key == 'data' else role) in PurePosixPath(receipt['settings'][key]).parts, 'Unexpected role path')
            if is_trial:
                need(receipt['batches'] == receipt['steps'] == 4 and receipt['optimizer_batch_indices'] == [0, 1, 2, 3], 'Resource trial budget differs')
            else:
                need(receipt['epochs'] == list(range(1, 31)) and all(receipt[k] == budget[k] for k in ('batches', 'images', 'steps', 'optimizer_batch_indices')), 'Observed training budget differs')
                need(receipt['artifacts']['fit/weights/last.pt'] == summary['model_sha256'][arm] == models[arm]['sha256'], 'Selected final checkpoint binding differs')
                csv_bytes = z.read('training/' + arm + '/fit/results.csv')
                need(sha(csv_bytes) == receipt['artifacts']['fit/results.csv'], 'Training CSV identity differs')
                records = list(csv.DictReader(io.StringIO(csv_bytes.decode())))
                need([int(r['epoch']) for r in records] == list(range(1, 31)), 'Training CSV epoch sequence differs')
                need(all(math.isfinite(float(v)) for r in records for v in r.values()), 'Nonfinite training CSV value')
            schedule = receipt['consumed_branch_schedule']
            need(len(schedule) == receipt['batches'], 'Consumed schedule length differs')
            for index, row in enumerate(schedule):
                epoch, batch = divmod(index, 35)
                need(row['epoch'] == epoch + 1 and row['batch'] == batch + 1, 'Consumed schedule ordering differs')
                need(row['schedule'] == independent_schedule(arm, epoch + 1), 'Consumed schedule value differs')
            for key in ('epoch_sample_order_sha256', 'epoch_consumed_tensor_sha256'):
                need(len(receipt[key]) == (0 if is_trial else 30) and all(re.fullmatch('[0-9a-f]{64}', x) for x in receipt[key]), 'Recorded epoch hash inventory differs')
            arm_checks[role] = {'status': receipt['status'], 'batches': receipt['batches'], 'images': receipt['images'], 'steps': receipt['steps'],
                               'epochs_completed': len(receipt['epochs']), 'first_schedule': schedule[0]['schedule'], 'last_schedule': schedule[-1]['schedule'],
                               'csv_duration_seconds': float(records[-1]['time']) if not is_trial else None,
                               'receipt_sha256': sha(raw)}
        same_hashes = {}
        for key in ('initial_state_sha256', 'epoch_sample_order_sha256', 'epoch_consumed_tensor_sha256'):
            need(receipts[ARMS[0]][key] == receipts[ARMS[1]][key], 'Paired initial state/order/tensors differ')
            same_hashes[key] = receipts[ARMS[0]][key]
        previous_contract_bytes = published_bytes(previous_dir + 'independent-execution-contract.json')
        previous_contract = json.loads(previous_contract_bytes)
        need(previous_contract['status'] == 'passed' and previous_contract['source_commit'] == previous_source['commit'], 'Previous execution contract binding differs')
        prior_hashes = previous_contract['matched_recorded_hashes']
        need(same_hashes['initial_state_sha256'] == prior_hashes['initial_state_sha256'], 'Initializer differs across paired seeds')
        across_seed_hash_comparison = {'initial_state_equal': True}
        for key in ('epoch_sample_order_sha256', 'epoch_consumed_tensor_sha256'):
            counts_changed = sum(a != b for a, b in zip(same_hashes[key], prior_hashes[key]))
            need(len(prior_hashes[key]) == 30 and counts_changed == 30, 'Seed order or consumed input hashes failed to change each epoch')
            across_seed_hash_comparison[key + '_epochs_different'] = counts_changed
        settings_changes = {key: [receipts[arm]['settings'][key] for arm in ARMS] for key in receipts[ARMS[0]]['settings']
                            if receipts[ARMS[0]]['settings'][key] != receipts[ARMS[1]]['settings'][key]}
        need(set(settings_changes) == path_settings, 'Extra paired training setting difference')
        need(set(summary['measurement']['references']) == {'r73', 'r50', 'supplied664', 'frozen666'}, 'Evaluation reference set differs')
        need(summary['measurement']['protocol'] == protocol['evaluation'], 'Evaluation protocol differs')
        native = json.loads(gzip.decompress(z.read('native-predictions.json.gz')))
        need(set(native) == set(ARMS), 'Prediction arm set differs')
        val_ids = {r['id'] for r in plan['roles'][ARMS[0]] if r['split'] == 'val'}
        for arm, views in native.items():
            need(set(views) == {'original', 'reflected'} and all(set(rows) == val_ids for rows in views.values()), 'Prediction view/photograph inventory differs')
        notebook = subprocess.check_output(['git', '-C', str(args.repo), 'show', NOTEBOOK_COMMIT + ':notebooks/baomai_branch_schedule_r77.ipynb'])
        need(sha(notebook) == NOTEBOOK_SHA, 'Published notebook identity differs')
        nb = json.loads(notebook)
        need(nb['metadata']['source_commit'] == SOURCE and nb['metadata']['driver_sha256'] == DRIVER, 'Notebook pins differ')
        receipt = {'schema': 'r77-independent-return-contract-audit-v1', 'status': 'passed',
          'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'return_pr': 'https://github.com/Siuuuers/dl/pull/160', 'return_commit': RETURN,
          'source_commit': SOURCE, 'source_driver_sha256': DRIVER,
          'notebook_publish_commit': NOTEBOOK_COMMIT, 'notebook_sha256': NOTEBOOK_SHA,
          'evidence_sha256': EVIDENCE, 'plan_sha256': PLAN, 'source_manifest_sha256': SOURCE_JSON,
          'pack_inventory': pack_inventory, 'models': models, 'evidence_members_verified': len(names),
          'source_files_bound_to_published_git_tree': len(source_bindings), 'source_bindings': source_bindings,
          'source_closure_script_count': len(seen), 'unchanged_inherited_source_files': len(previous_source['files_sha256']),
          'training_seed': 47, 'guard_fixture_seed': 46, 'recipe_delta_from_r76': recipe_delta,
          'across_seed_recorded_hash_comparison': across_seed_hash_comparison,
          'previous_contract_sha256': sha(previous_contract_bytes),
          'adaptation': 'R76 independent audit retained and extended for explicit R77 source closure, recipe/guard identities, and recorded cross-seed controls; no training/evaluation implementation imports.',
          'training_label_counts': counts, 'reference_label_counts': reference_counts,
          'budget_independently_reconstructed': budget, 'observed_arm_contracts': arm_checks,
          'total_consumed_schedule_records_verified': sum(r['batches'] for r in receipts.values()),
          'matched_recorded_hashes': same_hashes, 'paired_settings_differences': settings_changes,
          'runtime': summary['runtime'], 'cpu_guard_status': guard['status'],
          'saved_prediction_image_view_records': sum(len(rows) for views in native.values() for rows in views.values()),
          'automatic_promotion': False, 'development_only': True,
          'limits': ['No training, inference, checkpoint unpickling, or numerical recognition replay was executed in this audit.',
                     'Image byte identities, initialization, consumed augmented tensors, finite-gradient guards and update execution are bound to recorded receipts and immutable source checks; this audit does not independently recreate the original GPU execution.',
                     'All checkpoint bytes, saved source bytes, label bytes, schedule records, budget records and package contents were independently verified.',
                     'The outer upload ZIP is absent from Git; its reported hash is not independently verified here.',
                     'Two paired seeds with one fixed initializer on reused development photographs do not establish seed stability or transfer to independent captures.'],
          'auditor_script_sha256': sha(Path(__file__).read_bytes())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded(receipt))
    print(json.dumps({'status': receipt['status'], 'output': str(args.output), 'output_sha256': sha(args.output.read_bytes()),
                      'source_files': len(source_bindings), 'evidence_members': len(names),
                      'schedule_records': receipt['total_consumed_schedule_records_verified'], 'models': models,
                      'arms': arm_checks}, indent=2))


if __name__ == '__main__':
    main()
