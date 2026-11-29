#!/usr/bin/env python3
"""Audit R76 return identities and recorded execution contract without model code.

Uses the Python standard library only. It does not import the training/evaluation
implementation, unpickle checkpoints, run inference, or change repository files.
"""
import argparse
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

SOURCE = '0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed'
RETURN = '31cad55b89772ac4ca4ad46e63b0c1655b6ce022'
NOTEBOOK_COMMIT = '9c142e01d95b1b21b4c1ec3f09045930f05a2b76'
NOTEBOOK_SHA = '32d02dbf33868ce7f07d12cca77135ca03b4c05542d4f0f7e4180f60276298a0'
DRIVER = '42d069c48407fe42d46fd65e8d6f95c0a04f334bc23b871fc42bcb397fa0eef8'
EVIDENCE = 'fa9a376ff42a457b1c3d7147f2c1a90dbce9e9e3585234c53bd95aed3cf1581d'
PLAN = 'fbd84b7e461644afbf31198ee1e6ad964984f81afa4c2b6496232c14cad0aabc'
SOURCE_JSON = '3f3041c62ad3a5e86c30b66d74962bd68835f2982a2b0bf5e57472b396be6ab8'
INITIALIZER = 'e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e'
PR158 = '33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974'
PR158_PLAN = '2eb13bd2cb4b7741ea6825da58158f1f43bd0ca6660098b2de1707434146d642'
ROWS = 'c280d9dd1ead78d60ba5fd7aefd0ccb7c18eed924e2f032f420db94c7de40d4f'
R73_MANIFEST = '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
ARMS = ('native_decay', 'constant_many')
RETURN_FOLDER = 'results/t4/baomai-branch-schedule-r76-t4-001'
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
    need(len(evidence) == manifest['evidence_bytes'] == 3784362 and sha(evidence) == manifest['evidence_sha256'] == EVIDENCE, 'Evidence ZIP identity differs')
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
        need(source['files_sha256']['scripts/run_branch_schedule_r76.py'] == DRIVER, 'Driver differs')
        plan = json.loads(z.read('plan.json'))
        need(sha(z.read('plan.json')) == PLAN, 'Frozen plan differs')
        protocol = json.loads(z.read('source/docs/thesis/evidence/branch-schedule-r76/protocol.json'))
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
            need(plan['recipe'] == old_plan['recipe'] and plan['recipe_settings'] == old_plan['recipe_settings'] == protocol['recipe_settings'], 'Training recipe differs')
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
        need(summary['schema'] == 'branch-schedule-r76-result-v1' and summary['status'] == 'completed', 'Summary status differs')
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
        notebook = subprocess.check_output(['git', '-C', str(args.repo), 'show', NOTEBOOK_COMMIT + ':notebooks/baomai_branch_schedule_r76.ipynb'])
        need(sha(notebook) == NOTEBOOK_SHA, 'Published notebook identity differs')
        nb = json.loads(notebook)
        need(nb['metadata']['source_commit'] == SOURCE and nb['metadata']['driver_sha256'] == DRIVER, 'Notebook pins differ')
        receipt = {'schema': 'r76-independent-return-contract-audit-v1', 'status': 'passed',
          'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'return_pr': 'https://github.com/Siuuuers/dl/pull/159', 'return_commit': RETURN,
          'source_commit': SOURCE, 'source_driver_sha256': DRIVER,
          'notebook_publish_commit': NOTEBOOK_COMMIT, 'notebook_sha256': NOTEBOOK_SHA,
          'evidence_sha256': EVIDENCE, 'plan_sha256': PLAN, 'source_manifest_sha256': SOURCE_JSON,
          'pack_inventory': pack_inventory, 'models': models, 'evidence_members_verified': len(names),
          'source_files_bound_to_published_git_tree': len(source_bindings), 'source_bindings': source_bindings,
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
                     'One paired seed on reused development photographs does not establish seed stability or transfer to independent captures.'],
          'auditor_script_sha256': sha(Path(__file__).read_bytes())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded(receipt))
    print(json.dumps({'status': receipt['status'], 'output': str(args.output), 'output_sha256': sha(args.output.read_bytes()),
                      'source_files': len(source_bindings), 'evidence_members': len(names),
                      'schedule_records': receipt['total_consumed_schedule_records_verified'], 'models': models,
                      'arms': arm_checks}, indent=2))


if __name__ == '__main__':
    main()
