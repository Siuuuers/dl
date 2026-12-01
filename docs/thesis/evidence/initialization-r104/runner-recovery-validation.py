#!/usr/bin/env python3
"""Verify completed R104 CPU prefixes, then restore their exact persisted bytes.

This check performs no model construction, forward, backward or optimizer step.
The originals are retained in a separate folder after backup restoration.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
SOURCE = '007cecb6e3918b1a1299c31a647648915aa2f0e0'
DRIVER = '86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34'
parser = argparse.ArgumentParser(description=__doc__)
for name in ('root', 'work', 'backup', 'archive', 'out'):
    parser.add_argument('--' + name, type=Path, required=True)
args = parser.parse_args()
root, work, backup, archive, out = (getattr(args, x).resolve() for x in ('root', 'work', 'backup', 'archive', 'out'))
assert out != root and not out.is_relative_to(root)
sys.path.insert(0, str(root / 'scripts'))
import run_initialization_r104 as r


def inventory(folder):
    return {p.relative_to(folder).as_posix(): {'bytes': p.stat().st_size, 'sha256': r.sha(p)}
            for p in sorted(folder.rglob('*')) if p.is_file()}


def clean():
    return not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip()


r.source_check(root, SOURCE, DRIVER)
assert clean()
plan = r.verify_stage(root, work, archive)
current = r.get_runtime('cpu')
receipts = {role: r.verify_run(root, work, plan, role, 'cpu-prefix', current) for role in r.ROLES}
gates_before = r.verify_prefix_pair(root, work, plan, 'cpu-prefix')
before, markers, traces = {}, {}, {}
for role in r.ROLES:
    name = r.run_name(role, 'cpu-prefix')
    before[role] = inventory(work / name)
    assert set(before[role]) == set(r.backup_paths('cpu-prefix'))
    markers[role] = r.backup_marker(backup / name, plan, work, 'cpu-prefix')
    assert markers[role]['files'] == {k: v['sha256'] for k, v in before[role].items()}
    traces[role] = r.trace_rows(work / name)
assert traces['reference'] == traces['candidate']

preserved = out / 'runner-recovery-preserved'
preserved.mkdir(parents=True, exist_ok=False)
for role in r.ROLES:
    name = r.run_name(role, 'cpu-prefix')
    (work / name).rename(preserved / name)
for role in r.ROLES:
    r.restore_completed_backup(root, work, backup, plan, role, 'cpu-prefix')
    r.verify_run(root, work, plan, role, 'cpu-prefix', current)

after = {role: inventory(work / r.run_name(role, 'cpu-prefix')) for role in r.ROLES}
gates_after = r.verify_prefix_pair(root, work, plan, 'cpu-prefix')
assert after == before and gates_after == gates_before
assert all(inventory(preserved / r.run_name(role, 'cpu-prefix')) == before[role] for role in r.ROLES)
assert all(r.trace_rows(work / r.run_name(role, 'cpu-prefix')) == traces[role] for role in r.ROLES)
for role in r.ROLES:
    r.save_completed_backup(root, work, backup, plan, role, 'cpu-prefix')
    assert r.backup_marker(backup / r.run_name(role, 'cpu-prefix'), plan, work, 'cpu-prefix') == markers[role]
r.source_check(root, SOURCE, DRIVER)
assert clean()

stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
recovery = {'schema': 'initialization-r104-cpu-prefix-recovery-v1', 'status': 'passed',
    'completed_at_utc': stamp, 'source': SOURCE, 'driver_sha256': DRIVER,
    'checker_sha256': r.sha(Path(__file__)), 'staging_sha256': r.sha(work / 'staging.json'),
    'scope': 'Real completed CPU-prefix artifacts were relocated, restored from verified backups, and compared byte for byte. No full training-arm recovery was simulated.',
    'files_before': before, 'files_after': after, 'gate_sha256_before': gates_before, 'gate_sha256_after': gates_after,
    'exact_files_preserved': True, 'exact_gate_identities_preserved': True,
    'exact_consumed_tensors_and_order_preserved': True, 'compatible_backup_rerun_exact': True,
    'originals_preserved_separately': True, 'source_clean_before_and_after': True,
    'new_model_constructions': 0, 'new_model_forwards': 0, 'new_backwards': 0, 'new_optimizer_updates': 0}
(out / 'runner-recovery-validation.json').write_bytes(r.encoded(recovery))

summary = {'schema': 'initialization-r104-native-cpu-prefix-validation-v1', 'status': 'passed',
    'completed_at_utc': stamp, 'source': SOURCE, 'driver_sha256': DRIVER,
    'staging_sha256': r.sha(work / 'staging.json'), 'runtime': current,
    'source_checks': 'Strict published CLI source/driver/protocol checks passed before production-prefix commands; strict checks also passed before and after this recovery audit.',
    'scope': 'Both initializers completed two native training batches and two real optimizer updates at imgsz320/batch2 on the complete staged reviewed142 cohort. This is a reduced prefix, not a full epoch, GPU memory test, 200-epoch result or recognition result.',
    'paired_consumed_tensors_and_image_order_exact': True,
    'different_initial_states_verified': True, 'roles': {},
    'total_training_batches_in_recorded_prefixes': sum(x['batches'] for x in receipts.values()),
    'total_optimizer_updates_in_recorded_prefixes': sum(x['steps'] for x in receipts.values()),
    'additional_optimizer_updates_during_verification': 0,
    'full_resolution_gpu_prefixes_executed': False, 'full_training_executed': False}
for role, receipt in receipts.items():
    summary['roles'][role] = {'receipt_sha256': gates_after[role], 'files': after[role],
        'mode': receipt['mode'], 'status': receipt['status'], 'batches': receipt['batches'],
        'images': receipt['images'], 'steps': receipt['steps'], 'epochs_completed': receipt['epochs'],
        'optimizer_batch_indices': receipt['optimizer_batch_indices'], 'actual_parameters_updated': receipt['updated'],
        'initial_state_sha256': receipt['initial_state_sha256'],
        'construction_state_sha256': receipt['construction_state_sha256'],
        'constructor_canonical_state_sha256': receipt['initialization']['initial_state_sha256'],
        'initializer_source': receipt['initializer_source'], 'transferred_tensors': receipt['initialization']['transferred_tensors'],
        'newly_initialized_tensors': receipt['initialization']['newly_initialized_tensors'],
        'consumed_batches_sha256': receipt['consumed_batches_sha256'], 'consumed_batches': traces[role],
        'actual_loader': receipt['actual_loader'], 'elapsed_seconds': receipt['elapsed_seconds'],
        'recipe': receipt['recipe']}
summary['state_hash_note'] = 'Runner raw-stream state hashes and constructor canonical per-tensor state hashes use different encodings. Equality is asserted only within the same encoding.'
(out / 'cpu-prefix-validation.json').write_bytes(r.encoded(summary))
print(json.dumps({'recovery': 'passed', 'same_gate_hashes': gates_after,
    'new_updates': 0, 'recorded_prefix_updates': summary['total_optimizer_updates_in_recorded_prefixes'],
    'source_clean': clean(), 'files': ['runner-recovery-validation.json', 'cpu-prefix-validation.json']}, indent=2))
