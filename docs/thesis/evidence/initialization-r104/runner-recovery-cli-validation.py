#!/usr/bin/env python3
"""Rehearse exact CPU-prefix backup recovery through the published R104 CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
for name in ('root', 'work', 'backup', 'archive', 'out'):
    parser.add_argument('--' + name, type=Path, required=True)
a = parser.parse_args()
root, work, backup, archive, out = (getattr(a, n).resolve() for n in ('root', 'work', 'backup', 'archive', 'out'))
sys.path.insert(0, str(root / 'scripts'))
import run_initialization_r104 as r
receipt_path = out / 'runner-recovery-validation.json'
receipt = r.read(receipt_path)
source, driver_sha = receipt['source'], receipt['driver_sha256']
r.source_check(root, source, driver_sha)
plan = r.verify_stage(root, work, archive)
before = r.verify_prefix_pair(root, work, plan, 'cpu-prefix')
assert before == receipt['gate_sha256_before']
preserved = out / 'runner-recovery-cli-preserved'
preserved.mkdir(parents=True, exist_ok=False)
commands, logs = {}, {}
for role in r.ROLES:
    name = r.run_name(role, 'cpu-prefix')
    (work / name).rename(preserved / name)
    command = [sys.executable, '-B', str(root / 'scripts/run_initialization_r104.py'), 'cpu-prefix',
        '--root', str(root), '--work', str(work), '--backup-dir', str(backup), '--archive', str(archive),
        '--role', role, '--source-revision', source, '--script-sha256', driver_sha]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = out / ('cli-recovery-' + role + '.log')
    log.write_text(result.stdout)
    assert result.returncode == 0, result.stdout[-8000:]
    assert 'Restored verified completed ' + name in result.stdout
    assert 'Reusing verified completed ' + name in result.stdout
    for relative, expected in receipt['files_before'][role].items():
        assert r.sha(work / name / relative) == expected['sha256']
        assert r.sha(preserved / name / relative) == expected['sha256']
    commands[role] = ['python', '-B', 'scripts/run_initialization_r104.py', 'cpu-prefix',
        '--root', '<pinned-source>', '--work', '<staged-work>', '--backup-dir', '<verified-backup>',
        '--archive', '<verified-pr137-archive>', '--role', role,
        '--source-revision', source, '--script-sha256', driver_sha]
    logs[role] = {'file': log.name, 'sha256': r.sha(log), 'returncode': result.returncode,
                  'restored_completed_backup_message': True, 'reused_completed_prefix_message': True}
after = r.verify_prefix_pair(root, work, plan, 'cpu-prefix')
assert before == after
r.source_check(root, source, driver_sha)
assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip()
receipt['published_cli_recovery'] = {'status': 'passed', 'checker_sha256': r.sha(Path(__file__)),
    'commands': commands, 'logs': logs, 'gate_sha256_before': before, 'gate_sha256_after': after,
    'all_prefix_file_bytes_preserved': True, 'same_consumed_tensors_and_order': True,
    'new_model_constructions': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
    'source_clean_before_and_after': True}
receipt_path.write_bytes(r.encoded(receipt))
cpu_path = out / 'cpu-prefix-validation.json'
cpu = r.read(cpu_path)
cpu['published_cli_backup_restore_reuse_passed'] = True
cpu['recovery_receipt_sha256'] = r.sha(receipt_path)
cpu_path.write_bytes(r.encoded(cpu))
print(json.dumps({'cli_recovery': 'passed', 'same_gate_hashes': after,
    'new_updates': 0, 'source_clean': True, 'recovery_receipt_sha256': r.sha(receipt_path)}, indent=2))
