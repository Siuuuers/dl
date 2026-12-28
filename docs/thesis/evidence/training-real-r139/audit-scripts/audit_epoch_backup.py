"""Independently bind each actual CPU pilot's persistent epoch backup."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--work', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
checks = 0

def need(ok, why):
    global checks
    if not ok:
        raise AssertionError(why)
    checks += 1

def sha(path):
    need(path.is_file() and not path.is_symlink(), str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

outputs = {}
for role in ('reference', 'candidate'):
    run = a.work / ('cpu-pilot-' + role)
    receipt = read(run / 'receipt.json')
    need(receipt['backup']['enabled'], 'Actual backup disabled')
    backup = Path(receipt['backup']['directory'])
    latest = read(backup / 'latest.json')
    local_index = read(run / 'backup-latest.json')
    need(local_index.pop('directory') == str(backup) and local_index == latest, 'Local backup locator differs')
    need(latest['source'] == receipt['source'] and latest['role'] == role and latest['mode'] == 'cpu-pilot'
         and latest['epoch'] == 1 and latest['partial_optimizer_resume_supported'] is False
         and latest['automatic_restore_supported'] is False, 'Backup scope or identity differs')
    generation = backup / latest['generation']
    need(sha(generation / 'manifest.json') == latest['generation_manifest_sha256'], 'Generation manifest differs')
    manifest = read(generation / 'manifest.json')
    need(manifest['source'] == receipt['source'] and manifest['role'] == role
         and manifest['mode'] == 'cpu-pilot' and manifest['epoch'] == 1, 'Generation identity differs')
    for name, descriptor in manifest['files'].items():
        path = generation / name
        need(sha(path) == descriptor['sha256'] and path.stat().st_size == descriptor['bytes'], 'Generation artifact differs')
    for name, descriptor in latest['fixed_files'].items():
        path = backup / name
        need(sha(path) == sha(a.work / name) == descriptor['sha256']
             and path.stat().st_size == descriptor['bytes'], 'Fixed source/staging differs')
    rows = []
    next_offset = 0
    need(len(latest['trace_chunks']) == 1, 'CPU pilot should have one complete trace chunk')
    for chunk in latest['trace_chunks']:
        path = backup / chunk['file']
        need(sha(path) == chunk['sha256'] and path.stat().st_size == chunk['bytes'], 'Trace chunk differs')
        need(chunk['source_byte_start'] == next_offset and chunk['source_byte_end'] == next_offset + chunk['bytes'], 'Trace offset gap')
        next_offset = chunk['source_byte_end']
        rows.extend(json.loads(line) for line in path.open())
    original_trace = run / 'consumed-batches.jsonl'
    need(next_offset == original_trace.stat().st_size and rows == [json.loads(line) for line in original_trace.open()], 'Backup trace is not exact consumed trace')
    need(len(rows) == 36 and sum(len(r['image_ids']) for r in rows) == 142, 'Backup actual coverage differs')
    epoch_receipt = read(generation / 'epoch-receipt.json')
    need(epoch_receipt['run_complete'] is False and epoch_receipt['partial_optimizer_resume_supported'] is False
         and epoch_receipt['status'] == 'native-validation-and-save-complete', 'Epoch backup overclaims completion')
    need(epoch_receipt['training_receipt_so_far']['epochs'] == [1]
         and epoch_receipt['training_receipt_so_far']['steps'] == 13
         and epoch_receipt['training_receipt_so_far']['batches'] == 36, 'Epoch receipt captured wrong phase')
    need(sha(backup / 'completed-run-receipt.json') == sha(run / 'receipt.json'), 'Completed receipt differs')
    completion = read(backup / 'completion.json')
    need(completion['source'] == receipt['source'] and completion['role'] == role and completion['mode'] == 'cpu-pilot', 'Completion identity differs')
    need(completion['latest_index_sha256'] == sha(backup / 'latest.json'), 'Completion latest binding differs')
    need(sha(generation / 'native-epoch-last.pt') == sha(run / 'fit/weights/last.pt'), 'CPU native epoch checkpoint differs')
    outputs[role] = dict(directory=str(backup), epoch=1, trace_rows=36, images=142, updates=13,
                         native_checkpoint_sha256=sha(generation / 'native-epoch-last.pt'),
                         latest_index_sha256=sha(backup / 'latest.json'),
                         completed_receipt_sha256=sha(backup / 'completed-run-receipt.json'))
report = dict(schema='r139-independent-epoch-backup-audit-v1', status='pass', checks_passed=checks,
              actual_cpu_epoch_backups=outputs, native_model_calls=0, optimizer_updates=0,
              limits=['This verifies persisted CPU epoch evidence, not interrupted optimizer continuation.',
                      'GPU execution, Drive filesystem behavior and 200-pass backup duration were not exercised here.'])
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
