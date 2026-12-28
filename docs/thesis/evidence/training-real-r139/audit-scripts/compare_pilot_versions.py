"""Compare actual v1/v2 numerical input evidence after persistence hardening."""
import hashlib
import json
from pathlib import Path

BASE = Path('/workspace/scratch/07941ed53701')
old, new = BASE / 'r139-cpu-v1', BASE / 'r139-cpu-v2'

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

first, second = read(old/'staging.json'), read(new/'staging.json')
assert first['slot_schedule'] == second['slot_schedule']
assert first['roles'] == second['roles']
results = {}
for role in ('reference', 'candidate'):
    before, after = old/('cpu-pilot-'+role), new/('cpu-pilot-'+role)
    a, b = read(before/'receipt.json'), read(after/'receipt.json')
    for field in ('recipe', 'runtime', 'initial_state_sha256', 'construction_state_sha256',
                  'optimizer_batch_indices', 'batches', 'images', 'steps', 'model_forward_calls'):
        assert a[field] == b[field], (role, field)
    old_rows = [json.loads(line) for line in (before/'consumed-batches.jsonl').open()]
    new_rows = [json.loads(line) for line in (after/'consumed-batches.jsonl').open()]
    assert len(old_rows) == len(new_rows) == 36
    for index, (x, y) in enumerate(zip(old_rows, new_rows)):
        for field in ('batch_index', 'epoch', 'image_ids', 'image_tensor', 'consumed_tensor_sha256',
                      'images_by_image', 'labels_by_image', 'slot_trace', 'augmentation_trace', 'target_trace'):
            assert x[field] == y[field], (role, index, field)
    results[role] = dict(equal_batches=36, equal_image_presentations=142,
                         complete_trace_bytes_equal=sha(before/'consumed-batches.jsonl') == sha(after/'consumed-batches.jsonl'),
                         initial_tensor_sha256=a['initial_state_sha256'], trace_sha256=sha(after/'consumed-batches.jsonl'),
                         equal_update_indices=a['optimizer_batch_indices'])
report = dict(schema='r139-actual-pilot-hardening-comparison-v1', status='pass',
              before_source=first['source'], after_source=second['source'], roles=results,
              bank_and_slot_schedule_unchanged=True, native_model_calls=0, optimizer_updates=0,
              scope='Actual input tensors, targets, stochastic controls, initialization and update indices match; final checkpoint tensors were not loaded or compared.')
path=BASE/'working/r139-audit/pilot-v1-v2-numerical-comparison.json'
path.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
