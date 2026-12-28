"""Read-only R139 schedule, native checkpoint and timing review.

Uses archived records and the authenticated native source, not a model runtime.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--native-dir', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
root, native = a.root.resolve(), a.native_dir.resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / 'scripts'))
from real_front_slots_r139 import planned_ids

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

archive = root / 'docs/thesis/evidence/training-real-r139/colab-results/baomai-training-real-r139-diagnostics.zip'
assert sha(archive) == '158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076'
assert sha(native / 'trainer.py') == '7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655'
assert sha(native / 'torch_utils.py') == '274357cc6841205d1eb5a6016ff81bfd2ec961c53d1f689380bd0222ec3b1c33'

with zipfile.ZipFile(archive) as z:
    plan = json.loads(z.read('staging.json'))
    receipts = {mode + '-' + role: json.loads(z.read(mode + '-' + role + '/receipt.json'))
                for mode in ('cpu-pilot', 'gpu-pilot') for role in ('reference', 'candidate')}
    estimate = json.loads(z.read('runtime-estimate.json'))
    csv_records = {role: next(csv.DictReader(io.StringIO(z.read('gpu-pilot-' + role + '/fit/results.csv').decode())))
                   for role in ('reference', 'candidate')}

assert plan['protocol']['per_arm_budget']['batches'] == 7200
indices, last = [], -1
for n in range(7200):
    acc = max(1, round(Fraction(1) + Fraction(15*n, 108))) if n < 108 else 16
    if n-last >= acc:
        indices.append(n)
        last = n
assert len(indices) == 463
assert indices == plan['protocol']['per_arm_budget']['optimizer_batch_indices']
first = [i for i in indices if i < 36]
assert first == [0, 1, 2, 3, 5, 7, 9, 12, 15, 19, 23, 28, 34]
assert all(r['optimizer_batch_indices'] == first for r in receipts.values())
assert next(n for n in indices if n > 34) == 41

schedule = plan['slot_schedule']
bank = []
for epoch in range(1, 201):
    names = planned_ids(schedule, 'candidate', epoch)
    slot = names.index('frame_0127')
    batch = 36*(epoch-1) + slot//4
    following = next((n for n in indices if n >= batch), None)
    bank.append({'epoch': epoch, 'slot_zero_based': slot, 'global_batch': batch,
                 'next_scheduled_optimizer_batch': following})
tail = list(range(last+1, 7200))
assert tail == [7199]
tail_photos = []
for global_batch in tail:
    epoch = global_batch//36 + 1
    offset = (global_batch%36)*4
    ids = planned_ids(schedule, 'candidate', epoch)[offset:offset+4]
    assert ids == planned_ids(schedule, 'reference', epoch)[offset:offset+4]
    tail_photos.extend(ids)
assert tail_photos == ['new_000067', 'new_000142']
assert all(row['next_scheduled_optimizer_batch'] is not None for row in bank)
assert bank[-1]['global_batch'] == bank[-1]['next_scheduled_optimizer_batch'] == 7198
updates_per_epoch = Counter(i//36+1 for i in indices)

timings = {role: receipts['gpu-pilot-' + role]['elapsed_seconds'] for role in ('reference', 'candidate')}
rough = sum(timings.values())*200/3600
assert abs(rough-estimate['rough_pair_hours']) < 1e-12

report = {
    'schema': 'r140-r139-native-schedule-continuation-review-v1',
    'status': 'pass', 'recognition_result': False,
    'execution': {'model_forwards': 0, 'optimizer_updates': 0,
                  'native_training_executed': False, 'fresh_process_resume_executed': False},
    'source': {'returned_head': 'edef061fcf7ef9a8d7b877f108898872a0e4f46e',
               'executed_runner_commit': plan['source'],
               'archive_sha256': sha(archive),
               'native_trainer_sha256': sha(native/'trainer.py'),
               'native_torch_utils_sha256': sha(native/'torch_utils.py'),
               'wheel': json.loads((native/'native-source-provenance.json').read_text())},
    'schedule': {'batches': 7200, 'planned_updates': len(indices), 'warmup_batches': 108,
                 'first_epoch_optimizer_indices': first,
                 'next_after_first_epoch': 41,
                 'updates_in_first_three_epochs': [updates_per_epoch[i] for i in (1,2,3)],
                 'updates_per_epoch_histogram': dict(sorted(Counter(updates_per_epoch.values()).items())),
                 'normal_epoch_gradient_reset': False,
                 'final_optimizer_batch': last, 'terminal_unapplied_gradient_batches': tail,
                 'terminal_tail_images_both_arms': tail_photos,
                 'bank_presentations_scheduled_before_an_optimizer_update': len(bank),
                 'bank_schedule': bank,
                 'scope': 'Planned uninterrupted native loop. A batch in an update window does not guarantee a nonzero net gradient or retained target; the full run has not executed.'},
    'checkpoint': {
        'live_fp32_training_model_saved': False,
        'saved_model_field': None,
        'ema_serialization': 'deepcopy of EMA converted to FP16',
        'adam_moments_preserved_fp32_by_converter': ['step','exp_avg','exp_avg_sq'],
        'pending_gradients_saved': False, 'local_last_opt_step_saved': False,
        'global_and_private_augmentation_rng_saved': False,
        'fresh_native_train_start_last_opt_step': -1,
        'fresh_native_train_start_zeroes_gradients': True,
        'sufficient_for_exact_uninterrupted_continuation': False,
    },
    'timing': {
        'gpu_complete_pass_seconds': timings, 'rough_pair_hours': rough,
        'native_csv_cumulative_seconds': {role: float(row['time']) for role,row in csv_records.items()},
        'naively_repeated_first_pass_updates_per_arm': 13*200,
        'actual_planned_updates_per_arm': 463,
        'separate_setup_forward_backward_update_validation_backup_durations_identifiable': False,
        'can_replace_with_a_precise_shorter_estimate': False,
        'scope': 'One first-pass observation per arm cannot isolate amortized setup or variable backup cost; final evaluation and packaging are additional work.'},
    'recommendation': 'Finish the existing fixed full comparison in a continuing compatible GPU session. Exact-resume engineering is optional for interruption tolerance, not an added gate for an uninterrupted run. If the VM is gone, recreate and revalidate the pinned runtime and start fresh; do not relabel an EMA restart as exact continuation.',
}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ('status','execution','timing','recommendation')}, indent=2))
