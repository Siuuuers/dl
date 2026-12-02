#!/usr/bin/env python3
"""Audit returned R104 training records without loading a model or running training."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import statistics

SOURCE = '007cecb6e3918b1a1299c31a647648915aa2f0e0'
DRIVER_SHA = '86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34'
POSE_CHECKPOINT_GIT_BLOB = '36975dd7c8e28fdba63d759bf1431b4e797ee727'
ROLES = ('reference', 'candidate')
TRAIN_COUNTS = [142, 3999, 7259, 739, 13]
VAL_COUNTS = [20, 664, 1227, 101, 3]
INITIALIZERS = {
    'reference': 'e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e',
    'candidate': 'a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646',
}
CURVE_FIELDS = (
    'train/box_loss', 'train/pose_loss', 'train/cls_loss',
    'val/box_loss', 'val/pose_loss', 'val/cls_loss',
    'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
    'metrics/mAP50(P)', 'metrics/mAP50-95(P)',
)
WINDOWS = ((21, 30), (41, 50), (91, 100), (141, 150), (181, 190), (191, 200))


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def budget(settings):
    """Recompute update boundaries from the declared native accumulation schedule."""
    batches_per_epoch = math.ceil(142 / settings['batch'])
    count = batches_per_epoch * settings['epochs']
    warmup = round(min(settings['warmup_epochs'], settings['epochs'] - 1) * batches_per_epoch)
    last = -1
    indices = []
    for index in range(count):
        accumulation = (max(1, round(1 + (settings['nbs'] / settings['batch'] - 1) * index / warmup))
                        if index < warmup else max(1, round(settings['nbs'] / settings['batch'])))
        if index - last >= accumulation:
            indices.append(index)
            last = index
    return {'batches': count, 'images': 142 * settings['epochs'], 'steps': len(indices),
            'optimizer_batch_indices': indices, 'batches_per_epoch': batches_per_epoch,
            'warmup_batches': warmup}


def labels(root, stage):
    inventories = {}
    for role in ROLES:
        counts = {split: [0] * 5 for split in ('train', 'val')}
        for entry in stage['roles'][role]:
            path = root / 'datasets' / role / entry['label']
            need(sha(path) == entry['label_sha256'], 'Staged label hash differs: ' + str(path))
            rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
            known = 0
            for row in rows:
                need(len(row) == 11, 'Unexpected two-corner label row')
                values = list(map(float, row))
                need(all(math.isfinite(v) for v in values), 'Nonfinite label')
                need(values[0] == 0 and values[7] in (0, 2) and values[10] in (0, 2), 'Unexpected label class/visibility')
                known += int(values[7] != 0) + int(values[10] != 0)
            current = counts[entry['split']]
            for index, value in enumerate((1, len(rows), known, 2 * len(rows) - known, not rows)):
                current[index] += int(value)
        need(counts == stage['counts'][role], 'Independently counted labels differ')
        need(counts['train'] == TRAIN_COUNTS and counts['val'] == VAL_COUNTS, 'Cohort totals differ')
        inventories[role] = counts
    need(stage['roles']['reference'] == stage['roles']['candidate'], 'Paired source image/label inventories differ')
    return inventories


def read_trace(folder, receipt, training_ids):
    path = folder / 'consumed-batches.jsonl'
    need(sha(path) == receipt['consumed_batches_sha256'], 'Consumed trace hash differs')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    need(len(rows) == receipt['batches'], 'Trace batch count differs')
    need(sum(len(row['image_ids']) for row in rows) == receipt['images'], 'Trace image presentations differ')
    need([row['batch_index'] for row in rows] == list(range(len(rows))), 'Non-contiguous batch indices')
    for row in rows:
        need(re.fullmatch('[0-9a-f]{64}', row['consumed_tensor_sha256']), 'Invalid consumed tensor hash')
        need(set(row['image_ids']) <= training_ids, 'Trace contains an image outside training')
    if receipt['mode'] == 'train':
        for epoch in range(1, 201):
            epoch_rows = [row for row in rows if row['epoch'] == epoch]
            need(len(epoch_rows) == 36, 'Epoch batch count differs')
            need(Counter(identity for row in epoch_rows for identity in row['image_ids']) == Counter(training_ids),
                 'Epoch contains a missing or repeated image identity')
    return rows


def curves(root, role, out):
    source = root / role / 'fit/results.csv'
    rows = [{key.strip(): float(value) for key, value in row.items()}
            for row in csv.DictReader(source.open())]
    need([row['epoch'] for row in rows] == list(range(1, 201)), 'CSV epoch sequence differs')
    need(all(math.isfinite(value) for row in rows for value in row.values()), 'CSV has nonfinite fields')
    times = [row['time'] for row in rows]
    need(times[0] > 0 and all(b > a for a, b in zip(times, times[1:])), 'CSV cumulative times do not increase')
    shutil.copyfile(source, out / ('training-' + role + '.csv'))
    windows = {}
    for first, last in WINDOWS:
        selected = rows[first - 1:last]
        windows[f'{first}-{last}'] = {
            key: {'mean': statistics.mean(row[key] for row in selected),
                  'minimum': min(row[key] for row in selected),
                  'maximum': max(row[key] for row in selected)} for key in CURVE_FIELDS
        }
    return rows, {'csv_sha256': sha(source), 'epochs': 200,
                  'snapshots': {str(epoch): rows[epoch - 1] for epoch in (30, 50, 100, 150, 200)},
                  'declared_windows': windows,
                  'cumulative_native_csv_seconds': times[-1],
                  'epoch_duration_seconds': {'median': statistics.median([times[0]] + [b-a for a,b in zip(times,times[1:])]),
                                             'mean': times[-1] / 200},
                  'checkpoint_selection': 'Fixed epoch 200, not selected by these retrospectively inspected curves',
                  'earlier_r102_recognition_outputs_returned': False}


def plot_curves(all_rows, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), constrained_layout=False)
    series = [('reference', 'Supplied cassette start', 'black', '-'),
              ('candidate', 'Generic pose start', '#666666', '--')]
    panels = [('metrics/mAP50-95(B)', 'Native box mAP50–95', False),
              ('val/cls_loss', 'Native validation classification loss', True)]
    for ax, (field, title, log_scale) in zip(axes, panels):
        for role, label, color, style in series:
            rows = all_rows[role]
            values = [row[field] for row in rows]
            ax.plot(range(1, 201), values, color=color, linestyle=style, linewidth=.6, alpha=.25)
            averages = [statistics.mean(values[index-9:index+1]) for index in range(9, 200)]
            ax.plot(range(10, 201), averages, color=color, linestyle=style, linewidth=1.8, label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Epoch')
        ax.set_xlim(1, 200)
        ax.grid(alpha=.18)
        if log_scale:
            ax.set_yscale('log')
            ax.set_yticks([.5, 1, 2, 4, 8], labels=['0.5', '1', '2', '4', '8'])
            ax.set_ylabel('Loss (log scale)')
        else:
            ax.set_ylabel('mAP')
        ax.legend(loc='best', fontsize=9)
    fig.suptitle('R104 native supplied664 validation monitor', fontsize=14, y=.98)
    fig.text(.5, .035, 'Faint: individual epochs. Dark: trailing 10-epoch mean.\n'
             'These are native monitor curves, not R102 misses or a test of the necessary training duration.',
             ha='center', va='bottom', fontsize=9)
    fig.subplots_adjust(left=.065, right=.985, top=.86, bottom=.22, wspace=.25)
    fig.savefig(destination, dpi=180, facecolor='white')
    plt.close(fig)


def audit(root, models, output):
    stage, protocol = read(root / 'staging.json'), read(root / 'protocol.json')
    need(stage['source'] == SOURCE, 'Wrong executable source')
    need(protocol == stage['protocol'], 'Protocol differs from staging')
    need(sha(root / 'protocol.json') == stage['protocol_sha256'], 'Protocol bytes differ')
    need(sha(root / 'source/scripts/run_initialization_r104.py') == DRIVER_SHA, 'Driver differs')
    for name, expected in stage['source_files_sha256'].items():
        need(sha(root / 'source' / name) == expected, 'Returned source dependency differs: ' + name)
    cohort = labels(root, stage)
    training_ids = {entry['id'] for entry in stage['roles']['reference'] if entry['split'] == 'train'}
    need(protocol['cohort']['native_validation_reference'] == 'supplied664', 'Native validation identity differs')
    need(protocol['evaluation']['primary_reference'] == 'r102', 'Recognition reference differs')
    declared = protocol['recipe']
    expected_budget = budget(declared)
    need((expected_budget['batches'], expected_budget['images'], expected_budget['steps']) == (7200, 28400, 463), 'Budget arithmetic differs')
    output.mkdir(parents=True, exist_ok=True)
    receipts, traces, records, curve_records = {}, {}, {}, {}
    for mode in ('cpu-prefix', 'trial', 'train'):
        receipts[mode], traces[mode] = {}, {}
        for role in ROLES:
            folder = root / (role if mode == 'train' else mode + '-' + role)
            receipt = read(folder / 'receipt.json')
            receipts[mode][role] = receipt
            need(sha(folder / 'receipt.json') == sha(folder / 'progress.json'), 'Final progress/receipt differs')
            need(receipt['source'] == SOURCE and receipt['staging_sha256'] == sha(root / 'staging.json'), 'Receipt identity differs')
            need(receipt['role'] == role and receipt['mode'] == mode and receipt['focal_beta'] == 2, 'Receipt treatment differs')
            need(receipt['status'] == ('complete' if mode == 'train' else 'prefix-complete'), 'Incomplete returned run')
            settings = {**declared, **({'imgsz': 320, 'batch': 2} if mode == 'cpu-prefix' else {})}
            need(receipt['recipe'] == settings, 'Declared recipe differs')
            need(receipt['initializer_source']['sha256'] == INITIALIZERS[role], 'Initializer source differs')
            need(receipt['initial_state_sha256'] == receipt['construction_state_sha256'] and receipt['updated'], 'Initialization/update check differs')
            initialization = receipt['initialization']
            need(initialization['source_sha256'] == INITIALIZERS[role], 'Constructor source differs')
            need(initialization['optimizer_state_loaded'] is False and initialization['scheduler_state_loaded'] is False,
                 'Old optimizer or scheduler state was loaded')
            need(initialization['native_compatible_tensor_values_verified'] and initialization['target_architecture_unchanged_by_transfer'],
                 'Constructor transfer was not verified')
            need(initialization['constructor_seed'] == 46 and initialization['source_weights_unchanged'], 'Constructor seed/source differs')
            need((initialization['transferred_tensors'], initialization['newly_initialized_tensors']) ==
                 ((879, 0) if role == 'reference' else (795, 84)), 'Transfer inventory count differs')
            for split in ('train', 'val'):
                need(receipt['actual_loader'][split]['counts'] == cohort[role][split], 'Actual loader totals differ')
                need(receipt['actual_loader'][split]['exact_image_and_label_bytes'], 'Producer input verification failed')
            if mode == 'train':
                need(receipt['epochs'] == list(range(1, 201)), 'Saved epoch sequence differs')
                for key in ('batches', 'images', 'steps', 'optimizer_batch_indices'):
                    need(receipt[key] == expected_budget[key], 'Measured budget differs: ' + key)
                need(sha(folder / 'fit/results.csv') == receipt['artifacts']['fit/results.csv'], 'CSV artifact differs')
                need(sha(models / (role + '-last.pt')) == receipt['artifacts']['fit/weights/last.pt'], 'Final model hash differs')
                rows, curve_records[role] = curves(root, role, output)
                records[role] = rows
            else:
                limit = 2 if mode == 'cpu-prefix' else 4
                need(receipt['epochs'] == [] and receipt['batches'] == receipt['steps'] == limit and
                     receipt['images'] == limit * settings['batch'], 'Prefix budget differs')
            traces[mode][role] = read_trace(folder, receipt, training_ids)
        a, b = [receipts[mode][role] for role in ROLES]
        need(a['runtime'] == b['runtime'], 'Paired recorded runtime differs')
        need(a['initial_state_sha256'] != b['initial_state_sha256'], 'Initial states are not distinct')
        need(a['initialization']['final_architecture'] == b['initialization']['final_architecture'], 'Final architectures differ')
        need(a['actual_loader'] == b['actual_loader'], 'Paired loader receipts differ')
        need(traces[mode]['reference'] == traces[mode]['candidate'], 'Paired consumed trace differs')
    gates = {label: {role: sha(root / (mode + '-' + role) / 'receipt.json') for role in ROLES}
             for label, mode in (('cpu', 'cpu-prefix'), ('gpu', 'trial'))}
    for role in ROLES:
        need(receipts['train'][role]['gates'] == gates, 'Full run gates differ from returned prefixes')
        need(receipts['trial'][role]['gates'] == {'cpu': gates['cpu']}, 'GPU prefix CPU gates differ')
    need(receipts['train']['reference']['gates'] == receipts['train']['candidate']['gates'], 'Paired gate identities differ')
    settings_diff = {key: [receipts['train'][role]['settings'].get(key) for role in ROLES]
                     for key in receipts['train']['reference']['settings']
                     if receipts['train']['reference']['settings'].get(key) != receipts['train']['candidate']['settings'].get(key)}
    need(set(settings_diff) == {'data', 'project', 'save_dir'}, 'Unexpected cross-arm trainer setting difference')

    # Only this known repository module is imported, after authenticating its Git blob.
    recipe_path = root / 'source/scripts/pose_checkpoint.py'
    data = recipe_path.read_bytes()
    need(hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == POSE_CHECKPOINT_GIT_BLOB,
         'Prior recipe source differs from the independently fetched published Git object')
    spec = importlib.util.spec_from_file_location('r105_verified_pose_checkpoint', recipe_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old_recipe = module.get_recipe('reviewed-incremental-fronts-seed46-v1')
    recipe_changes = {key: {'prior_r95_r98': old_recipe.get(key), 'r104': declared.get(key)}
                      for key in old_recipe.keys() | declared.keys() if old_recipe.get(key) != declared.get(key)}
    need(set(recipe_changes) == {'epochs', 'lr0', 'warmup_bias_lr', 'save_period'}, 'Unexpected prior recipe difference')

    elapsed = {role: receipts['train'][role]['elapsed_seconds'] for role in ROLES}
    reference_log = (root / 'logs/reference.txt').read_text()
    candidate_log = (root / 'logs/candidate.txt').read_text()
    need('Reusing verified completed reference' in reference_log, 'Reference reuse log missing')
    need('200 epochs completed' in candidate_log and 'candidate train verified 463 updates' in candidate_log,
         'Candidate completion log missing')
    plot_curves(records, output / 'training-curves.png')
    result = {
        'schema': 'r105-returned-training-audit-v1', 'status': 'passed',
        'source_commit': SOURCE, 'driver_sha256': DRIVER_SHA,
        'audit_script_sha256': sha(Path(__file__)),
        'staging_sha256': sha(root / 'staging.json'), 'protocol_sha256': sha(root / 'protocol.json'),
        'source_dependency_hashes_verified': len(stage['source_files_sha256']),
        'labels_independently_rehashed_and_counted': cohort,
        'paired_role_inventory_equal': True,
        'same_final_architecture_verified_in_all_modes': receipts['train']['reference']['initialization']['final_architecture'],
        'image_byte_scope': 'Image inventories and producer checks are recorded. Original image bytes and historical augmented tensors are not independently replayed by this audit.',
        'recorded_runtime': receipts['train']['reference']['runtime'],
        'runtime_scope': 'Both full receipts have identical recorded software/GPU-class metadata. This is not proof of the same physical GPU or VM session.',
        'gates_verified_against_returned_receipts': gates,
        'modes': {mode: {role: {
            'receipt_sha256': sha(root / (role if mode == 'train' else mode + '-' + role) / 'receipt.json'),
            'batches': receipts[mode][role]['batches'], 'image_presentations': receipts[mode][role]['images'],
            'optimizer_updates': receipts[mode][role]['steps'],
            'trace_sha256': receipts[mode][role]['consumed_batches_sha256'],
            'initial_state_sha256': receipts[mode][role]['initial_state_sha256'],
        } for role in ROLES} for mode in ('cpu-prefix', 'trial', 'train')},
        'paired_consumed_tensors_and_image_order_exact_in_all_recorded_modes': True,
        'each_training_epoch_contains_each_training_image_once': True,
        'per_arm_budget': expected_budget,
        'last_update_zero_based_batch_index': expected_budget['optimizer_batch_indices'][-1],
        'trailing_unstepped_batches': 7200 - 1 - expected_budget['optimizer_batch_indices'][-1],
        'trailing_batch_image_count': len(traces['train']['reference'][-1]['image_ids']),
        'elapsed_seconds_recorded_completed_arms': {**elapsed, 'sum': sum(elapsed.values())},
        'elapsed_hours_recorded_completed_arms': {**{role: value / 3600 for role, value in elapsed.items()}, 'sum': sum(elapsed.values()) / 3600},
        'elapsed_scope': 'Recorded complete-arm durations only. Excludes mount/download/setup time and earlier failed attempts. Reference was reused in the returned-session log.',
        'reference_full_training_log_returned': False,
        'reference_reuse_log_sha256': sha(root / 'logs/reference.txt'),
        'candidate_full_training_log_sha256': sha(root / 'logs/candidate.txt'),
        'prior_recipe_changes': recipe_changes,
        'historical_comparison_limit': 'Old versus new endpoints change both training length and learning-rate/warmup schedule, with changed historical runtime and monitoring/branch schedules. They do not isolate the effect of 200 epochs.',
        'curve_reference': 'Native supplied664 monitor, distinct from final R102658 recognition scoring',
        'classification_loss_scope': 'Live training QFL and EMA/native validation are separate objective paths. Their numerical loss magnitudes are not treated as directly comparable.',
        'curves': curve_records,
        'earlier_checkpoint_limit': 'Only final checkpoints are returned. Earlier native CSV values cannot recover earlier R102 miss/duplicate/other-extra counts.',
        'shorter_budget_limit': 'The epoch30 state of a200-epoch linear schedule is not the endpoint of a30-epoch decayed schedule. Curves motivate a future budget study, not an optimum or harmless early stop.',
        'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'artifacts': {name: sha(output / name) for name in ('training-reference.csv', 'training-candidate.csv', 'training-curves.png')},
    }
    (output / 'training-audit.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': 'passed', 'source': SOURCE, 'paired_updates': [463, 463],
                      'completed_arm_hours': result['elapsed_hours_recorded_completed_arms'],
                      'output': str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--return-root', type=Path, required=True)
    parser.add_argument('--models-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    audit(args.return_root.resolve(), args.models_root.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
