#!/usr/bin/env python3
"""Independent, read-only R113 return audit: no model, loader or training calls."""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from inspect_checkpoint_r114 import inspect_checkpoint

SOURCE = 'c9390e0f4f03ec1fce69006091f5bdade5ac085f'
DRIVER_SHA = 'c1f48363cd61258f4cdd616a29b2a9f17ce627522ddeff2fa6aab2fb1bd24402'
PROTOCOL_SHA = 'f9ce84092e6bc07d88ee72a9cad21c9fbde84f742a8db7665f6724a02fd465a3'
OVERLAY_SHA = 'ddfce8ed6c9d0cae43648739cbc5f19a25ff2280bbc0a58fed7bc513f16dfa97'
REFERENCE_SHA = '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
INITIALIZER_SHA = 'e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e'
INITIAL_STATE_SHA = '5268194c14264aed09912980a0f9678c4705836c8cf864c5db9d28953fc00011'
ROLES = ('reference', 'candidate')
CHANGED = {'new_000041', 'new_000114'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def read(path):
    return json.loads(Path(path).read_text())


def checked(path, expected):
    assert sha(path) == expected, ('Hash mismatch', str(path))
    return Path(path)


def literal(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(('Literal missing', name))


def labels(path):
    rows = [[float(x) for x in line.split()] for line in Path(path).read_text().splitlines() if line.strip()]
    assert all(len(r) == 11 and all(math.isfinite(x) for x in r) for r in rows)
    return rows


def counts(groups):
    objects = sum(map(len, groups))
    known = sum(row[k] == 2 for group in groups for row in group for k in (7, 10))
    return [len(groups), objects, known, 2 * objects - known, sum(not group for group in groups)]


def read_trace(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def compare_traces(old, new, expected_ids=None, full=False):
    assert len(old) == len(new)
    exposures, changed = Counter(), Counter()
    by_epoch = defaultdict(Counter)
    fields = {i: Counter() for i in CHANGED}
    rows114, same114 = [], []
    tensor_shapes = Counter()
    unaffected = 0
    for index, (a, b) in enumerate(zip(old, new)):
        assert a['batch_index'] == b['batch_index'] == index
        for key in ('epoch', 'image_ids', 'image_tensor'):
            assert a[key] == b[key], ('Paired consumption mismatch', index, key)
        ids = a['image_ids']
        assert len(ids) == len(set(ids))
        assert set(a['labels_by_image']) == set(b['labels_by_image']) == set(ids)
        assert a['image_tensor']['shape'][0] == len(ids)
        assert a['image_tensor']['dtype'] == 'torch.float32'
        tensor_shapes[str(a['image_tensor']['shape'])] += 1
        exposures.update(ids)
        by_epoch[a['epoch']].update(ids)
        if full:
            assert a['epoch'] == index // 36 + 1
        for identity in ids:
            x, y = a['labels_by_image'][identity], b['labels_by_image'][identity]
            for item in (x, y):
                n = item['cls']['shape'][0]
                assert item['cls']['shape'] == [n, 1]
                assert item['bboxes']['shape'] == [n, 4]
                assert item['keypoints']['shape'] == [n, 2, 3]
                assert all(v['dtype'] == 'torch.float32' for v in item.values())
            if identity not in CHANGED:
                assert x == y, ('Undeclared supervision change', identity, index)
                unaffected += 1
            if x != y:
                assert identity in CHANGED
                changed[identity] += 1
            if identity in CHANGED:
                fields[identity].update(k for k in x if x[k] != y[k])
            if identity == 'new_000114':
                row = {'epoch': a['epoch'], 'batch_index': index,
                       'reference_rows': x['cls']['shape'][0], 'candidate_rows': y['cls']['shape'][0],
                       'differing_fields': [k for k in x if x[k] != y[k]]}
                rows114.append(row)
                if x == y:
                    same114.append({**row, 'label_tensor_descriptions': x})
        if not set(ids) & CHANGED:
            assert a['consumed_tensor_sha256'] == b['consumed_tensor_sha256']
    if full:
        assert len(old) == 7200 and set(by_epoch) == set(range(1, 201))
        assert expected_ids is not None
        assert all(c == Counter(expected_ids) for c in by_epoch.values())
        assert sum(exposures.values()) == 28400
        assert set(changed) == CHANGED
    return {'batches': len(old), 'image_presentations_per_arm': sum(exposures.values()),
            'unique_images': len(exposures), 'exposures_per_image_distribution': dict(Counter(exposures.values())),
            'same_image_order_and_augmented_pixels': True,
            'unchanged_image_label_presentations_equal': unaffected,
            'amended_image_exposures': {i: exposures[i] for i in sorted(CHANGED)},
            'amended_image_different_presentations': dict(changed),
            'amended_fields_different_presentations': {i: dict(c) for i, c in fields.items()},
            'image_tensor_shape_distribution': dict(tensor_shapes),
            'image114_presentations': rows114, 'image114_equal_supervision_presentations': same114}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'models', 'repo', 'native', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    root, output = args.bundle, args.out
    output.mkdir(parents=True, exist_ok=True)
    staging = read(root / 'staging.json')
    protocol = read(checked(root / 'protocol.json', PROTOCOL_SHA))
    assert staging['source'] == SOURCE and staging['protocol'] == protocol
    assert staging['protocol_sha256'] == PROTOCOL_SHA
    source_checks = {}
    for path, expected in staging['source_files_sha256'].items():
        checked(root / 'source' / path, expected)
        checked(args.repo / path, expected)
        source_checks[path] = expected
    assert source_checks['scripts/run_training_labels_r113.py'] == DRIVER_SHA
    for path, expected in staging['provenance_sha256'].items():
        checked(root / 'inputs' / path, expected)
    checked(root / 'inputs/r113-training-overlay.json', OVERLAY_SHA)
    overlay = read(root / 'inputs/r113-training-overlay.json')
    expected_recipe = {**literal(root / 'source/scripts/pose_checkpoint.py', 'RECIPE'),
                       'epochs': 200, 'seed': 46, 'lr0': .001, 'warmup_bias_lr': .001, 'save_period': -1}
    assert protocol['recipe'] == staging['recipe']['settings'] == expected_recipe
    defaults = literal(root / 'source/scripts/pose_checkpoint.py', 'PINNED_TRAINER_DEFAULTS')
    assert defaults == protocol['native_resolved_defaults']
    native_hashes = literal(root / 'source/scripts/quality_focal_r61.py', 'NATIVE_SOURCE_HASHES')
    for name, checksum in native_hashes.items():
        checked(args.native / name, checksum)
    role_entries, staged_counts, loader_digests = {}, {}, {}
    for role in ROLES:
        role_entries[role] = {entry['id']: entry for entry in staging['roles'][role]}
        staged_counts[role], loader_digests[role] = {}, {}
        for split in ('train', 'val'):
            entries = sorted([e for e in staging['roles'][role] if e['split'] == split], key=lambda e: e['image'])
            groups = [labels(checked(root / 'datasets' / role / e['label'], e['label_sha256'])) for e in entries]
            staged_counts[role][split] = counts(groups)
            loader_digests[role][split] = hashlib.sha256(encoded(entries)).hexdigest()
            assert staged_counts[role][split] == staging['counts'][role][split]
    assert staged_counts['reference']['train'] == [142, 3999, 7259, 739, 13]
    assert staged_counts['candidate']['train'] == [142, 3998, 7259, 737, 13]
    assert staged_counts['reference']['val'] == staged_counts['candidate']['val'] == [20, 664, 1227, 101, 3]
    old, new = [role_entries[r] for r in ROLES]
    assert set(old) == set(new)
    changed_files = []
    for identity in old:
        a, b = old[identity], new[identity]
        assert {k: v for k, v in a.items() if k not in ('label_sha256', 'label_source')} == {
            k: v for k, v in b.items() if k not in ('label_sha256', 'label_source')}
        if a['label_sha256'] != b['label_sha256']:
            assert a['split'] == 'train'
            changed_files.append(identity)
        else:
            assert a == b
    assert set(changed_files) == CHANGED
    for item in overlay['images']:
        identity = item['image_id']
        assert item['base_label_sha256'] == old[identity]['label_sha256']
        assert item['candidate_label_sha256'] == new[identity]['label_sha256']
    # Independent reconstruction of the declared accumulation schedule.
    steps, last = [], -1
    for batch_index in range(7200):
        accumulate = max(1, round(1 + 15 * batch_index / 108)) if batch_index < 108 else 16
        if batch_index - last >= accumulate:
            steps.append(batch_index)
            last = batch_index
    assert len(steps) == 463
    receipts, receipts_hashes, run_summaries, pair_summaries = {}, {}, {}, {}
    for mode in ('cpu-prefix', 'trial', 'train'):
        receipts[mode], receipts_hashes[mode], run_summaries[mode] = {}, {}, {}
        traces = {}
        for role in ROLES:
            folder = root / (role if mode == 'train' else mode + '-' + role)
            rec = read(folder / 'receipt.json')
            receipts[mode][role] = rec
            receipts_hashes[mode][role] = sha(folder / 'receipt.json')
            assert read(folder / 'progress.json') == rec
            assert rec['source'] == SOURCE and rec['staging_sha256'] == sha(root / 'staging.json')
            assert rec['role'] == role and rec['mode'] == mode and rec['focal_beta'] == 2 and rec['updated']
            recipe = {**expected_recipe, **({'batch': 2, 'imgsz': 320} if mode == 'cpu-prefix' else {})}
            assert rec['recipe'] == recipe
            assert rec['initial_state_sha256'] == rec['construction_state_sha256'] == INITIAL_STATE_SHA
            assert rec['initializer_source']['sha256'] == INITIALIZER_SHA
            init = rec['initialization']
            assert init['source_sha256'] == INITIALIZER_SHA and init['constructor_seed'] == 46
            assert init['policy'] == 'supplied_cassette' and init['role'] == 'reference'
            assert init['transferred_tensors'] == 879 and init['newly_initialized_tensors'] == 0
            assert not init['optimizer_state_loaded'] and not init['scheduler_state_loaded']
            assert init['source_weights_unchanged'] and init['native_compatible_tensor_values_verified']
            assert rec['runtime']['native'] == native_hashes
            for split, evidence in rec['actual_loader'].items():
                assert evidence['counts'] == staged_counts[role][split]
                assert evidence['entries_sha256'] == loader_digests[role][split]
                assert evidence['exact_image_and_label_bytes'] and evidence['cached_coordinates_atol'] == 1e-7
            assert rec['settings'] == {**defaults, **recipe,
                **{k: rec['settings'][k] for k in ('model', 'data', 'device', 'project', 'save_dir')}}
            assert rec['settings']['device'] == ('cpu' if mode == 'cpu-prefix' else '0')
            checked(folder / 'consumed-batches.jsonl', rec['consumed_batches_sha256'])
            traces[role] = read_trace(folder / 'consumed-batches.jsonl')
            assert rec['batches'] == len(traces[role])
            assert rec['images'] == sum(len(r['image_ids']) for r in traces[role])
            if mode == 'train':
                assert (rec['batches'], rec['images'], rec['steps']) == (7200, 28400, 463)
                assert rec['epochs'] == list(range(1, 201)) and rec['optimizer_batch_indices'] == steps
                assert rec['status'] == 'complete'
                checked(folder / 'fit/results.csv', rec['artifacts']['fit/results.csv'])
                csv_rows = list(csv.DictReader((folder / 'fit/results.csv').open()))
                assert [int(row['epoch']) for row in csv_rows] == list(range(1, 201))
                assert all(math.isfinite(float(v)) for row in csv_rows for v in row.values())
            else:
                limit = 2 if mode == 'cpu-prefix' else 4
                assert rec['batches'] == rec['steps'] == limit and rec['epochs'] == []
                assert rec['optimizer_batch_indices'] == list(range(limit))
                assert rec['images'] == limit * recipe['batch'] and rec['status'] == 'prefix-complete'
            expected_gates = {}
            if mode != 'cpu-prefix':
                expected_gates['cpu'] = receipts_hashes['cpu-prefix']
            if mode == 'train':
                expected_gates['gpu'] = receipts_hashes['trial']
            assert rec['gates'] == expected_gates
            run_summaries[mode][role] = {k: rec[k] for k in
                ('batches', 'images', 'steps', 'elapsed_seconds', 'peak_cuda_memory_allocated_bytes', 'consumed_batches_sha256')}
        assert receipts[mode]['reference']['runtime'] == receipts[mode]['candidate']['runtime']
        assert receipts[mode]['reference']['initialization'] == receipts[mode]['candidate']['initialization']
        assert {k: v for k, v in receipts[mode]['reference']['settings'].items()
                if k not in ('data', 'project', 'save_dir')} == {
                    k: v for k, v in receipts[mode]['candidate']['settings'].items()
                    if k not in ('data', 'project', 'save_dir')}
        pair_summaries[mode] = compare_traces(traces['reference'], traces['candidate'],
            [e['id'] for e in staging['roles']['reference'] if e['split'] == 'train'], mode == 'train')
    paired = pair_summaries['train']
    reported = read(root / 'paired-training-trace.json')
    assert reported['batches'] == paired['batches']
    assert reported['amended_image_label_different_batches'] == paired['amended_image_different_presentations']
    assert reported['amended_image_exposures'] == paired['amended_image_exposures']
    evaluation = read(root / 'evaluation/summary.json')
    assert evaluation['source'] == SOURCE and evaluation['staging_sha256'] == sha(root / 'staging.json')
    assert evaluation['protocol'] == protocol
    assert evaluation['actual_forward_calls'] == 40
    assert evaluation['runtime'] == receipts['train']['reference']['runtime']
    for name, expected in evaluation['evidence_sha256'].items():
        checked(root / 'evaluation' / name, expected)
    checkpoints = {}
    for role in ROLES:
        rec = receipts['train'][role]
        cp, raw = inspect_checkpoint(args.models / (role + '-last.pt'), rec['artifacts']['fit/weights/last.pt'])
        assert cp['sha256'] == evaluation['model_sha256'][role]
        assert cp['serialized_epoch'] == -1 and all(cp['stripped_fields_none'].values())
        assert cp['training_results_epochs'] == list(range(1, 201))
        # Native strip_optimizer keeps DEFAULT_CFG_KEYS, excluding save_dir.
        assert cp['train_args'] == {k: v for k, v in rec['settings'].items() if k != 'save_dir'}
        assert cp['tensor_counts'] == {'parameter': 498, 'buffer': 381} and cp['all_floating_tensors_finite']
        assert cp['state_sha256_after_fp32_conversion'] == evaluation['states'][role]['before_sha256'] == evaluation['states'][role]['after_sha256']
        csv_rows = list(csv.DictReader((root / role / 'fit/results.csv').open()))
        assert raw['train_results'] == {k: [float(row[k]) for row in csv_rows] for k in csv_rows[0]}
        checkpoints[role] = {k: v for k, v in cp.items() if k not in ('train_args', 'training_results_epochs')}
    checked(root / 'references/r111/manifest.json', REFERENCE_SHA)
    assert staging['references']['r111']['manifest_sha256'] == REFERENCE_SHA
    ref_labels = []
    for identity, entry in staging['references']['r111']['labels'].items():
        ref_labels.append(labels(checked(root / 'references/r111/labels' / (identity + '.txt'), entry['sha256'])))
    ref_counts = counts(ref_labels)
    complete = sum(row[7] == row[10] == 2 for group in ref_labels for row in group)
    assert ref_counts[:3] == [20, 666, 1226] and complete == 583
    image114 = {'presentations': paired.pop('image114_presentations'),
                'equal_supervision_presentations': paired.pop('image114_equal_supervision_presentations')}
    equal_rows = Counter(r['reference_rows'] for r in image114['equal_supervision_presentations'])
    pairs = Counter((r['reference_rows'], r['candidate_rows'], bool(r['differing_fields'])) for r in image114['presentations'])
    image114['row_count_pair_distribution'] = [dict(reference_rows=a, candidate_rows=b, labels_different=c, presentations=n)
                                               for (a, b, c), n in sorted(pairs.items())]
    image114['conclusion'] = ('All 200 image exposures are present. In 11 presentations the full post-augmentation '
        'class/bbox/keypoint tensor descriptions agree, with 20-22 rows; these are not empty or missing batches. '
        'The trace stores hashes/shapes, not affine matrices or source-row retention masks, so exact row-level '
        'clipping/filtering causes are not identifiable from this return. Native source supports clipping/filtering '
        'as an explanation, but no claim that every amended object was cropped out is established.')
    image114['original_training_geometry_pixels'] = {
        'control_R007_cap': [590.7900032, 0.0, 768.5500032, 4.4300016],
        'control_R008_front': [596.0000928, 0.0, 765.5699968, 43.99990416],
        'candidate_old_R008_front': [595.0, 0.0, 765.5699968, 43.99990416],
        'interpretation': 'Both amended targets touch the top image boundary. The deleted zero-corner cap is only about 4.43 pixels high. This makes native affine clipping/filtering a plausible source of treatment disappearance, without identifying the exact retained rows in the 11 equal-supervision presentations.'}
    (output / 'image114-treatment.json').write_bytes(encoded(image114))
    result = {
        'schema': 'r114-independent-training-audit-v1', 'status': 'passed',
        'source_commit': SOURCE, 'driver_sha256': DRIVER_SHA, 'protocol_sha256': PROTOCOL_SHA,
        'staging_sha256': sha(root / 'staging.json'), 'checked_source_snapshot_files': len(source_checks),
        'native_training_source_hashes': native_hashes,
        'staged_counts': staged_counts, 'changed_training_label_files': sorted(changed_files),
        'native_validation_reference': {'counts': staged_counts['reference']['val'], 'unchanged_between_arms': True},
        'offline_reference': {'r111_manifest_sha256': REFERENCE_SHA, 'counts': ref_counts, 'complete_pairs': complete},
        'runtime': receipts['train']['reference']['runtime'], 'recipe': expected_recipe,
        'shared_initial_state_sha256': INITIAL_STATE_SHA,
        'initialization_tensor_inventory_entries': 879, 'same_initialization_inventory_across_all_roles_and_modes':
            all(receipts[m][r]['initialization'] == receipts['train']['reference']['initialization'] for m in receipts for r in ROLES),
        'gates_and_saved_receipt_hashes_verified': receipts_hashes,
        'runs': run_summaries, 'paired_training_trace': paired,
        'image114_equal_supervision_epochs': [r['epoch'] for r in image114['equal_supervision_presentations']],
        'image114_equal_supervision_row_counts': dict(equal_rows),
        'checkpoint_inspection': checkpoints,
        'training_seconds_pair': sum(r['elapsed_seconds'] for r in receipts['train'].values()),
        'discarded_prefix_elapsed_seconds_pair': sum(receipts[m][r]['elapsed_seconds'] for m in ('cpu-prefix', 'trial') for r in ROLES),
        'training_batches_pair': 14400, 'training_image_presentations_pair': 56800, 'training_optimizer_updates_pair': 926,
        'discarded_prefix_training_batches_pair': 12, 'discarded_prefix_optimizer_updates_pair': 12,
        'discarded_prefix_image_presentations_pair': 40,
        'returned_offline_evaluation_image_forwards': 40,
        'limitations': ['Consumed tensor bytes are represented by cryptographic hashes, shapes and dtypes; actual training pixel tensors are not in the return.',
            'Model files are native EMA-derived final last.pt files. Native finalization resets serialized epoch to -1 and clears EMA/update/optimizer keys; epoch-200 provenance is supplied by the complete matching embedded CSV, run receipts and pinned native save/finalization source.',
            'The 126 EMA integer num_batches_tracked buffers stay at zero; native EMA updates floating state only. These counters cannot measure training exposure.',
            'The image114 trace does not retain per-object transformed coordinates, affine parameters or source-row identities. The exact clipping/filtering mechanism for 11 equal-label presentations is not proven.',
            'This audit checks the completed paired run and does not turn a single-seed, repeatedly inspected development comparison into an independent generalization test.'],
        'audit_counters': {'torch_imports': 0, 'model_constructions': 0, 'model_forwards': 0, 'model_backwards': 0,
                           'optimizer_updates': 0, 'native_loader_or_augmentation_calls': 0},
        'audit_script_sha256': sha(__file__), 'checkpoint_inspector_sha256': sha(Path(__file__).with_name('inspect_checkpoint_r114.py')),
    }
    assert result['same_initialization_inventory_across_all_roles_and_modes']
    (output / 'training-audit.json').write_bytes(encoded(result))
    print(json.dumps({'status': result['status'], 'checked_source_files': len(source_checks),
        'paired_training_batches': 14400, 'paired_training_steps': 926,
        'training_seconds_pair': result['training_seconds_pair'], 'amended_differences': paired['amended_image_different_presentations'],
        'image114_equal_epochs': result['image114_equal_supervision_epochs'],
        'output': str(output / 'training-audit.json')}, indent=2))


if __name__ == '__main__':
    main()
