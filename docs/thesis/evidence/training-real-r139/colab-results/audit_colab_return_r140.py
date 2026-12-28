"""Independently audit the immutable PR217 R139 pilot archive; no native/model imports."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import random
import struct
import subprocess
import zipfile

SOURCE = 'ecac5cb40ffa6524807f665dabad4ed68c555c91'
RETURN_HEAD = 'edef061fcf7ef9a8d7b877f108898872a0e4f46e'
ARCHIVE_SHA = '158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076'
DRIVER_SHA = 'fa357ebd3d2c6a4b83cdfb54fa46359d25d790c56e7d8ffbd5049a2907f03d7a'
NATIVE_SOURCE_SHA = {
    'data/augment.py': '802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3',
    'engine/trainer.py': '7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655',
    'utils/loss.py': 'f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2',
    'utils/tal.py': '7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd',
}
BANK = 'frame_0127'
MODES, ROLES = ('cpu-pilot', 'gpu-pilot'), ('reference', 'candidate')

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive', type=Path, required=True)
p.add_argument('--delivery', type=Path, required=True)
p.add_argument('--repo', type=Path)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
checks = Counter()

def need(value, category, detail=''):
    if not value:
        raise AssertionError(category + (': ' + detail if detail else ''))
    checks[category] += 1

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def flat(values):
    if isinstance(values, list):
        for value in values:
            yield from flat(value)
    else:
        yield float(values)

def floats_bytes(values):
    values = list(flat(values))
    need(all(math.isfinite(value) for value in values), 'numeric_target_finite')
    return struct.pack('<' + str(len(values)) + 'f', *values)

def independent_order(ids, fields):
    result = list(ids)
    random.Random(int(digest(canonical(fields)), 16)).shuffle(result)
    return result

def native_updates(batches):
    last, result = -1, []
    for index in range(batches):
        accumulation = max(1, round(Fraction(1) + Fraction(15 * index, 108))) if index <= 108 else 16
        if index - last >= accumulation:
            result.append(index)
            last = index
    return result

payload = a.archive.read_bytes()
delivery = json.loads(a.delivery.read_text())
need(len(payload) == 2468313 and digest(payload) == ARCHIVE_SHA == delivery['diagnostics_sha256'], 'original_archive_bytes')
need(delivery['recognition_result'] is False and delivery['full_bundle_zip'] is None and
     delivery['validation'] == {'errors': [], 'evaluation': False, 'paired_modes': list(MODES), 'staging': True},
     'delivery_pilot_only_scope')

with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    names = archive.namelist()
    need(len(names) == len(set(names)), 'unique_archive_members')
    need(all(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts for name in names),
         'archive_relative_members')
    need(archive.testzip() is None, 'archive_member_crc')
    need(not any(name.endswith('.pt') or name.startswith('evaluation/') for name in names), 'no_weights_or_recognition_arrays')
    get = lambda name: json.loads(archive.read(name))
    plan, contract = get('staging.json'), get('source-contract.json')
    scope = get('delivery-scope.json')
    need(scope['validation'] == delivery['validation'] and scope['recognition_result'] is False, 'archive_scope_matches_delivery')
    need(plan['source'] == contract['source'] == SOURCE and contract['script_sha256'] == DRIVER_SHA and
         plan['source_files_sha256'] == contract['source_files_sha256'], 'immutable_source_contract')
    for path, expected in contract['source_files_sha256'].items():
        raw = archive.read('source/' + path)
        need(digest(raw) == expected, 'archived_source_dependency', path)
        if a.repo:
            need(digest((a.repo / path).read_bytes()) == expected, 'repository_source_dependency', path)
    need(len(contract['source_files_sha256']) == 116, 'source_dependency_count')
    protocol = get('source/docs/thesis/evidence/training-real-r139/protocol.json')
    need(protocol == plan['protocol'] and digest(archive.read('source/docs/thesis/evidence/training-real-r139/protocol.json')) ==
         plan['protocol_sha256'], 'fixed_protocol_binding')
    schedule = plan['slot_schedule']
    unhashed = {key: value for key, value in schedule.items() if key != 'sha256'}
    need(digest(canonical(unhashed)) == schedule['sha256'], 'slot_schedule_hash')
    base_ids = schedule['base_image_ids']
    empties = schedule['empty_image_ids']
    need(len(base_ids) == len(set(base_ids)) == 142 and len(empties) == 13 and BANK not in base_ids, 'fixed_slot_inventory')
    omission = independent_order(sorted(set(base_ids) - set(empties)),
        {'domain': 'r139/omission-order-v1', 'seed': 47, 'image_ids': sorted(set(base_ids) - set(empties))})
    need(omission == schedule['omission_order'], 'independent_omission_shuffle')
    order = independent_order(base_ids,
        {'domain': 'r139/base-order-v1', 'seed': 47, 'epoch': 1, 'base_image_ids': base_ids})
    expected_order = {'reference': order, 'candidate': [BANK if identity == omission[0] else identity for identity in order]}
    expected_updates = native_updates(36)
    need(expected_updates == [0, 1, 2, 3, 5, 7, 9, 12, 15, 19, 23, 28, 34] and len(native_updates(7200)) == 463,
         'independent_native_accumulation_budget')

    source_labels, source_census = {}, {}
    for role in ROLES:
        source_labels[role] = {}
        for entry in plan['roles'][role]:
            raw = archive.read('datasets/' + role + '/' + entry['label'])
            need(digest(raw) == entry['label_sha256'], 'staged_label_bytes')
            objects = []
            for row_number, line in enumerate(raw.decode().splitlines(), 1):
                parts = [float(x) for x in line.split()]
                need(len(parts) == 11 and all(math.isfinite(x) for x in parts) and parts[0] == 0,
                     'staged_row_shape_and_class')
                visibility = [parts[7], parts[10]]
                need(all(v in (0, 2) for v in visibility), 'source_visibility_values')
                for offset in (5, 8):
                    if parts[offset + 2] == 0:
                        need(parts[offset] == parts[offset + 1] == 0, 'source_unknown_canonical_zero')
                objects.append({'source_row_one_based': row_number, 'visibility': visibility,
                    'known': sum(v > 0 for v in visibility), 'box_cxcywh': parts[1:5],
                    'shorter_side_px': min(parts[3] * 1280, parts[4] * 720)})
            if entry['split'] == 'train':
                source_labels[role][entry['id']] = objects
        source_census[role] = {'images': len(source_labels[role]),
            'fronts': sum(len(x) for x in source_labels[role].values()),
            'known_corners': sum(row['known'] for objects in source_labels[role].values() for row in objects),
            'empty_images': sum(not x for x in source_labels[role].values())}
    need(source_labels['reference'] == source_labels['candidate'], 'identical_union_source_supervision')
    need(source_census['reference'] == {'images': 143, 'fronts': 4041, 'known_corners': 7335, 'empty_images': 13},
         'union_source_census')

    receipts, traces, by_image, results = {}, {}, {}, {}
    missing_artifacts = []
    for mode in MODES:
        for role in ROLES:
            name = mode + '-' + role
            receipt_raw = archive.read(name + '/receipt.json')
            r = receipts[name] = json.loads(receipt_raw)
            need(r['source'] == SOURCE and r['staging_sha256'] == digest(archive.read('staging.json')) and
                 r['role'] == role and r['mode'] == mode and r['status'] == 'pilot-complete' and r['updated'] is True,
                 'receipt_identity_and_reported_update')
            need(r['epochs'] == [1] and (r['images'], r['batches'], r['steps']) == (142, 36, 13) and
                 r['optimizer_batch_indices'] == expected_updates and r['recipe']['epochs'] == 200,
                 'recorded_pilot_budget')
            expected_recipe = deepcopy(plan['recipe']['settings_by_role'][role])
            expected_recipe['imgsz'] = 320 if mode == 'cpu-pilot' else 1280
            need(r['recipe'] == expected_recipe and r['recipe']['batch'] == 4 and r['recipe']['degrees'] == 0 and
                 not r['recipe']['amp'], 'unchanged_recipe_and_actual_size')
            need(r['model_forward_calls'] == {'train_model': 36, 'ema_validation_model': 3}, 'recorded_native_forward_counts')
            need(r['initial_state_sha256'] == r['construction_state_sha256'], 'recorded_initial_tensor_state')
            need(r['runtime']['native'] == NATIVE_SOURCE_SHA and
                 r['runtime']['packages']['ultralytics'] == '8.4.182', 'recorded_native_source_pins')
            need(r['initializer_source'] == {'file': 'cassette_lower_epoch173.pt',
                 'sha256': 'e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e'},
                 'recorded_fixed_initializer')
            initialization = r['initialization']
            inventory = initialization['tensor_inventory']
            need(len(inventory) == initialization['transferred_tensors'] == 879 and
                 initialization['newly_initialized_tensors'] == 0 and
                 all(entry['status'] == 'transferred' and entry['source_shape'] == entry['shape'] for entry in inventory),
                 'recorded_initializer_tensor_inventory')
            need(digest(canonical({entry['name']: entry['value_sha256'] for entry in inventory})) ==
                 initialization['initial_state_sha256'] == initialization['source_state_sha256'],
                 'recorded_initializer_per_tensor_hash_aggregation')
            need(r['actual_loader']['train']['counts'] == [143, 4041, 7335, 747, 13] and
                 r['actual_loader']['val']['counts'] == [20, 664, 1227, 101, 3], 'recorded_loader_inventory')
            need(r['actual_loader']['train']['exact_image_and_label_bytes'] is True and
                 r['actual_loader']['val']['exact_image_and_label_bytes'] is True, 'recorded_native_loader_byte_check')
            trace_raw = archive.read(name + '/consumed-batches.jsonl')
            need(digest(trace_raw) == r['consumed_batches_sha256'], 'trace_receipt_binding')
            rows = traces[name] = [json.loads(line) for line in trace_raw.splitlines()]
            need(len(rows) == 36 and [len(row['image_ids']) for row in rows] == [4] * 35 + [2], 'complete_native_batch_shapes')
            need([identity for row in rows for identity in row['image_ids']] == expected_order[role], 'independent_consumed_identity_order')
            for artifact, expected in r['artifacts'].items():
                member = name + '/' + artifact
                if member in names:
                    need(digest(archive.read(member)) == expected, 'archived_native_artifact_hash')
                else:
                    missing_artifacts.append({'run': name, 'artifact': artifact, 'recorded_sha256': expected})
            csv_rows = list(csv.DictReader(io.StringIO(archive.read(name + '/fit/results.csv').decode())))
            need(len(csv_rows) == 1 and int(csv_rows[0]['epoch']) == 1, 'native_csv_epoch_coverage')

            census = Counter()
            transitions = {str(source_group): {str(final_group): 0 for final_group in (0, 1, 2)} | {'dropped': 0}
                           for source_group in (0, 1, 2)}
            losses, corners_cleared = [], []
            records = by_image[name] = {}
            last_global = last_private = None
            bank_info = None
            for batch_index, row in enumerate(rows):
                need(row['batch_index'] == batch_index and row['epoch'] == 1, 'batch_index_and_epoch')
                need(len(row['augmentation_trace']) == len(row['target_trace']) == len(row['image_ids']), 'per_image_trace_membership')
                for offset, (aug, target, identity) in enumerate(zip(row['augmentation_trace'], row['target_trace'], row['image_ids'])):
                    need(aug['image_id'] == target['image_id'] == identity and aug['image_index'] == batch_index * 4 + offset,
                         'consumed_source_target_identity')
                    source = source_labels[role][identity]
                    vis = [obj['visibility'] for obj in source]
                    need(target['source_rows'] == len(source) and target['source_visibility'] == vis, 'exact_source_visibility_row_order')
                    keep, drop = target['retained_source_rows_zero_based'], target['dropped_source_rows_zero_based']
                    need(sorted(keep + drop) == list(range(len(source))) and not set(keep) & set(drop), 'complete_retained_dropped_partition')
                    slot_order = target['flip_slot_order']
                    need(slot_order in ([0, 1], [1, 0]), 'valid_corner_slot_order')
                    affine_vis, final_vis = target['affine_visibility_all_source_rows'], target['final_visibility']
                    need(len(affine_vis) == len(source) and len(final_vis) == len(keep), 'native_visibility_shape')
                    need(all(not new or old > 0 for old_row, new_row in zip(vis, affine_vis) for old, new in zip(old_row, new_row)),
                         'unknown_corner_never_becomes_known')
                    need([[affine_vis[index][j] for j in slot_order] for index in keep] == final_vis, 'retained_and_permuted_visibility')
                    for key in ('cls', 'bboxes', 'keypoints'):
                        need(row['labels_by_image'][identity][key]['shape'][0] == len(keep) and
                             row['labels_by_image'][identity][key]['sha256'] == target['final_tensor_sha256'][key],
                             'target_descriptor_binding')
                    need(len(aug['albumentations']) == 1, 'one_private_augmentation_event')
                    private = aug['albumentations'][0]
                    need(private['process_initial_seed'] == 47 and (last_private is None or last_private == private['before']),
                         'private_generator_continuity')
                    need(last_global is None or last_global == aug['global_before'], 'global_generator_continuity')
                    last_private, last_global = private['after'], aug['global_after']
                    angles = [draw for draw in aug['native_draws'] if draw['owner'] == 'RandomPerspective' and draw['line'] == 1155]
                    need(len(angles) == 1 and angles[0]['value'] == 0, 'actual_zero_added_rotation')
                    census['source_rows'] += len(source)
                    census['retained_rows'] += len(keep)
                    census['dropped_rows'] += len(drop)
                    census['source_known_corners'] += sum(v > 0 for pair in vis for v in pair)
                    census['retained_source_known_corners'] += sum(v > 0 for index in keep for v in vis[index])
                    census['final_known_corners'] += sum(v > 0 for pair in final_vis for v in pair)
                    census['empty_presentations'] += not source
                    for group in (0, 1, 2):
                        census['source_' + str(group) + '_known_rows'] += sum(obj['known'] == group for obj in source)
                        census['retained_source_' + str(group) + '_known_rows'] += sum(source[index]['known'] == group for index in keep)
                        census['final_' + str(group) + '_known_rows'] += sum(sum(v > 0 for v in pair) == group for pair in final_vis)
                    for index in drop:
                        losses.append({'image_id': identity, **source[index]})
                        transitions[str(source[index]['known'])]['dropped'] += 1
                    for index, final_pair in zip(keep, final_vis, strict=True):
                        transitions[str(source[index]['known'])][str(sum(value > 0 for value in final_pair))] += 1
                    for index in keep:
                        lost = [j for j in range(2) if vis[index][j] > 0 and affine_vis[index][j] == 0]
                        if lost:
                            corners_cleared.append({'image_id': identity, 'source_row_one_based': index + 1,
                                                   'source_corner_slots_cleared': lost})
                    records[identity] = {'target': target, 'augmentation': aug, 'batch_index': batch_index,
                                         'image_descriptor': row['images_by_image'][identity],
                                         'label_descriptors': row['labels_by_image'][identity]}
                    if identity == BANK:
                        need(role == 'candidate' and len(source) == len(keep) == 43 and not drop, 'actual_new_bank_complete_retention')
                        for key, tail in (('cls', [1]), ('bboxes', [4]), ('keypoints', [2, 3])):
                            descriptor = row['labels_by_image'][identity][key]
                            need(descriptor['shape'] == [len(keep)] + tail and descriptor['dtype'] == 'torch.float32', 'bank_numeric_shape_dtype')
                            need(digest(floats_bytes(target['final_targets'][key])) == descriptor['sha256'], 'bank_numeric_array_hash')
                        bank_info = {'source_rows': 43, 'retained_rows': 43, 'dropped_rows': 0,
                                     'known_corners': sum(v > 0 for pair in final_vis for v in pair),
                                     'unknown_corners': sum(v == 0 for pair in final_vis for v in pair),
                                     'source_known_corner_groups': {str(group): sum(obj['known'] == group for obj in source)
                                                                    for group in (0, 1, 2)},
                                     'source_box_shorter_side_px_min': min(obj['shorter_side_px'] for obj in source),
                                     'source_box_shorter_side_px_max': max(obj['shorter_side_px'] for obj in source),
                                     'source_boxes_shorter_side_at_most_12px': sum(obj['shorter_side_px'] <= 12 for obj in source),
                                     'global_slot': aug['image_index'], 'batch_index': batch_index,
                                     'actual_image_tensor_shape': row['images_by_image'][identity]['shape']}
                        need(bank_info['source_known_corner_groups'] == {'0': 0, '1': 10, '2': 33} and
                             bank_info['source_boxes_shorter_side_at_most_12px'] == 0,
                             'new_bank_supervision_coverage_limits')
            need(census['empty_presentations'] == 13 and (bank_info is not None) == (role == 'candidate'), 'empty_and_bank_exposure')
            census['known_corners_lost_with_dropped_rows'] = census['source_known_corners'] - census['retained_source_known_corners']
            census['known_corners_cleared_in_retained_rows'] = census['retained_source_known_corners'] - census['final_known_corners']
            for source_group, destinations in transitions.items():
                need(sum(destinations.values()) == census['source_' + source_group + '_known_rows'],
                     'source_corner_transition_row_total')
            for final_group in (0, 1, 2):
                need(sum(destinations[str(final_group)] for destinations in transitions.values()) ==
                     census['final_' + str(final_group) + '_known_rows'], 'source_corner_transition_column_total')
            need(sum(destinations['dropped'] for destinations in transitions.values()) == census['dropped_rows'],
                 'source_corner_transition_dropped_total')
            backup = get(name + '/backup-latest.json')
            need(backup['source'] == SOURCE and backup['role'] == role and backup['mode'] == mode and backup['epoch'] == 1 and
                 backup['automatic_restore_supported'] is False and backup['partial_optimizer_resume_supported'] is False,
                 'backup_record_identity_and_scope')
            need(backup['directory'] == r['backup']['directory'] and '/content/drive/MyDrive/' in backup['directory'], 'recorded_drive_destination')
            need(len(backup['trace_chunks']) == 1 and backup['trace_chunks'][0]['sha256'] == digest(trace_raw) and
                 backup['trace_chunks'][0]['bytes'] == len(trace_raw), 'backup_index_trace_binding')
            for member, spec in backup['fixed_files'].items():
                need(spec['sha256'] == digest(archive.read(member)) and spec['bytes'] == len(archive.read(member)), 'backup_index_fixed_files')
            results[name] = {'receipt_sha256': digest(receipt_raw), 'trace_sha256': digest(trace_raw),
                             'reported_training_forwards': r['model_forward_calls']['train_model'],
                             'reported_ema_validation_forwards': r['model_forward_calls']['ema_validation_model'],
                             'images': 142, 'batches': 36, 'reported_optimizer_updates': r['steps'],
                             'optimizer_update_indices': r['optimizer_batch_indices'], 'recipe_imgsz': r['recipe']['imgsz'],
                             'elapsed_seconds': r['elapsed_seconds'], 'native_csv_elapsed_seconds': float(csv_rows[0]['time']),
                             'peak_cuda_memory_allocated_bytes': r['peak_cuda_memory_allocated_bytes'],
                             'source_and_target_census': dict(census), 'dropped_source_rows': losses,
                             'source_known_group_to_final_known_group_or_dropped': transitions,
                             'retained_rows_with_corners_cleared': corners_cleared, 'new_bank': bank_info}

    pairing = {}
    for mode in MODES:
        reference_name, candidate_name = mode + '-reference', mode + '-candidate'
        x, y = receipts[reference_name], receipts[candidate_name]
        need(x['runtime'] == y['runtime'] and x['initial_state_sha256'] == y['initial_state_sha256'] and x['recipe'] == y['recipe'],
             'paired_runtime_initialization_recipe')
        shared, substitutions = 0, []
        for xr, yr in zip(traces[reference_name], traces[candidate_name], strict=True):
            local_substitutions = 0
            for index, (old_id, new_id) in enumerate(zip(xr['image_ids'], yr['image_ids'], strict=True)):
                xa, ya = xr['augmentation_trace'][index], yr['augmentation_trace'][index]
                if old_id == new_id:
                    need(xa == ya and xr['images_by_image'][old_id] == yr['images_by_image'][new_id] and
                         xr['labels_by_image'][old_id] == yr['labels_by_image'][new_id] and
                         xr['target_trace'][index] == yr['target_trace'][index], 'exact_shared_input_and_supervision')
                    shared += 1
                else:
                    need(old_id == omission[0] and new_id == BANK, 'only_declared_substitution')
                    left, right = deepcopy(xa), deepcopy(ya)
                    for value in (left, right):
                        value['image_id'] = 'declared-substitution'
                        value['source_image']['sha256'] = 'declared-substitution'
                        value['source_labels_sha256'] = 'declared-substitution'
                    need(left == right, 'substitution_stochastic_controls_equal')
                    substitutions.append({'old_id': old_id, 'new_id': new_id, 'batch_index': xr['batch_index'],
                                          'global_slot': xa['image_index']})
                    local_substitutions += 1
            if not local_substitutions:
                need(xr['image_tensor'] == yr['image_tensor'] and xr['consumed_tensor_sha256'] == yr['consumed_tensor_sha256'],
                     'exact_unchanged_batch_tensor')
        need(shared == 141 and len(substitutions) == 1, 'paired_exposure_counts')
        pairing[mode] = {'exact_shared_slots': shared, 'paired_stochastic_slots': 142, 'substitutions': substitutions}
    for role in ROLES:
        r = receipts['gpu-pilot-' + role]
        need(set(r['gates']) == {'cpu-pilot'}, 'required_cpu_gate_present')
        for prior_role in ROLES:
            need(r['gates']['cpu-pilot'][prior_role] == digest(archive.read('cpu-pilot-' + prior_role + '/receipt.json')),
                 'actual_cpu_gate_receipt_hash')

    comparison = {}
    for role in ROLES:
        cpu_name, gpu_name = 'cpu-pilot-' + role, 'gpu-pilot-' + role
        cpu, gpu = by_image[cpu_name], by_image[gpu_name]
        need(set(cpu) == set(gpu), 'same_sources_across_resolutions')
        equal_draws = 0
        for identity in cpu:
            left, right = cpu[identity]['augmentation'], gpu[identity]['augmentation']
            need(left['native_draws'] == right['native_draws'] and left['global_before'] == right['global_before'] and
                 left['global_after'] == right['global_after'], 'same_native_draws_across_resolutions')
            equal_draws += 1
        drops = {}
        for mode in MODES:
            rows = results[mode + '-' + role]['dropped_source_rows']
            drops[mode] = {(r['image_id'], r['source_row_one_based']) for r in rows}
        comparison[role] = {'same_source_images': len(cpu), 'same_native_draw_records': equal_draws,
            'dropped_in_both': len(drops['cpu-pilot'] & drops['gpu-pilot']),
            'dropped_only_cpu': sorted(drops['cpu-pilot'] - drops['gpu-pilot']),
            'dropped_only_gpu': sorted(drops['gpu-pilot'] - drops['cpu-pilot']),
            'caution': 'Resolution, rectangular padding and actual affine pixel geometry differ together; this is not an isolated causal resolution ablation.'}

    timing = get('runtime-estimate.json')
    actual_gpu_times = {role: receipts['gpu-pilot-' + role]['elapsed_seconds'] for role in ROLES}
    need(timing['observed_complete_pass_seconds'] == actual_gpu_times and
         math.isclose(timing['rough_pair_hours'], sum(actual_gpu_times.values()) * 200 / 3600, rel_tol=1e-15), 'time_extrapolation_arithmetic')
    gpu_runtime = receipts['gpu-pilot-reference']['runtime']
    need(gpu_runtime['device'] == '0' and gpu_runtime['gpu'] == 'Tesla T4', 'reported_gpu_runtime')
    next_updates = native_updates(72)
    next_after_first_pass = next(x for x in next_updates if x >= 36)
    need(next_after_first_pass == 41 and expected_updates[-1] == 34, 'epoch_boundary_accumulation_condition')

report = {
    'schema': 'r140-independent-colab-pilot-return-audit-v1', 'status': 'pass',
    'return_pr': 217, 'return_commit': RETURN_HEAD, 'executed_source': SOURCE,
    'archive_bytes': len(payload), 'archive_sha256': ARCHIVE_SHA, 'delivery_sha256': digest(a.delivery.read_bytes()),
    'archive_members': len(names), 'checks_passed': sum(checks.values()), 'check_categories': dict(sorted(checks.items())),
    'source_census_staged_union': source_census, 'actual_trace_results': results, 'paired_modes': pairing,
    'cross_resolution_source_retention': comparison,
    'recorded_gpu_runtime': {key: gpu_runtime[key] for key in ('gpu', 'device', 'python', 'torch', 'cuda', 'cudnn', 'packages')},
    'runtime_estimate': timing,
    'epoch_boundary_math': {'last_completed_global_batch': 35, 'last_optimizer_update_batch': 34,
                            'next_native_update_batch': next_after_first_pass, 'pending_gradient_batches': [35],
                            'pending_image_presentations': 2,
                            'meaning': 'An exact future continuation must preserve this pending gradient and optimizer cursor, not only model/optimizer checkpoint fields.'},
    'recorded_checkpoint_artifacts_not_in_archive': missing_artifacts,
    'scope': {'recognition_evaluation_present': False, 'full_200_pass_training_present': False,
              'original_images_present': False, 'model_checkpoints_present': False,
              'drive_current_state_independently_accessed': False,
              'backup_record_trace_and_source_bindings_checked': True,
              'backup_generation_checkpoint_bytes_independently_checked': False,
              'models_imported': False, 'model_forwards_in_this_audit': 0, 'optimizer_updates_in_this_audit': 0},
    'interpretation': [
        'The returned archive supports successful recorded CPU and GPU coverage pilots, not a new miss/extra measurement.',
        'At GPU resolution both arms lose 43 old source rows and clear some known corners through native geometry. The new bank retains all 43 rows. These changes are shared across arms.',
        'Reduced-size CPU and full-resolution GPU retention differ; original-image coverage cannot be inferred from source counts alone.',
        'Reported Drive paths and backup indices are preserved, but no model or backup-generation bytes are supplied for independent checkpoint verification.',
        'The existing full comparison can run fresh in an uninterrupted runtime. Exact partial continuation is a separate implementation and validation question.'
    ],
}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
print(json.dumps({'status': report['status'], 'checks_passed': report['checks_passed'],
                  'runs': {name: row['source_and_target_census'] for name, row in results.items()},
                  'output': str(a.output)}, indent=2))
