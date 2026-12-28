#!/usr/bin/env python3
"""Fixed R139 image slots and observed exposure, without drawing training RNGs.

Both roles stage the same 143-image inventory. This helper builds a separate,
authenticated 142-image base order and changes one declared identity per pass
only in treatment. It never samples the expanded inventory and truncates it.
Native loader use is lazy; the schedule and trace comparator are standard-library
code. This is a new common schedule, not a replay of historical R127 ordering.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

sys.dont_write_bytecode = True
SCHEMA = 'real-front-slot-schedule-r139-v1'
STATE_SCHEMA = 'real-front-slot-exposure-r139-v1'
ROLES = ('reference', 'candidate')
NEW_ID = 'frame_0127'
SLOTS, PASSES, BATCH, SEED = 142, 200, 4, 47
BASE_DOMAIN, OMISSION_DOMAIN = 'r139/base-order-v1', 'r139/omission-order-v1'


class SlotError(RuntimeError):
    """Recorded consumption no longer establishes the fixed data contrast."""


def need(condition, message):
    if not condition:
        raise SlotError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def _hash(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{64}', value))


def _permutation(ids, seed_fields):
    result = list(ids)
    # Private generator: neither construction nor shuffle touches random's global state.
    random.Random(int(digest(seed_fields), 16)).shuffle(result)
    return result


def base_order(schedule, epoch):
    need(type(epoch) is int and 1 <= epoch <= PASSES, 'Pass must be between 1 and 200')
    ids = schedule['base_image_ids']
    return _permutation(ids, {'domain': BASE_DOMAIN, 'seed': schedule['seed'],
                             'epoch': epoch, 'base_image_ids': ids})


def replacement(schedule, epoch):
    need(type(epoch) is int and 1 <= epoch <= PASSES, 'Pass must be between 1 and 200')
    return {schedule['omission_order'][(epoch - 1) % 129]: NEW_ID}


def planned_ids(schedule, role, epoch):
    need(role in ROLES, 'Unknown R139 role')
    mapping = replacement(schedule, epoch) if role == 'candidate' else {}
    return [mapping.get(identity, identity) for identity in base_order(schedule, epoch)]


def planned_exposure(schedule, role, passes=PASSES):
    need(role in ROLES and type(passes) is int and 1 <= passes <= PASSES,
         'Invalid role or exposure horizon')
    exposure = Counter({identity: 0 for identity in schedule['union_image_ids']})
    for epoch in range(1, passes + 1):
        exposure.update(planned_ids(schedule, role, epoch))
    return {'passes': passes, 'images': passes * SLOTS, 'batches': passes * math.ceil(SLOTS / BATCH),
            'per_image': dict(sorted(exposure.items()))}


def build_schedule(base_ids, empty_ids, *, source_inventory_sha256, bank_manifest_sha256,
                   seed=SEED, passes=PASSES):
    """Build the one-photo plan from authenticated old TRAIN IDs and empty labels.

    The caller authenticates inventory and label bytes; the supplied SHA-256
    bindings remain part of the plan. No DEV content or predictions are read.
    """
    base, empty = sorted(base_ids), sorted(empty_ids)
    need(len(base) == len(set(base)) == SLOTS and all(isinstance(i, str) and
         re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in base), 'Expected 142 unique base identities')
    need(len(empty) == len(set(empty)) == 13 and set(empty) <= set(base), 'Expected 13 base empty identities')
    need(NEW_ID not in base, 'New photograph is already in the base inventory')
    need(type(seed) is int and seed == SEED and type(passes) is int and passes == PASSES,
         'Only the declared seed47/200-pass R139 plan is supported')
    need(_hash(source_inventory_sha256) and _hash(bank_manifest_sha256), 'Missing source/bank hash binding')
    nonempty = sorted(set(base) - set(empty))
    omission = _permutation(nonempty, {'domain': OMISSION_DOMAIN, 'seed': seed, 'image_ids': nonempty})
    schedule = {'schema': SCHEMA, 'seed': seed, 'passes': passes, 'batch_size': BATCH,
        'slots_per_pass': SLOTS, 'batches_per_pass': math.ceil(SLOTS / BATCH),
        'last_batch_size': SLOTS % BATCH, 'base_image_ids': base, 'empty_image_ids': empty,
        'new_image_id': NEW_ID, 'union_image_ids': sorted(base + [NEW_ID]),
        'source_inventory_sha256': source_inventory_sha256, 'bank_manifest_sha256': bank_manifest_sha256,
        'base_order_algorithm': {'permutation': 'python-random-MT19937-shuffle',
            'seed_integer': 'int(SHA256(canonical_JSON),16)',
            'canonical_JSON': 'sort_keys=True,separators=(comma,colon),allow_nan=False,UTF-8',
            'domain': BASE_DOMAIN, 'seed_fields': ['domain', 'seed', 'epoch', 'base_image_ids'],
            'global_training_rng_draws': 0, 'historical_R127_order_reproduced': False},
        'omission_order_algorithm': {'domain': OMISSION_DOMAIN,
            'seed_fields': ['domain', 'seed', 'image_ids'],
            'selection': 'omission_order[(epoch-1)%129]'},
        'omission_order': omission}
    schedule['per_pass'] = [{'epoch': epoch, 'omitted_image_id': omission[(epoch-1) % 129],
                             'new_image_id': NEW_ID, 'base_order_sha256': digest(base_order(schedule, epoch))}
                            for epoch in range(1, passes + 1)]
    schedule['expected_exposure'] = {role: planned_exposure(schedule, role) for role in ROLES}
    schedule['sha256'] = digest(schedule)
    return schedule


def validate_schedule(schedule):
    need(isinstance(schedule, dict) and schedule.get('schema') == SCHEMA, 'Wrong slot-plan schema')
    expected = build_schedule(schedule['base_image_ids'], schedule['empty_image_ids'],
        source_inventory_sha256=schedule['source_inventory_sha256'],
        bank_manifest_sha256=schedule['bank_manifest_sha256'], seed=schedule['seed'], passes=schedule['passes'])
    need(schedule == expected, 'Slot schedule differs from its declared identities, rule or hash')
    return schedule['sha256']


def slot_records(schedule, role, epoch, start, count):
    need(role in ROLES and type(start) is int and type(count) is int and 0 <= start < SLOTS
         and 1 <= count <= BATCH and start % BATCH == 0 and count == min(BATCH, SLOTS-start),
         'Slot batch must preserve the four-image batches and final two-image batch')
    base, actual = base_order(schedule, epoch), planned_ids(schedule, role, epoch)
    return [{'epoch': epoch, 'slot_in_epoch': slot, 'global_slot_index': (epoch-1)*SLOTS+slot,
             'base_image_id': base[slot], 'actual_image_id': actual[slot],
             'is_substitution': actual[slot] != base[slot]} for slot in range(start, start+count)]


class FixedSlotSampling:
    """Wrap a native union143 loader and record its actual 142-slot consumption."""
    def __init__(self, schedule, role, batch_size=BATCH):
        validate_schedule(schedule)
        need(role in ROLES and batch_size == BATCH, 'Fixed roles and batch four are required')
        self.schedule, self.role, self.batch_size = json.loads(encoded(schedule)), role, batch_size
        self.epochs, self.active_epoch, self.native_loader = [], 0, None
        self.exposures = Counter({identity: 0 for identity in schedule['union_image_ids']})
        self._index_by_id = None

    def install(self, loader):
        from ultralytics.data.build import InfiniteDataLoader
        import numpy as np
        need(self.native_loader is None and not self.epochs, 'Slot sampler installed more than once or after consumption')
        need(loader.num_workers == 0 and loader.batch_size == BATCH and loader.drop_last is False,
             'R139 requires the single-process batch-four non-dropping loader')
        dataset = loader.dataset
        ids = [Path(path).stem for path in dataset.im_files]
        need(len(ids) == len(set(ids)) == 143 and set(ids) == set(self.schedule['union_image_ids']),
             'Both roles must stage the exact 143-image union')
        shapes = np.asarray(dataset.batch_shapes)
        need(shapes.ndim == 2 and shapes.shape[1] == 2 and len(shapes) > 0 and
             bool(np.all(shapes == shapes[0])), 'Unequal rectangular batch shapes cannot be remapped')
        self._index_by_id = {identity: index for index, identity in enumerate(ids)}
        self.native_loader = {'staged_images': len(ids), 'staged_image_ids': ids,
            'consumed_slots_per_pass': SLOTS, 'workers': 0, 'batch_size': BATCH, 'drop_last': False,
            'original_loader_class': type(loader).__name__, 'original_sampler_class': type(loader.sampler).__name__,
            'base_order_from_original_sampler': False, 'rectangular_batch_shape': [int(v) for v in shapes[0]],
            'sampler_class': 'R139ExposureSampler', 'lazy_before_first_next': True}
        owner = self

        class R139ExposureSampler:
            def __len__(self):
                return SLOTS

            def __iter__(self):
                # This function is a generator. Construction may obtain iter(sampler),
                # but no epoch or identity is requested before its first next().
                yield from owner._native_indices()

        loader.close()
        result = InfiniteDataLoader(dataset=dataset, batch_size=BATCH, shuffle=False, num_workers=0,
            sampler=R139ExposureSampler(), pin_memory=loader.pin_memory, collate_fn=loader.collate_fn,
            worker_init_fn=loader.worker_init_fn, generator=loader.generator, drop_last=False)
        need(len(result) == math.ceil(SLOTS / BATCH), 'Wrapped loader batch budget differs')
        return result

    def start_epoch(self, epoch):
        need(type(epoch) is int and epoch == len(self.epochs)+1 and 1 <= epoch <= PASSES,
             'Slot passes must start contiguously at one')
        if self.epochs:
            self.finish_epoch(epoch-1)
        self.active_epoch = epoch
        self.epochs.append({'epoch': epoch, 'base_image_ids': base_order(self.schedule, epoch),
            'planned_image_ids': planned_ids(self.schedule, self.role, epoch), 'observed_image_ids': [],
            'batches_completed': 0, 'sampler_iterations': 0, 'completed': False})

    def _native_indices(self):
        need(self._index_by_id is not None and self.epochs and self.active_epoch == len(self.epochs),
             'Native sampler requested data before the training epoch callback')
        record = self.epochs[-1]
        need(record['sampler_iterations'] == 0 and not record['observed_image_ids'],
             'Native sampler repeated or prefetched a pass outside the declared callback')
        record['sampler_iterations'] = 1
        return [self._index_by_id[identity] for identity in record['planned_image_ids']]

    def record_batch(self, image_ids, epoch):
        need(self.epochs and self.active_epoch == epoch == self.epochs[-1]['epoch'],
             'Consumed batch has no active slot pass')
        record = self.epochs[-1]
        need(record['sampler_iterations'] == 1 and not record['completed'], 'Batch has no single active sampler pass')
        start = len(record['observed_image_ids'])
        actual = list(image_ids)
        slots = slot_records(self.schedule, self.role, epoch, start, len(actual))
        need(actual == [row['actual_image_id'] for row in slots], 'Actual image order differs from the fixed slot plan')
        record['observed_image_ids'].extend(actual)
        record['batches_completed'] += 1
        self.exposures.update(actual)
        return slots

    def finish_epoch(self, epoch):
        need(self.epochs and self.epochs[-1]['epoch'] == epoch, 'Finishing a different slot pass')
        record = self.epochs[-1]
        need(record['sampler_iterations'] == 1 and record['observed_image_ids'] == record['planned_image_ids']
             and len(record['observed_image_ids']) == SLOTS and record['batches_completed'] == 36,
             'Slot pass did not complete all 142 images and 36 batches')
        record['completed'] = True
        return {'epoch': epoch, 'images': SLOTS, 'batches': 36,
                'substitutions': int(self.role == 'candidate')}

    def state(self):
        return json.loads(encoded({'schema': STATE_SCHEMA, 'schedule_sha256': self.schedule['sha256'],
            'role': self.role, 'batch_size': self.batch_size, 'native_loader': self.native_loader,
            'epochs': self.epochs, 'images_seen': sum(self.exposures.values()),
            'batches_seen': sum(row['batches_completed'] for row in self.epochs),
            'per_image': dict(sorted(self.exposures.items()))}))


def validate_state(state, schedule, role, *, complete_passes=None):
    validate_schedule(schedule)
    need(state.get('schema') == STATE_SCHEMA and state.get('role') == role and role in ROLES
         and state.get('schedule_sha256') == schedule['sha256'] and state.get('batch_size') == BATCH,
         'Slot receipt identity differs')
    native = state['native_loader']
    need(isinstance(native, dict) and native['staged_images'] == 143
         and len(native['staged_image_ids']) == len(set(native['staged_image_ids'])) == 143
         and set(native['staged_image_ids']) == set(schedule['union_image_ids'])
         and native['workers'] == 0 and native['batch_size'] == BATCH and native['drop_last'] is False
         and native['consumed_slots_per_pass'] == SLOTS and native['base_order_from_original_sampler'] is False
         and native['sampler_class'] == 'R139ExposureSampler' and native['lazy_before_first_next'] is True,
         'Slot loader did not stage the fixed union and consume the separate base schedule')
    epochs = state['epochs']
    need(isinstance(epochs, list) and 1 <= len(epochs) <= PASSES, 'Missing slot consumption')
    exposures = Counter({identity: 0 for identity in schedule['union_image_ids']})
    batches = 0
    for epoch, row in enumerate(epochs, 1):
        planned = planned_ids(schedule, role, epoch)
        observed = row['observed_image_ids']
        need(row['epoch'] == epoch and row['base_image_ids'] == base_order(schedule, epoch)
             and row['planned_image_ids'] == planned and row['sampler_iterations'] == 1,
             'Recorded base order or mapped pass differs')
        need(0 < len(observed) <= SLOTS and observed == planned[:len(observed)]
             and (len(observed) == SLOTS or len(observed) % BATCH == 0)
             and row['batches_completed'] == math.ceil(len(observed)/BATCH), 'Consumed slot prefix differs')
        if epoch < len(epochs) or complete_passes is not None:
            need(row['completed'] is True and len(observed) == SLOTS, 'Incomplete pass reported as complete')
        else:
            need(type(row['completed']) is bool and (not row['completed'] or len(observed) == SLOTS),
                 'Invalid slot completion marker')
        exposures.update(observed)
        batches += row['batches_completed']
    need(state['images_seen'] == sum(exposures.values()) and state['batches_seen'] == batches
         and state['per_image'] == dict(sorted(exposures.items())), 'Exposure receipt totals differ')
    if complete_passes is not None:
        need(type(complete_passes) is int and len(epochs) == complete_passes, 'Completed pass count differs')
        expected = planned_exposure(schedule, role, complete_passes)
        need(state['images_seen'] == expected['images'] and batches == expected['batches']
             and state['per_image'] == expected['per_image'], 'Complete observed exposure differs from plan')
    return {'passes': len(epochs), 'images': state['images_seen'], 'batches': batches,
            'new_photo_presentations': exposures[NEW_ID]}


def compare_slot_trace_batches(reference, candidate, schedule):
    """Compare actual zero/zero augmentation and per-image consumed tensors.

    Source identity/bytes may differ only at the predeclared substitution slot.
    Global/private RNG states, native draws and applied private parameters must
    remain equal there too. Shared images inside a changed batch still require
    equal individual augmented pixels and supervision.
    """
    from rotation_trace_r127 import _validate_row
    index = reference['batch_index']
    need(type(index) is int and index >= 0 and candidate['batch_index'] == index, 'Paired batch index differs')
    epoch, start = index // 36 + 1, (index % 36) * BATCH
    count = min(BATCH, SLOTS-start)
    need(reference['epoch'] == candidate['epoch'] == epoch, 'Paired epoch differs')
    for role, row in [('reference', reference), ('candidate', candidate)]:
        slots = slot_records(schedule, role, epoch, start, count)
        ids = [slot['actual_image_id'] for slot in slots]
        need(row['slot_trace'] == slots and row['image_ids'] == ids and len(set(ids)) == count
             and set(row['images_by_image']) == set(row['labels_by_image']) == set(ids)
             and len(row['augmentation_trace']) == count, 'Paired slot or per-image tensor membership differs')
    shared = substitutions = 0
    for offset, (old, new) in enumerate(zip(reference['augmentation_trace'], candidate['augmentation_trace'])):
        _validate_row(old, 0.0)
        _validate_row(new, 0.0)
        old_id, new_id = reference['image_ids'][offset], candidate['image_ids'][offset]
        slot = candidate['slot_trace'][offset]
        need(old['image_id'] == old_id and new['image_id'] == new_id
             and old['image_index'] == new['image_index'] == slot['global_slot_index'],
             'Augmentation trace does not bind the consumed image slot')
        if slot['is_substitution']:
            # Shapes and dtypes are common because every authenticated original
            # has the same dimensions and the native pipeline is unchanged.
            old_cmp, new_cmp = json.loads(encoded(old)), json.loads(encoded(new))
            for row in (old_cmp, new_cmp):
                row['image_id'] = 'declared_source_substitution'
                row['source_image']['sha256'] = 'declared_source_substitution'
                row['source_labels_sha256'] = 'declared_source_substitution'
            need(old_cmp == new_cmp, 'Stochastic treatment-slot controls differ')
            substitutions += 1
        else:
            need(old_id == new_id and old == new, 'Shared source or augmentation decisions differ')
            need(reference['images_by_image'][old_id] == candidate['images_by_image'][new_id]
                 and reference['labels_by_image'][old_id] == candidate['labels_by_image'][new_id],
                 'Shared augmented pixels or labels differ within the paired batch')
            shared += 1
    if not substitutions:
        need(reference['image_tensor'] == candidate['image_tensor'] and
             reference['consumed_tensor_sha256'] == candidate['consumed_tensor_sha256'],
             'Untreated complete batch tensors differ')
    return {'images': count, 'shared_images': shared, 'substituted_images': substitutions,
            'zero_rotation_both': True, 'shared_pixels_and_labels_equal': True,
            'stochastic_controls_equal_at_every_slot': True}


def self_check():
    """Synthetic schedule assertions only; never described as native execution."""
    before = random.getstate()
    base = [f'fixture_{i:03d}' for i in range(SLOTS)]
    plan = build_schedule(base, base[:13], source_inventory_sha256=digest(base),
                          bank_manifest_sha256=digest({'fixture_new_id': NEW_ID}))
    need(validate_schedule(plan) == plan['sha256'], 'Fixture plan fails its own binding')
    control, treatment = (plan['expected_exposure'][role] for role in ROLES)
    need(control['images'] == treatment['images'] == 28400 and control['batches'] == treatment['batches'] == 7200,
         'Fixed-budget arithmetic differs')
    need(control['per_image'][NEW_ID] == 0 and treatment['per_image'][NEW_ID] == 200,
         'New-image exposure differs')
    need(all(treatment['per_image'][i] == 200 for i in base[:13]), 'Empty-image exposure was reduced')
    nonempty = Counter(treatment['per_image'][i] for i in base[13:])
    need(nonempty == Counter({198: 71, 199: 58}), 'Balanced omission exposure differs')
    for epoch in range(1, PASSES+1):
        original, changed = planned_ids(plan, 'reference', epoch), planned_ids(plan, 'candidate', epoch)
        need(set(original) == set(base) and len(set(changed)) == SLOTS, 'Duplicate/missing slot identity')
        need(sum(a != b for a, b in zip(original, changed)) == 1 and len(changed[-2:]) == 2,
             'Treatment dose or final batch differs')
    rejected = []
    for name, mutation in [('empty_omission', lambda p: p['omission_order'].__setitem__(0, base[0])),
                           ('order_hash', lambda p: p['per_pass'][0].__setitem__('base_order_sha256', '0'*64)),
                           ('new_count', lambda p: p['expected_exposure']['candidate']['per_image'].__setitem__(NEW_ID, 201))]:
        altered = json.loads(encoded(plan)); mutation(altered)
        try:
            validate_schedule(altered)
        except SlotError:
            rejected.append(name)
        else:
            raise SlotError('Tampered fixture accepted: '+name)
    need(random.getstate() == before, 'Schedule generation changed the process-global Python RNG')
    return {'schema': 'r139-slot-contract-fixture-v1', 'status': 'pass', 'fixture_not_cassette_data': True,
            'full_passes_checked': 200, 'reference_presentations': control['images'],
            'candidate_presentations': treatment['images'], 'new_photo_presentations': 200,
            'nonempty_old_exposure_histogram': dict(sorted(nonempty.items())),
            'protected_empty_presentations_each': 200, 'tampered_plans_rejected': rejected,
            'process_global_python_rng_unchanged': True, 'native_loader_executed': False,
            'model_forwards': 0, 'optimizer_updates': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['self-check'])
    args = parser.parse_args()
    print(json.dumps(self_check(), indent=2))
