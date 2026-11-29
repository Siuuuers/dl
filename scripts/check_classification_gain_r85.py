#!/usr/bin/env python3
"""CPU treatment/data guard for native cls0.5 versus1.0; no optimizer steps."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.utils.torch_utils import init_seeds

from check_partial_classification_r51 import run_criterion, assert_same, same_tensor
import run_classification_gain_r85 as study


def loader_guard(work, plan):
    records = {}
    for arm in study.ARMS:
        folder = work/'datasets'/arm
        cfg = get_cfg(overrides={**study.recipe(study.ACTIVE_SEED, arm), 'task': 'pose', 'mode': 'train', 'workers': 0})
        for split in ('train', 'val'):
            init_seeds(study.ACTIVE_SEED, deterministic=True)
            dataset = build_yolo_dataset(cfg, str(folder/'images'/split), 4, study.read(folder/'data.yaml'),
                                         mode=split, rect=split == 'val', stride=32)
            counts = study.verify_loader(folder, plan, arm, split, dataset)
            shuffle = split == 'train' and bool(np.all(dataset.batch_shapes == dataset.batch_shapes[0]))
            loader = build_dataloader(dataset, 4, 0, shuffle=shuffle, rank=-1, pin_memory=False, device='cpu')
            study.need(len(loader) == (35 if split == 'train' else 5), 'Native loader batch count differs')
            batch = next(iter(loader))
            shape = list(batch['img'].shape)
            study.need(dataset.rect and cfg.imgsz == 1280 and shape[0:2] == [4, 3]
                       and shape[2:] == list(map(int, dataset.batch_shapes[0])), 'Native rectangular input geometry differs')
            h = hashlib.sha256()
            for key in ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints'):
                value = batch[key].detach().cpu().contiguous()
                h.update(key.encode()+str(value.dtype).encode()+str(tuple(value.shape)).encode()+value.numpy().tobytes())
            records[arm+'/'+split] = dict(counts=counts, batches=len(loader), first_image_ids=[Path(p).stem for p in batch['im_file']],
                first_batch_shape=shape, first_augmented_batch_sha256=h.hexdigest(), native_cached_coordinates_verified=True)
            del loader, dataset, batch
    for split in ('train', 'val'):
        study.need(records[study.ARMS[0]+'/'+split] == records[study.ARMS[1]+'/'+split], 'Paired native loader behavior differs')
    return records


def fixture(work, plan):
    folder = work/'datasets'/study.ARMS[0]
    chosen = []
    for row in plan['roles'][study.ARMS[0]]:
        if row['split'] != 'train':
            continue
        values = [list(map(float, line.split())) for line in (folder/row['label']).read_text().splitlines() if line.strip()]
        known = [sum(v[i] > 0 for i in (7, 10)) for v in values]
        if 2 in known and any(n < 2 for n in known):
            chosen.append((row, values))
    study.need(len(chosen) >= 2, 'Need two real mixed-visibility training images')
    images, rows = [], []
    for index, (entry, values) in enumerate(chosen[:2]):
        raster = Image.open(folder/entry['image']).convert('RGB').resize((320, 192))
        images.append(torch.from_numpy(np.array(raster)).permute(2, 0, 1).float()/255)
        rows.extend((index, v) for v in values)
    images.append(torch.zeros_like(images[0]))
    batch = {'img': torch.stack(images), 'batch_idx': torch.tensor([i for i, v in rows], dtype=torch.float32),
        'cls': torch.tensor([[v[0]] for i, v in rows]), 'bboxes': torch.tensor([v[1:5] for i, v in rows]),
        'keypoints': torch.tensor([v[5:] for i, v in rows]).reshape(-1, 2, 3)}
    return batch, [{'image_id': r['id'], 'image_sha256': r['image_sha256'], 'label_sha256': r['label_sha256']} for r, v in chosen[:2]]


def measured(model, criterion, predictions, batch):
    targets, hooks = {}, []
    for name in ('one2many', 'one2one'):
        def capture(module, args, output, _name=name):
            study.need(_name not in targets, 'Multiple unexpected classification calls')
            targets[_name] = args[1].detach().clone()
        hooks.append(getattr(criterion, name).bce.register_forward_hook(capture))
    try:
        result = run_criterion(model, criterion, predictions, batch)
    finally:
        for hook in hooks:
            hook.remove()
    result['soft_targets'] = targets
    return result


def run(root, work):
    study.check_frozen_sources(root)
    plan = study.verify_stage(root, work)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    loaders = loader_guard(work, plan)
    batch, images = fixture(work, plan)
    torch.manual_seed(46)
    model = YOLO(str(work/'initializer/cassette_lower_epoch173.pt')).model.float().cpu().train()
    model.requires_grad_(True)
    initial = deepcopy(model.state_dict())
    with torch.no_grad():
        predictions = model(batch['img'])
    checks, schedules = {}, {}
    for epoch in (1, 30):
        outcomes = {}
        for role in ('native', *study.ARMS):
            arm = study.ARMS[0] if role == 'native' else role
            # New config objects prevent shared hyp references from contaminating controls.
            model.args = get_cfg(overrides={**study.recipe(study.ACTIVE_SEED, arm), 'task': 'pose', 'mode': 'train'})
            criterion = model.init_criterion() if role == 'native' else study.make_criterion(model, arm)
            for _ in range(epoch-1):
                criterion.update()
            study.observe(criterion, arm, epoch)
            outcomes[role] = measured(model, criterion, predictions, batch)
        control, candidate = (outcomes[a] for a in study.ARMS)
        assert_same(outcomes['native'], control)
        same_tensor(candidate['loss'][3], 2*control['loss'][3])
        study.need(float(control['loss'][3]) > 0, 'Classification guard has zero loss')
        branch_checks = {}
        for branch in ('one2many', 'one2one'):
            same_tensor(candidate['soft_targets'][branch], control['soft_targets'][branch])
            for a, b in zip(control['assigned'][branch], candidate['assigned'][branch]):
                same_tensor(a, b)
            grad = control['gradients'][branch]['scores']
            study.need(bool(torch.count_nonzero(grad)), 'Classification logit gradient absent')
            same_tensor(candidate['gradients'][branch]['scores'], 2*grad)
            for key in ('boxes', 'kpts', 'kpts_sigma'):
                same_tensor(control['gradients'][branch][key], candidate['gradients'][branch][key])
            fg = control['assigned'][branch][0]
            study.need(bool(fg.any()) and bool((~fg).any()), 'Guard must exercise foreground and background')
            branch_checks[branch] = dict(foreground_anchors=int(fg.sum()), background_anchors=int((~fg).sum()),
                normalizer=float(control['soft_targets'][branch].sum().clamp(min=1)),
                logit_gradient_factor=2, soft_targets_bitwise_equal=True)
        for index in (0, 1, 2, 4, 5):
            same_tensor(control['loss'][index], candidate['loss'][index])
        for key in control['flow_gradients']:
            same_tensor(control['flow_gradients'][key], candidate['flow_gradients'][key])
        checks[str(epoch)] = dict(branches=branch_checks, control_loss=control['loss'].tolist(), candidate_loss=candidate['loss'].tolist())
    for arm in study.ARMS:
        model.args = get_cfg(overrides={**study.recipe(study.ACTIVE_SEED, arm), 'task': 'pose', 'mode': 'train'})
        criterion = study.make_criterion(model, arm)
        schedules[arm] = []
        for epoch in range(1, 31):
            schedules[arm].append(study.observe(criterion, arm, epoch))
            if epoch < 30:
                criterion.update()
    model.load_state_dict(initial)
    model.zero_grad(set_to_none=True)
    study.need(all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items()), 'Guard did not restore model state')
    return dict(schema='classification-gain-r85-cpu-guard-v1', status='passed', training_seed=study.ACTIVE_SEED,
        guard_fixture_seed=46, optimizer_updates=0, full_network_backwards=0,
        fixed_output_criterion_backwards=6, rle_flow_parameters_differentiated=True, model_forwards=1,
        plan_sha256=study.sha(work/'plan.json'), source_sha256_file=study.sha(work/'source.json'),
        source_sha256=study.source_files(root), native_control_bitwise_equal=True,
        classification_loss_and_logit_gradients_exactly_doubled=True,
        assignments_and_nonclassification_terms_bitwise_equal=True, native_decay_identical_both_arms=True,
        model_state_restored=True, guard_input_shape=list(batch['img'].shape), images=images,
        extra_fixture_image='synthetic blank', loader_checks=loaders, epoch_checks=checks, native_schedules=schedules,
        limits=['The320x192 differentiation fixture checks treatment correctness, not recognition quality.',
                'Native1280-pixel loaders/coordinates and paired first augmented batches are checked separately.',
                'All consumed augmented batches and78 optimizer updates are verified only when GPU training runs.',
                'Fixed-output derivative equality does not guarantee future parameter updates or improved detection.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=study.SEEDS, required=True)
    args = parser.parse_args()
    study.set_seed(args.seed)
    result = run(args.root.resolve(), args.work.resolve())
    study.frozen(args.output, study.encoded(result))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
