#!/usr/bin/env python3
"""Fresh paired training with bounded observation of native accumulated AdamW steps.

The inherited R95 data, loss, training and endpoint contracts remain intact.
This driver adds a separate, source-bound observation contract. A reduced-size
CPU prefix proves passivity before a disposable full-size GPU resource trial.
Historical stripped EMA checkpoints cannot supply the raw optimizer history.
"""
import argparse
import ast
from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
import run_one2one_background_r95 as inherited

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-optimizer-observer-r98'
PROTOCOL_PATH = 'docs/thesis/evidence/optimizer-observer-r98/protocol.json'
INHERITED_GUARD = 'docs/thesis/evidence/one2one-background-r95/published-native-cpu-guard.json'
CAPTURES = (5, 40, 80)
CLASSIFIER = 'model.23.one2one_cv3.'
ROLES = inherited.ROLES
need, sha, digest = inherited.need, inherited.sha, inherited.digest
read, save, put, encoded, checked = inherited.read, inherited.save, inherited.put, inherited.encoded, inherited.checked


def local_source_files(root):
    pending = {Path(__file__).name, 'optimizer_observer_r98.py', 'verify_optimizer_observer_r98.py',
               'build_optimizer_observer_r98_notebook.py', 'package_optimizer_observer_r98.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file() and not path.is_symlink(), 'Missing dependency: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [v.name for v in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                candidate = module.split('.')[0] + '.py'
                if (root / 'scripts' / candidate).is_file() and candidate not in seen:
                    pending.add(candidate)
    return {'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)}


def protocol():
    return {'schema': 'optimizer-observer-r98-protocol-v1', 'purpose': 'Measure the real accumulated classifier update, not a new treatment.',
        'inherited_experiment': inherited.protocol(), 'fresh_training_required': True,
        'observer': {'capture_updates': list(CAPTURES), 'expected_last_batch_indices': [5, 430, 1070],
            'all_native_updates_logged': 80, 'raw_parameter_scope': CLASSIFIER,
            'native_optimizer_body_unchanged': True, 'enabled_AMP_supported': False,
            'maximum_targets_per_capture': 3,
            'target_selection': 'Before predictions, round-robin by batch image then annotation order, visibility-count <2. No prediction-based replacement.',
            'anchor_selection': 'The preselected target native one-to-one assigned owner, including zero-target foreground. Absent owner stays absent.',
            'projection': 'Classifier Jacobian from the existing TRAIN graph dot observed classifier parameter delta.',
            'finite_probe': 'Three classifier-scale forwards on complete cached detached features in original TRAIN modes, with live buffers/RNG restored.',
            'cached_feature_arrays_retained': True, 'extra_full_model_training_forwards': 0,
            'maximum_selected_logit_autograd_calls_per_arm': 9,
            'maximum_classifier_scale_forwards_per_arm': 9,
            'trailing_unstepped_batches': 9, 'flush_trailing_accumulation': False,
            'cross_arm_update_comparison_is_not_same_state_causal_contrast': True},
        'cpu_passivity': {'imgsz': 320, 'batch': 4, 'native_rect': True, 'epochs_setting': 30,
            'batches_per_disposable_run': 6, 'native_updates_per_run': 5,
            'runs': ['reference-off', 'reference-on', 'candidate-off', 'candidate-on'],
            'required': 'Exact same-runtime losses, inputs, raw parameters/buffers, optimizer, scaler, EMA, gradients and RNG with observation off/on.',
            'scope': 'Implementation guard at reduced resolution, not detection accuracy or fused-GPU equivalence.'},
        'resource_trial': {'role': 'candidate', 'imgsz': 1280, 'batches': 6, 'updates': 5,
            'fresh_initializer': True, 'separate_from_production': True},
        'endpoint_evaluation': 'Unchanged inherited 40 original-image forwards, both native heads, final EMA models, development-only.',
        'model_promotion': False, 'manuscript_change': False}


def source_check(root, revision, driver_sha):
    need(re.fullmatch('[0-9a-f]{40}', revision or '') and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Published full source pins required')
    need(inherited.rev(root) == revision, 'Source revision differs. Preserve this directory and choose a fresh run directory.')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(), 'Changed source checkout preserved')
    need(Path(__file__).resolve() == (root / 'scripts' / Path(__file__).name).resolve(), 'Run the pinned driver')
    checked(Path(__file__), driver_sha)
    closure = local_source_files(root)
    tree = subprocess.check_output(['git', 'ls-tree', '-r', 'HEAD'], cwd=root, text=True)
    objects = {line.split('\t', 1)[1]: line.split('\t', 1)[0].split() for line in tree.splitlines()}
    for relative in closure:
        data = (root / relative).read_bytes()
        mode, kind, identity = objects.get(relative, ('', '', ''))
        need(mode in ('100644', '100755') and kind == 'blob' and
             hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == identity, 'Dependency Git object differs: ' + relative)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published observer protocol differs')
    need(read(root / inherited.PROTOCOL_PATH) == inherited.protocol(), 'Inherited protocol differs')
    return {'source': revision, 'driver_sha256': driver_sha, 'source_files_sha256': closure}


def observation_plan(root, work):
    return {'schema': 'optimizer-observer-r98-staging-v1', 'source': inherited.rev(root),
        'source_files_sha256': local_source_files(root), 'protocol': protocol(),
        'inherited_staging_sha256': sha(work / 'staging.json'),
        'protocol_file_sha256': sha(root / PROTOCOL_PATH), 'inherited_guard_sha256': sha(root / INHERITED_GUARD)}


def prepare(root, work, archive, inputs):
    plan, _, _ = inherited.label_plan(root, archive)
    inherited.r47.obtain_inputs(root, inputs)
    inherited.base.obtain_supplementary(root, inputs, plan['roles']['candidate'])
    inherited.prepare(root, work, archive, inputs)
    put(work / 'observer-plan.json', encoded(observation_plan(root, work)))
    # This old guard is explicitly reused, not presented as a new execution.
    from one2one_background_r95 import verify_guard
    guard = read(root / INHERITED_GUARD)
    verify_guard(guard)
    put(work / 'loss-guard.json', (root / INHERITED_GUARD).read_bytes())
    put(work / 'loss-guard-provenance.json', encoded({'reused': True, 'source_path': INHERITED_GUARD,
        'source_sha256': sha(root / INHERITED_GUARD), 'new_model_forwards': 0,
        'meaning': 'Previously executed fixed-loss differentiation guard. Current native source hashes and source dependencies are reverified.'}))
    inherited.cpu_loader_preflight(root, work, archive)
    inherited.verify_cpu_gates(root, work, read(work / 'staging.json'))
    verify_stage(root, work, archive)


def verify_stage(root, work, archive):
    plan = inherited.verify_stage(root, work, archive)
    need(read(work / 'observer-plan.json') == observation_plan(root, work), 'Observer source/protocol/input plan changed')
    inherited.verify_cpu_gates(root, work, plan)
    return plan


def tree_hash(value):
    """Deterministic, typed hash for nested live state without serialization IDs."""
    import numpy as np
    import torch
    h = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous()
            h.update(b'tensor' + str(item.dtype).encode() + str(tuple(item.shape)).encode() + item.numpy().tobytes())
        elif isinstance(item, np.ndarray):
            h.update(b'array' + str(item.dtype).encode() + str(item.shape).encode() + item.tobytes())
        elif isinstance(item, dict):
            h.update(b'dict')
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            h.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item:
                visit(child)
        else:
            h.update(type(item).__name__.encode() + repr(item).encode())
    visit(value)
    return h.hexdigest()


def live_state(trainer):
    import torch
    from analyze_training_batch_r92 import rng_snapshot
    return {'parameters_and_persistent_buffers': tree_hash(trainer.model.state_dict()),
        'all_buffers': tree_hash(dict(trainer.model.named_buffers())),
        'module_modes': tree_hash({k: m.training for k, m in trainer.model.named_modules()}),
        'requires_grad': tree_hash({k: p.requires_grad for k, p in trainer.model.named_parameters()}),
        'gradients': tree_hash({k: p.grad for k, p in trainer.model.named_parameters()}),
        'optimizer': tree_hash(trainer.optimizer.state_dict()), 'scaler': tree_hash(trainer.scaler.state_dict()),
        'ema': tree_hash(trainer.ema.ema.state_dict()), 'ema_updates': int(trainer.ema.updates),
        'rng': tree_hash(rng_snapshot(torch))}


def select_targets(batch):
    """Annotation-only, balanced image selection before logits exist."""
    import torch
    indices = batch['batch_idx'].view(-1).to(torch.int64)
    known = (batch['keypoints'][..., 2] > 0).sum(-1)
    queues = []
    for image_index, image_path in enumerate(batch['im_file']):
        rows = torch.where(indices == image_index)[0].tolist()
        queues.append(deque({'image_index': image_index, 'image_id': Path(image_path).stem,
            'batch_target_row': row, 'target_local_index': local, 'known_corners': int(known[row])}
            for local, row in enumerate(rows) if int(known[row]) < 2))
    selected = []
    while len(selected) < 3 and any(queues):
        for queue in queues:
            if queue and len(selected) < 3:
                selected.append(queue.popleft())
    return selected


class ClassifierTap:
    """Observe an existing graph, then measure a restored fixed-feature probe."""
    def __init__(self, trainer, observer):
        self.trainer, self.observer = trainer, observer
        self.head = trainer.model.model[-1]
        self.classifier = dict((n, p) for n, p in trainer.model.named_parameters() if n.startswith(CLASSIFIER))
        self.active, self.targets, self.features, self.assignment = False, [], None, None
        self.jacobian_calls = self.classifier_scale_forwards = 0
        self.jacobian_completions = self.classifier_scale_completions = 0
        branch = trainer.model.criterion.one2one
        self.handles = [self.head.register_forward_pre_hook(self.before_head),
            self.head.register_forward_hook(self.after_head),
            branch.assigner.register_forward_hook(self.assigned, with_kwargs=True),
            branch.bce.register_forward_pre_hook(self.before_bce)]

    def begin(self, batch, active):
        need(self.features is None and self.assignment is None, 'Previous probe not consumed')
        self.active = active
        self.targets = select_targets(batch) if active else []
        self.selected_before_predictions = active

    def before_head(self, module, args):
        if not self.active:
            return
        import torch
        from analyze_training_batch_r92 import rng_snapshot
        need(module.training and self.features is None, 'Probe must use a single native TRAIN forward')
        self.before_buffers = {n: b.detach().clone() for n, b in module.one2one_cv3.named_buffers()}
        self.before_rng = rng_snapshot(torch)
        self.modes = {n: m.training for n, m in module.one2one_cv3.named_modules()}

    def after_head(self, module, args, output):
        if self.active:
            need(isinstance(output, dict) and 'one2one' in output, 'Unexpected native head return')
            self.features = [x.detach().clone() for x in output['one2one']['feats']]
            need(all(not x.requires_grad for x in self.features), 'Features are not detached')
            self.feature_shapes = [list(x.shape) for x in self.features]
            self.feature_strides = [list(x.stride()) for x in self.features]

    def assigned(self, module, args, kwargs, result):
        if self.active:
            need(self.assignment is None and len(result) == 5, 'Repeated assignment')
            self.assignment = (result[2].detach(), result[3].detach().bool(), result[4].detach())

    def before_bce(self, module, args):
        if not self.active:
            return
        import torch
        from analyze_training_batch_r92 import rng_snapshot
        logits, targets = args
        q, foreground, owner = self.assignment
        need(self.features is not None and torch.equal(q.to(targets.dtype), targets), 'Assignment target differs')
        before_grad = tree_hash({n: p.grad for n, p in self.trainer.model.named_parameters()})
        before_buffers = tree_hash(dict(self.trainer.model.named_buffers()))
        before_rng = tree_hash(rng_snapshot(torch))
        self.anchors = []
        for target in self.targets:
            b = target['image_index']
            anchors = torch.where(foreground[b] & (owner[b] == target['target_local_index']))[0]
            identity = {**target, 'selected_before_predictions': True}
            if len(anchors) == 0:
                self.observer.record_classifier_projection(identity, None, metadata={'status': 'absent_native_owner', 'fixed_anchor': None})
                self.anchors.append(None)
                continue
            need(len(anchors) == 1, 'Native one-to-one target has multiple owners')
            anchor = int(anchors[0])
            z, target_q = logits[b, anchor, 0], targets[b, anchor, 0]
            self.jacobian_calls += 1
            grads = torch.autograd.grad(z, tuple(self.classifier.values()), retain_graph=True, allow_unused=True)
            self.jacobian_completions += 1
            p, qvalue = float(z.detach().sigmoid()), float(target_q)
            bce = float(torch.nn.functional.binary_cross_entropy_with_logits(z.detach(), target_q))
            derivative = (p - qvalue) ** 3 + 2 * (p - qvalue) * p * (1 - p) * bce
            self.observer.record_classifier_projection(identity,
                {n: None if g is None else g.detach() for n, g in zip(self.classifier, grads)},
                logit_value=float(z.detach()), metadata={'status': 'assigned', 'fixed_anchor': anchor,
                    'native_foreground': True, 'native_target_q': qvalue, 'pre_step_probability': p,
                    'foreground_qfl_beta2_unscaled_dloss_dlogit': derivative,
                    'features_detached': True, 'training_mode': True, 'classifier_only': True})
            self.anchors.append((b, anchor))
        need(before_grad == tree_hash({n: p.grad for n, p in self.trainer.model.named_parameters()}) and
             before_buffers == tree_hash(dict(self.trainer.model.named_buffers())) and
             before_rng == tree_hash(rng_snapshot(torch)), 'Existing-graph Jacobian changed live state')
        self.assignment = None

    def finish(self, record, tensors):
        if not record['capture_selected']:
            need(not self.active, 'Unselected update had active probe')
            return
        import torch
        from analyze_training_batch_r92 import rng_snapshot, rng_restore
        need(self.active and self.features is not None and self.assignment is None, 'Selected update lacks captured graph')
        state = live_state(self.trainer)
        buffers = {n: b.detach().clone() for n, b in self.trainer.model.named_buffers()}
        live_rng = rng_snapshot(torch)
        features_hash = tree_hash(self.features)
        outputs = None
        try:
            with torch.no_grad():
                for name, buffer in self.head.one2one_cv3.named_buffers():
                    buffer.copy_(self.before_buffers[name])
                rng_restore(torch, self.before_rng)
                scale_outputs = []
                for i, x in enumerate(self.features):
                    self.classifier_scale_forwards += 1
                    scale_outputs.append(self.head.one2one_cv3[i](x).view(x.shape[0], 1, -1))
                    self.classifier_scale_completions += 1
                outputs = torch.cat(scale_outputs, dim=-1)
        finally:
            with torch.no_grad():
                for name, buffer in self.trainer.model.named_buffers():
                    buffer.copy_(buffers[name])
            rng_restore(torch, live_rng)
        need(live_state(self.trainer) == state, 'Finite classifier probe changed live training state')
        need(self.modes == {n: m.training for n, m in self.head.one2one_cv3.named_modules()}, 'Classifier modes changed')
        need(len(record['classifier_projections']) == len(self.targets), 'Projection target order differs')
        for index, (row, anchor) in enumerate(zip(record['classifier_projections'], self.anchors)):
            if anchor is None:
                continue
            b, a = anchor
            pre, post = row['pre_step_logit'], float(outputs[b, 0, a])
            row['finite_held_feature_probe'] = {'pre_step_logit': pre, 'post_step_logit': post,
                'logit_change': post - pre, 'training_mode_preserved': True,
                'full_cached_batch_and_spatial_extent': True, 'fixed_feature_sha256': features_hash,
                'fixed_anchor': True, 'buffers_restored': True, 'rng_restored': True,
                'optimizer_state_restored': True, 'ema_state_restored': True,
                'optimizer_and_ema_action': 'unchanged_verified', 'classifier_forward_calls': len(self.features),
                'full_model_forward_calls': 0, 'finite_minus_linear_projection': post - pre - row['classifier_fixed_feature_first_order_projection']}
            row['finite_held_feature_logit_change_measured'] = True
            tensors[f'finite_probe/{index:03d}/pre_post_logits'] = torch.tensor([pre, post], dtype=torch.float64)
        for i, feature in enumerate(self.features):
            tensors[f'finite_probe/features/{i}'] = feature.detach().cpu().clone()
        for name, buffer in self.before_buffers.items():
            tensors['finite_probe/pre_forward_classifier_buffer/' + name] = buffer.detach().cpu().clone()
        record['finite_probe'] = {'scope': 'classifier_only_at_fixed_detached_features',
            'fixed_feature_sha256': features_hash, 'feature_shapes': self.feature_shapes,
            'feature_strides': self.feature_strides, 'feature_dtype': 'torch.float32',
            'feature_arrays_saved': True, 'classifier_scale_forward_calls': len(self.features),
            'extra_full_model_forward_calls': 0, 'all_live_state_equal_before_after': True,
            'live_state_sha256': state, 'preselected_targets': self.targets,
            'no_targets_case': not self.targets, 'restoration_scope': 'parameters, all buffers, gradients, optimizer, scaler, EMA, RNG, modes'}
        self.active, self.features, self.targets = False, None, []

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def runtime(device):
    if device != 'cpu':
        return inherited.r45.runtime()
    import torch
    import ultralytics
    from importlib.metadata import version
    from one2one_background_r95 import verify_native_sources
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'device': 'cpu',
        'native': verify_native_sources(), 'ultralytics': ultralytics.__version__,
        'packages': {n: version(n) for n in ('torchvision', 'numpy', 'Pillow', 'opencv-python', 'psutil')}}


def train(root, work, archive, role, *, mode='full', observe=True):
    """Use native trainer scheduling; only short disposable runs raise StopPrefix."""
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.utils import SETTINGS
    from one2one_background_r95 import One2OneBackgroundLoss, verify_native_sources
    from optimizer_observer_r98 import NativeOptimizerObserver
    plan = verify_stage(root, work, archive)
    device = 'cpu' if mode == 'guard' else '0'
    current = runtime(device)
    need(current['native'] == verify_native_sources(), 'Native source identity differs')
    short = mode != 'full'
    name = ('cpu-guard/' + role + ('-on' if observe else '-off')) if mode == 'guard' else 'resource-trial' if mode == 'trial' else role
    out, folder = work / name, work / 'datasets' / role
    need(not out.exists(), 'Existing partial/completed run preserved: ' + str(out))
    out.mkdir(parents=True)
    initializer = checked(work / 'initializer/cassette_lower_epoch173.pt', inherited.INIT)
    ids = sorted(e['id'] for e in plan['roles'][role] if e['split'] == 'train')
    controller = One2OneBackgroundLoss(ids, 2, role=role, protocol_sha256=sha(work / 'staging.json'))
    progress = {'schema': 'optimizer-observer-r98-training-v1', 'source': plan['source'],
        'observer_plan_sha256': sha(work / 'observer-plan.json'), 'staging_sha256': sha(work / 'staging.json'),
        'role': role, 'trial': mode == 'trial', 'mode': mode, 'observation_enabled': observe,
        'focal_beta': 2, 'runtime': current, 'cpu_preflight_sha256': inherited.verify_cpu_gates(root, work, plan),
        'cpu_passivity_sha256': sha(work / 'cpu-passivity.json') if mode != 'guard' else None,
        'epochs': [], 'batches': 0, 'images': 0, 'steps': 0, 'optimizer_batch_indices': [],
        'optimizer_trace': [], 'updated': False, 'status': 'starting', 'losses': [],
        'network_head_calls': [], 'model_invocations': [],
        'existing_graph_jacobian_calls': 0, 'classifier_scale_forwards': 0}
    phase, instances = ['setup'], []
    def global_head(module, args):
        if type(module).__name__ == 'PoseModel':
            value = args[0]['img'] if isinstance(args[0], dict) else args[0]
            progress['model_invocations'].append({'phase': phase[0], 'training': bool(module.training),
                'shape': list(value.shape), 'input_is_batch_dictionary': isinstance(args[0], dict)})
        if type(module).__name__ == 'Pose26':
            progress['network_head_calls'].append({'phase': phase[0], 'training': bool(module.training),
                'feature_shapes': [list(x.shape) for x in args[0]]})
    global_handle = torch.nn.modules.module.register_module_forward_pre_hook(global_head)
    def record():
        save(out / 'progress.json', progress)
    def diagnostic_counts():
        if instances and instances[-1].observer:
            instance = instances[-1]
            progress['optimizer_observer'] = instance.observer.summary()
            if instance.tap:
                progress['existing_graph_jacobian_calls'] = instance.tap.jacobian_calls
                progress['existing_graph_jacobian_completions'] = instance.tap.jacobian_completions
                progress['classifier_scale_forwards'] = instance.tap.classifier_scale_forwards
                progress['classifier_scale_completions'] = instance.tap.classifier_scale_completions
    class StopPrefix(Exception):
        pass
    class Trainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp, 'Single device required')
            self.observer, self.tap, self.last_boundary = None, None, -1
            instances.append(self)
            for event, callback in (('on_train_epoch_start', self.start), ('on_train_batch_end', self.batch_done),
                                    ('on_train_epoch_end', self.epoch_done), ('on_model_save', self.saved)):
                self.add_callback(event, callback)
        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            need(self.batch_size == 4 and len(self.train_loader) == 36 and self.args.rect is True, 'Native batch/rect contract changed, including OOM retry')
            progress['actual_loader'] = {split: inherited.verify_loader(folder, plan, role, split, loader.dataset)
                                        for split, loader in (('train', self.train_loader), ('val', self.test_loader))}
            if mode != 'guard':
                inherited.check_training_settings(dict(vars(self.args)), inherited.RECIPE, model=initializer,
                    data=folder / 'data.yaml', device='0', project=out)
            else:
                expected = inherited.get_recipe(inherited.RECIPE)
                for key, value in expected.items():
                    need(getattr(self.args, key) == (320 if key == 'imgsz' else value), 'CPU guard recipe override beyond imgsz/device: ' + key)
            progress['settings'] = dict(vars(self.args))
            progress['initial_state_sha256'] = tree_hash(self.model.state_dict())
            record()
        def start(self, trainer):
            self.seen, self.nb = Counter(), 0
            controller.start_epoch(self.model, self.ema.ema, self.epoch + 1)
            if observe and self.observer is None:
                self.observer = NativeOptimizerObserver(self, capture_updates=CAPTURES, classifier_prefix=CLASSIFIER, sink=self.capture)
                self.observer.install()
                self.tap = ClassifierTap(self, self.observer)
        def preprocess_batch(self, batch):
            phase[0] = 'train'
            result = super().preprocess_batch(batch)
            self.ids = [Path(p).stem for p in result['im_file']]
            controller.prepare_batch(result, self.epoch + 1)
            if self.observer:
                c = self.model.criterion
                self.observer.record_batch({'batch_id': f'{role}/{progress["batches"]:04d}',
                    'global_batch_index': progress['batches'], 'epoch': self.epoch + 1,
                    'image_ids': self.ids, 'image_tensor_shape': list(result['img'].shape),
                    'consumed_tensor_sha256': controller.pending['consumed_tensor_sha256'],
                    'branch_schedule': {'updates': int(c.updates), 'one2many': float(c.o2m), 'one2one': float(c.o2o)}})
                will_step = progress['batches'] - self.last_boundary >= self.accumulate
                self.tap.begin(result, will_step and self.observer.will_capture_next_update)
            return result
        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite loss')
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients), 'Nonfinite or missing gradient')
            parameter = next((p for group in self.optimizer.param_groups if group['lr'] > 0
                              for p in group['params'] if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
            need(parameter is not None, 'No active positive-LR gradient')
            before = parameter.detach().clone()
            norm = float(torch.stack([g.detach().float().norm(2) for g in gradients]).norm(2))
            progress['optimizer_trace'].append({'batch_index': progress['batches'], 'epoch': self.epoch + 1,
                'accumulate': int(self.accumulate), 'gradient_norm_before_native_clip': norm,
                'native_clip_max_norm': 10., 'prospective_clip_factor': min(1., 10. / (norm + 1e-6)),
                'learning_rates': [float(g['lr']) for g in self.optimizer.param_groups]})
            super().optimizer_step()
            need(bool(torch.isfinite(parameter).all()), 'Nonfinite parameter')
            progress['updated'] |= bool(torch.any(before != parameter.detach()))
            progress['steps'] += 1
            self.last_boundary = progress['batches']
            progress['optimizer_batch_indices'].append(progress['batches'])
        def capture(self, item, tensors):
            self.tap.finish(item, tensors)
            folder = out / 'observer' / f'update-{item["native_boundary_index"]:03d}'
            if item['capture_selected']:
                folder.mkdir(parents=True)
                np.savez_compressed(folder / 'raw.npz', **{name: t.numpy() for name, t in tensors.items()})
                item['raw_npz_sha256'] = sha(folder / 'raw.npz')
                item['raw_npz_bytes'] = (folder / 'raw.npz').stat().st_size
                put(folder / 'record.json', encoded(item))
            save(out / 'observer/ledger.json', self.observer.records)
        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite completed batch')
            controller.finish_batch(self.ids, self.epoch + 1)
            self.seen.update(self.ids)
            self.nb += 1
            progress['losses'].append(float(self.loss.detach()))
            progress['batches'] += 1
            progress['images'] += len(self.ids)
            phase[0] = 'between_batches_or_native_validation'
            record()
            if short and progress['batches'] == 6:
                need(progress['steps'] == 5 and progress['optimizer_batch_indices'] == [0, 1, 2, 3, 5], 'Short native update budget changed')
                progress['final_live_state'] = live_state(self)
                raise StopPrefix()
        def epoch_done(self, trainer):
            controller.finish_epoch(self.epoch + 1)
            need(self.nb == 36 and self.seen == Counter(ids), 'Full native image exposure changed')
        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress['epochs']) + 1, 'Noncontiguous save')
            progress['epochs'].append(self.epoch + 1)
            record()
    SETTINGS.update({key: False for key in ('sync', 'clearml', 'comet', 'dvc', 'mlflow', 'raytune', 'tensorboard', 'wandb')})
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    recipe = inherited.get_recipe(inherited.RECIPE)
    if mode == 'guard':
        recipe['imgsz'] = 320
    try:
        model = YOLO(str(initializer))
        inherited.check_loaded_pose_model(model)
        model.train(trainer=Trainer, **recipe, data=str(folder / 'data.yaml'), device=device, workers=0,
            plots=False, verbose=False, project=str(out), name='fit', exist_ok=False)
        need(not short, 'Short run did not stop at the declared boundary')
        budget = plan['budgets'][role]
        need(progress['epochs'] == list(range(1, 31)) and progress['updated'] and
             all(progress[key] == budget[key] for key in ('batches', 'images', 'steps', 'optimizer_batch_indices')), 'Measured production budget differs')
        progress['artifacts'] = {name: sha(out / name) for name in ('fit/weights/last.pt', 'fit/results.csv')}
        progress['status'] = 'complete'
    except StopPrefix:
        progress['status'] = 'guard-complete' if mode == 'guard' else 'trial-complete'
    except BaseException as error:
        progress['status'], progress['error'] = 'failed', str(error)
        diagnostic_counts()
        record()
        raise
    finally:
        for instance in instances:
            if instance.tap:
                instance.tap.close()
            if instance.observer:
                instance.observer.close()
        global_handle.remove()
    trainer = instances[-1]
    progress['one2one_background_controller'] = controller.state()
    if observe:
        diagnostic_counts()
        from verify_optimizer_observer_r98 import audit_directory
        # Independent arithmetic must pass before accepting a completed arm.
        receipt = audit_directory(out / 'observer')
        put(out / 'observer/verification.json', encoded(receipt))
        if receipt['status'] != 'passed':
            progress['status'] = 'failed'
            progress['error'] = 'Independent optimizer arithmetic failed: ' + str(receipt['failures'])
            record()
            raise RuntimeError(progress['error'])
    progress['observer_artifacts'] = {p.relative_to(out).as_posix(): sha(p) for p in sorted((out / 'observer').rglob('*')) if p.is_file()} if observe else {}
    record()
    put(out / 'receipt.json', encoded(progress))
    if mode == 'full':
        inherited.verify_arm(work, role, plan, current)
    verify_run(root, work, archive, name)
    print(name, progress['status'], 'batches', progress['batches'], 'native updates', progress['steps'], flush=True)
    return progress


def verify_run(root, work, archive, name, current_runtime=None):
    plan = verify_stage(root, work, archive)
    out = work / name
    receipt = read(out / 'receipt.json')
    need(receipt == read(out / 'progress.json') and receipt['source'] == plan['source'] and
         receipt['observer_plan_sha256'] == sha(work / 'observer-plan.json') and
         receipt['staging_sha256'] == sha(work / 'staging.json'), 'Run identity differs')
    if current_runtime is not None:
        need(receipt['runtime'] == current_runtime, 'Completed run and current runtime differ')
    if receipt['mode'] != 'guard':
        need(receipt['cpu_passivity_sha256'] == sha(work / 'cpu-passivity.json'), 'CPU passivity gate changed')
    full = receipt['mode'] == 'full'
    if full:
        inherited.verify_arm(work, receipt['role'], plan)
    else:
        need(receipt['status'] == ('guard-complete' if receipt['mode'] == 'guard' else 'trial-complete') and
             receipt['batches'] == 6 and receipt['steps'] == 5 and receipt['images'] == 24 and
             receipt['optimizer_batch_indices'] == [0, 1, 2, 3, 5], 'Disposable prefix differs')
    if receipt['observation_enabled']:
        obs = receipt['optimizer_observer']
        need(obs['completed_native_boundaries'] == receipt['steps'] and not obs['failures'] and
             obs['unscoped_optimizer_invocations'] == 0 and
             obs['selected_capture_indices'] == (list(CAPTURES) if full else [5]), 'Observer boundary inventory differs')
        pending = obs['pending_unstepped_batches']
        need([b['global_batch_index'] for b in pending] == (list(range(1071, 1080)) if full else []), 'Native accumulation tail changed')
        expected_files = {p.relative_to(out).as_posix() for p in (out / 'observer').rglob('*') if p.is_file()}
        need(expected_files == set(receipt['observer_artifacts']), 'Observer file inventory changed')
        for relative, expected in receipt['observer_artifacts'].items():
            checked(out / relative, expected)
        ledger = read(out / 'observer/ledger.json')
        need(len(ledger) == receipt['steps'] and [r['contributing_batches'][-1]['global_batch_index'] for r in ledger] == receipt['optimizer_batch_indices'], 'Observer/trainer boundaries disagree')
        need(sum(r['contributing_batch_count'] for r in ledger) + len(pending) == receipt['batches'], 'Accumulated batch accounting differs')
        captures = [r for r in ledger if r['capture_selected']]
        need([r['contributing_batches'][-1]['global_batch_index'] for r in captures] == ([5, 430, 1070] if full else [5]),
             'Prespecified capture timing differs')
    return receipt


def cpu_guard(root, work, archive, source, script_sha):
    if (work / 'cpu-passivity.json').exists():
        return verify_cpu_passivity(root, work, archive)
    for role in ROLES:
        for enabled in (False, True):
            name = 'cpu-guard/' + role + ('-on' if enabled else '-off')
            if (work / name / 'receipt.json').exists():
                verify_run(root, work, archive, name)
                continue
            command = [sys.executable, '-B', str(Path(__file__).resolve()), 'train', '--mode', 'guard',
                '--role', role, '--source', source, '--script-sha', script_sha, '--root', str(root),
                '--work', str(work), '--archive', str(archive)]
            if not enabled:
                command.append('--observer-off')
            log = work / (name.replace('/', '-') + '.log')
            with log.open('w') as output:
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
            print('CPU passivity prefix completed:', name, flush=True)
    receipt = verify_cpu_passivity(root, work, archive, allow_create=True)
    put(work / 'cpu-passivity.json', encoded(receipt))
    return receipt


def verify_cpu_passivity(root, work, archive, allow_create=False):
    pairs, calls = {}, []
    for role in ROLES:
        off, on = [verify_run(root, work, archive, 'cpu-guard/' + role + suffix) for suffix in ('-off', '-on')]
        for key in ('runtime', 'initial_state_sha256', 'losses', 'optimizer_trace', 'final_live_state',
                    'network_head_calls', 'model_invocations', 'one2one_background_controller'):
            need(off[key] == on[key], 'Observer changed same-runtime native prefix: ' + role + '/' + key)
        need(on['classifier_scale_forwards'] == 3 and on['existing_graph_jacobian_calls'] <= 3,
             'CPU probe count differs')
        pairs[role] = {'bitwise_state_and_loss_passivity': True, 'state': on['final_live_state'],
            'off_receipt_sha256': sha(work / 'cpu-guard' / (role + '-off') / 'receipt.json'),
            'on_receipt_sha256': sha(work / 'cpu-guard' / (role + '-on') / 'receipt.json'),
            'selected_logit_autograd_calls': on['existing_graph_jacobian_calls'], 'classifier_scale_forwards': 3}
        calls.extend(off['network_head_calls'] + on['network_head_calls'])
    result = {'schema': 'optimizer-observer-r98-passivity-v1', 'status': 'passed',
        'observer_plan_sha256': sha(work / 'observer-plan.json'), 'pairs': pairs,
        'native_training_batches': 24, 'native_optimizer_updates': 20,
        'observed_network_head_calls': len(calls), 'head_calls_by_phase': dict(Counter(c['phase'] for c in calls)),
        'existing_graph_jacobian_calls': sum(p['selected_logit_autograd_calls'] for p in pairs.values()),
        'classifier_scale_forwards': 6, 'inherited_loss_guard_reexecuted': False,
        'scope': protocol()['cpu_passivity']['scope']}
    need(result['head_calls_by_phase'].get('train') == 24, 'Unexpected training forward count')
    if not allow_create:
        need(read(work / 'cpu-passivity.json') == result, 'CPU passivity receipt changed')
    return result


def train_pair(root, work, archive, backup, source, script_sha):
    from package_optimizer_observer_r98 import save_completed_backup, restore_completed_backup
    verify_cpu_passivity(root, work, archive)
    plan = verify_stage(root, work, archive)
    current = runtime('0')
    for name, role, mode in (('resource-trial', 'candidate', 'trial'), ('reference', 'reference', 'full'), ('candidate', 'candidate', 'full')):
        verifier = lambda work_root, run_name: verify_run(root, work_root, archive, run_name, current)
        restore_completed_backup(work, backup, name, source, sha(work / 'observer-plan.json'), verifier)
        if not (work / name / 'receipt.json').exists():
            command = [sys.executable, '-B', str(Path(__file__).resolve()), 'train', '--mode', mode, '--role', role,
                '--source', source, '--script-sha', script_sha, '--root', str(root), '--work', str(work), '--archive', str(archive)]
            with (work / (name + '.log')).open('w') as output:
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
        verifier(work, name)
        save_completed_backup(work, backup, name, source, sha(work / 'observer-plan.json'), verifier)
    inherited.verify_pair(work, plan, current)
    ledgers = [read(work / role / 'observer/ledger.json') for role in ROLES]
    need([[r['finite_probe']['preselected_targets'] for r in ledger if r['capture_selected']] for ledger in ledgers][0]
         == [[r['finite_probe']['preselected_targets'] for r in ledger if r['capture_selected']] for ledger in ledgers][1],
         'Annotation-only paired target selection differs')


def package(root, work, archive):
    from package_optimizer_observer_r98 import package_return
    inherited.verify_evaluation(root, work, archive)
    verify_cpu_passivity(root, work, archive)
    for name in ('resource-trial', *ROLES):
        verify_run(root, work, archive, name)
    plan = read(work / 'staging.json')
    files = {}
    for relative in ('staging.json', 'observer-plan.json', 'cpu-loader-preflight.json', 'loss-guard.json',
                     'loss-guard-provenance.json', 'cpu-passivity.json'):
        files[relative] = (work / relative).read_bytes()
    for sub in ('cpu-guard', 'resource-trial', *ROLES, 'evaluation'):
        for path in sorted((work / sub).rglob('*')):
            if path.is_file() and path.suffix not in ('.pt',):
                files[path.relative_to(work).as_posix()] = path.read_bytes()
    for path in sorted(work.glob('*.log')):
        files['logs/' + path.name] = path.read_bytes()
    for name, expected in read(work / 'observer-plan.json')['source_files_sha256'].items():
        files['source/' + name] = checked(root / name, expected).read_bytes()
    for role, entries in plan['roles'].items():
        for row in entries:
            files['datasets/' + role + '/' + row['label']] = checked(work / 'datasets' / role / row['label'], row['label_sha256']).read_bytes()
    for name, expected in plan['provenance_sha256'].items():
        files['inputs/' + name] = checked(work / 'inputs' / name, expected).read_bytes()
    files['inputs/source-manifest.json'] = (root / 'data/manifest.json').read_bytes()
    for name, item in plan['references'].items():
        files['references/' + name + '/manifest.json'] = checked(root / item['manifest_path'], item['manifest_sha256']).read_bytes()
        for identity, row in item['labels'].items():
            files['references/' + name + '/labels/' + identity + '.txt'] = checked(root / row['path'], row['sha256']).read_bytes()
    for path in (PROTOCOL_PATH, inherited.PROTOCOL_PATH, inherited.PROTECTION_PATH):
        files['protocols/' + path] = (root / path).read_bytes()
    files['README.txt'] = ('Fresh instrumented repeat of the fixed QFL/background pair. No new loss treatment.\n'
        'Raw optimizer captures are classifier-only, fixed-feature observations. They are not historical R95 updates.\n'
        'CPU passivity and the GPU resource trial are separate disposable runs. Read observer records and verification receipts.\n'
        'Final native EMA endpoint evaluation remains development-only. No automatic promotion.\n').encode()
    return package_return(work, files, {role: work / role / 'fit/weights/last.pt' for role in ROLES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'cpu-guard', 'train-pair', 'train', 'evaluate', 'package', 'verify'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--script-sha', required=True)
    parser.add_argument('--backup', type=Path)
    parser.add_argument('--role', choices=ROLES, default='candidate')
    parser.add_argument('--mode', choices=('full', 'trial', 'guard'), default='full')
    parser.add_argument('--observer-off', action='store_true')
    args = parser.parse_args()
    root, work, archive = args.root.resolve(), args.work.resolve(), args.archive.resolve()
    source_check(root, args.source, args.script_sha)
    need(root != work and not work.is_relative_to(root) and not root.is_relative_to(work), 'Source and work must be separate')
    need(not args.observer_off or (args.command == 'train' and args.mode == 'guard'), 'Observer-off is only a disposable CPU control')
    if args.command == 'prepare':
        need(args.inputs is not None, 'Verified input directory required')
        prepare(root, work, archive, args.inputs.resolve())
    elif args.command == 'cpu-guard':
        print(json.dumps(cpu_guard(root, work, archive, args.source, args.script_sha), indent=2))
    elif args.command == 'train':
        if args.mode != 'guard':
            verify_cpu_passivity(root, work, archive)
        if args.mode == 'full':
            verify_run(root, work, archive, 'resource-trial', runtime('0'))
        train(root, work, archive, args.role, mode=args.mode, observe=not args.observer_off)
    elif args.command == 'train-pair':
        train_pair(root, work, archive, args.backup.resolve() if args.backup else None, args.source, args.script_sha)
    elif args.command == 'evaluate':
        verify_cpu_passivity(root, work, archive)
        for name in ('resource-trial', *ROLES):
            verify_run(root, work, archive, name)
        inherited.evaluate(root, work, archive)
    elif args.command == 'package':
        print(json.dumps(package(root, work, archive), indent=2))
    else:
        verify_stage(root, work, archive)


if __name__ == '__main__':
    main()
