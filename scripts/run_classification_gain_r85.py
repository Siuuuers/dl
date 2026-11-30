#!/usr/bin/env python3
"""Paired native classification-gain study; frozen R76 data/evaluation helpers."""
import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PREFIX_BASE = 'baomai-classification-gain-r85'
PREFIX = PREFIX_BASE + '-seed46'
PROTOCOL_PATH = 'docs/thesis/evidence/classification-gain-r85/protocol.json'
ARMS = ('cls_0p5', 'cls_1p0')
GAINS = dict(zip(ARMS, (.5, 1.)))
SEEDS, ACTIVE_SEED = (46, 47), 46
FROZEN_SOURCE_SHA256 = {
    'scripts/run_branch_schedule_r76.py': '42d069c48407fe42d46fd65e8d6f95c0a04f334bc23b871fc42bcb397fa0eef8',
    'scripts/branch_schedule_r76.py': '537368c48a9398069f36e13812ac15414e85883409cd727ba63be133ef69ab3b',
    'scripts/run_training_label_comparison_r61.py': '0dc8d5dfdd344f590f88d17ea7ced76f3fc018026fae221a4df6e25d7c807a9c',
    'scripts/pose_checkpoint.py': 'c1311307fd49b37e60f2939c9b084bc36690c1d13b6b31b9e4c51ea9353562d4',
    'scripts/check_partial_classification_r51.py': 'ba30d5033db325fe71a118f6851a7a4cda3c101e5aa5b91dcd046ffd46e9ab5a',
    'scripts/build_branch_schedule_r76_notebook.py': '73c6029b339489d97bdb42851ffad3c5ef5c8ad1fdc9371050682868276ec0fc',
}


def load_private(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ENGINE = load_private('_r85_frozen_r76_driver', ROOT / 'scripts/run_branch_schedule_r76.py')
from pose_checkpoint import (INCREMENTAL_RECIPE_ID, INCREMENTAL_CONFIRMATION_RECIPE_ID,
                             PINNED_TRAINER_DEFAULTS, ULTRALYTICS_VERSION, get_recipe, recipe_identity)
from branch_schedule_r76 import expected as native_expected, make_criterion as native_criterion

need, sha, read, frozen, checked, digest = ENGINE.need, ENGINE.sha, ENGINE.read, ENGINE.frozen, ENGINE.checked, ENGINE.digest
save, prior = ENGINE.save, ENGINE.prior
INITIAL_SHA, ARCHIVE_SHA, PLAN_SHA, ROWS_SHA = ENGINE.INITIAL_SHA, ENGINE.ARCHIVE_SHA, ENGINE.PLAN_SHA, ENGINE.ROWS_SHA
R73, R73_SHA = ENGINE.R73, ENGINE.R73_SHA
_base_plan, _base_encoded = ENGINE.plan_from_inputs, ENGINE.encoded
RECIPE_IDS = {46: INCREMENTAL_RECIPE_ID, 47: INCREMENTAL_CONFIRMATION_RECIPE_ID}


def set_seed(seed):
    global ACTIVE_SEED, PREFIX
    need(type(seed) is int and seed in SEEDS, 'Only the two predeclared training seeds are supported')
    ACTIVE_SEED = seed
    PREFIX = PREFIX_BASE + '-seed' + str(seed)
    ENGINE.PREFIX = PREFIX


def recipe(seed, arm):
    need(seed in SEEDS and arm in ARMS, 'Unknown seed or classification-gain arm')
    return {**get_recipe(RECIPE_IDS[seed]), 'cls': GAINS[arm]}


def recipe_descriptor(seed, arm):
    payload = {'ultralytics_version': ULTRALYTICS_VERSION, 'recipe': recipe(seed, arm),
               'resolved_defaults': PINNED_TRAINER_DEFAULTS}
    return {'recipe_id': f'native-classification-gain-r85-seed{seed}-{arm}',
            'recipe_sha256': digest(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())}


def check_settings(settings, seed, arm, *, model, data, project):
    """Complete local recipe validation; the frozen legacy validator is unchanged."""
    expected = {**PINNED_TRAINER_DEFAULTS, **recipe(seed, arm), 'model': str(model), 'data': str(data),
                'device': '0', 'project': str(project), 'save_dir': str(Path(project) / 'fit')}
    need(set(settings) == set(expected), 'Resolved training setting inventory differs')
    for key, value in expected.items():
        need(json.dumps(settings[key], sort_keys=True, allow_nan=False) == json.dumps(value, sort_keys=True, allow_nan=False),
             'Training setting differs: ' + key)


def protocol():
    return {'schema': 'classification-gain-r85-protocol-v1', 'status': 'prepared-not-trained',
        'hypothesis': 'Increasing native classification gain relative to geometry may strengthen useful upward and downward score corrections while retaining native foreground/background weighting. Recognition benefit is unestablished.',
        'only_treatment': 'Native train argument cls:0.5 versus1.0, applied to all foreground/background classification terms in both native branches.',
        'arms': GAINS, 'predeclared_seeds': list(SEEDS),
        'recipes': {str(s): {a: {'identity': recipe_descriptor(s, a), 'settings': recipe(s, a)} for a in ARMS} for s in SEEDS},
        'native_branch_schedule': [native_expected('native_decay', e) for e in range(1, 31)],
        'training_scope': 'Exact PR158 reviewed cohort:137 training photographs,3784 fronts,13 empty photographs; supplied664 validation labels.',
        'initializer_sha256': INITIAL_SHA, 'PR158_archive_sha256': ARCHIVE_SHA,
        'PR158_plan_sha256': PLAN_SHA, 'reviewed_rows_sha256': ROWS_SHA,
        'budget_per_arm': prior.training_budget(137),
        'evaluation': {**prior.PROTOCOL, 'primary_reference': 'r73', 'sensitivity_references': ['supplied664', 'frozen666', 'r50']},
        'checkpoint_selection': 'Final epoch30 only, with both arms trained afresh within each seed.',
        'inference': 'Existing ordinary one2many path with native NMS/postclip suppression; original and established two-view outputs.',
        'annotation_assignment_geometry_losses_changed': False, 'new_bce_or_focal_loss': False,
        'score_or_threshold_search': False, 'automatic_promotion': False, 'development_only': True,
        'interpretation': 'A paired native gain ablation, not a new loss or a guaranteed duplicate/miss remedy. Global gain preserves foreground/background balance and amplifies both correct and incorrect directions. Shared-feature updates can change future boxes, corners and assignments. Two seeds on reused development images do not establish generalization.'}


def plan_from_inputs(root, cache):
    result = _base_plan(root, cache)
    result.update({'schema': 'classification-gain-r85-plan-v1', 'training_seed': ACTIVE_SEED,
        'archived_input_recipe': result['recipe'], 'recipe': recipe_identity(RECIPE_IDS[ACTIVE_SEED]),
        'recipe_settings': recipe(ACTIVE_SEED, ARMS[0]),
        'arm_recipes': {a: {'identity': recipe_descriptor(ACTIVE_SEED, a), 'settings': recipe(ACTIVE_SEED, a)} for a in ARMS}})
    return result


def encoded(value):
    if isinstance(value, dict) and value.get('schema') == 'branch-schedule-r76-result-v1':
        value = {**value, 'schema': 'classification-gain-r85-result-v1', 'training_seed': ACTIVE_SEED,
                 'treatment': GAINS, 'reused_evaluation_producer': 'branch-schedule-r76'}
    return _base_encoded(value)


def check_frozen_sources(root):
    for relative, expected in FROZEN_SOURCE_SHA256.items():
        checked(root / relative, expected)


def source_files(root):
    pending = {Path(__file__).name, 'check_classification_gain_r85.py', 'build_classification_gain_r85_notebook.py',
               'run_branch_schedule_r76.py', *[Path(p).name for p in FROZEN_SOURCE_SHA256]}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file(), 'Missing source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                candidate = module.split('.')[0] + '.py'
                if (root / 'scripts' / candidate).is_file():
                    pending.add(candidate)
    return {'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)}


def source_identity(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch('[0-9a-f]{40}', commit or '') and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Complete source pin required')
    need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == commit, 'Wrong source commit')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(), 'Changed source preserved; use fresh pinned checkout')
    checked(Path(__file__), driver_sha)
    check_frozen_sources(root)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    files = source_files(root)
    for path in (root / PROTOCOL_PATH, root / R73 / 'manifest.json', *sorted((root / R73 / 'labels').glob('*.txt'))):
        files[str(path.relative_to(root))] = sha(path)
    return {'experiment': 'classification-gain-r85', 'commit': commit, 'driver_sha256': driver_sha,
            'training_seed': ACTIVE_SEED, 'files_sha256': files}


def expected(arm, epoch):
    return {**native_expected('native_decay', epoch), 'classification_gain': GAINS[arm]}


def observe(criterion, arm, epoch):
    value = {'updates': criterion.updates, 'one2many': criterion.o2m, 'one2one': criterion.o2o,
             'final_o2m': criterion.final_o2m, 'classification_gain': float(criterion.one2many.hyp.cls)}
    need(value == expected(arm, epoch) and criterion.one2one.hyp.cls == GAINS[arm]
         and criterion.total == 1. and criterion.o2m_copy == .8, 'Consumed native loss configuration differs')
    return value


def make_criterion(model, arm):
    need(float(model.args.cls) == GAINS[arm], 'Native model args do not declare the treatment')
    criterion = native_criterion(model, 'native_decay')
    observe(criterion, arm, 1)
    return criterion


def validate_guard(root, work):
    guard = read(work / 'cpu-guard.json')
    need(guard.get('schema') == 'classification-gain-r85-cpu-guard-v1' and guard.get('status') == 'passed'
         and guard.get('optimizer_updates') == 0 and guard.get('training_seed') == ACTIVE_SEED, 'R85 CPU guard required')
    need(guard['plan_sha256'] == sha(work / 'plan.json') and guard['source_sha256_file'] == sha(work / 'source.json'), 'Guard source/plan differs')
    for key in ('native_control_bitwise_equal', 'classification_loss_and_logit_gradients_exactly_doubled',
                'assignments_and_nonclassification_terms_bitwise_equal', 'native_decay_identical_both_arms', 'model_state_restored'):
        need(guard.get(key) is True, 'Missing CPU treatment check: ' + key)
    need(guard['source_sha256'] == source_files(root), 'Guard implementation sources differ')
    return guard


def verify_loader(directory, plan, arm, split, dataset):
    import numpy as np
    from ultralytics.data.utils import img2label_paths
    entries = {r['image']: r for r in plan['roles'][arm] if r['split'] == split}
    cached = dataset.labels
    objects = sum(len(x['cls']) for x in cached)
    known = sum(int((x['keypoints'][:, :, 2] == 2).sum()) for x in cached)
    counts = dict(images=len(dataset), objects=objects, known_corners=known,
                  unavailable_corners=2*objects-known, empty_images=sum(not len(x['cls']) for x in cached))
    need(counts == plan['counts'][arm][split] and len(cached) == len(dataset.im_files), 'Loader counts differ')
    seen = set()
    for image, label, loaded in zip(dataset.im_files, img2label_paths(dataset.im_files), cached):
        key = Path(image).resolve().relative_to(directory).as_posix()
        row = entries[key]
        need(Path(label).resolve() == directory/row['label'], 'Loader label path differs')
        checked(image, row['image_sha256'])
        values = np.array([[float(t) for t in line.split()] for line in checked(label, row['label_sha256']).read_text().splitlines() if line.strip()], dtype=np.float32).reshape(-1, 11)
        actual = np.concatenate((loaded['cls'], loaded['bboxes'], loaded['keypoints'].reshape(-1, 6)), axis=1)
        need(loaded.get('normalized') is True and loaded.get('bbox_format') == 'xywh'
             and actual.shape == values.shape and bool(np.allclose(actual, values, rtol=0, atol=1e-7)), 'Cached coordinates differ')
        seen.add(key)
    need(seen == set(entries), 'Loader membership differs')
    return counts


def verify_arm(work, arm, plan, runtime=None, trial=False):
    out = work / ('resource-trial' if trial else arm)
    receipt = read(out / 'receipt.json')
    need(receipt['role'] == arm and receipt['trial'] == trial and receipt['training_seed'] == ACTIVE_SEED
         and receipt['classification_gain'] == GAINS[arm] and receipt['plan_sha256'] == sha(work / 'plan.json')
         and receipt['source_sha256'] == sha(work / 'source.json'), 'Training receipt identity differs')
    need(receipt['status'] == ('trial-complete' if trial else 'complete') and receipt['updated'], 'Training incomplete')
    if runtime is not None:
        need(receipt['runtime'] == runtime, 'Paired runtimes differ')
    check_settings(receipt['settings'], ACTIVE_SEED, arm, model=work / 'initializer/cassette_lower_epoch173.pt',
                   data=work / 'datasets' / arm / 'data.yaml', project=out)
    config = receipt['consumed_loss_configuration']
    need(len(config) == receipt['batches'] and all(r['configuration'] == expected(arm, r['epoch']) for r in config), 'Consumed loss configuration differs')
    if trial:
        need(receipt['batches'] == receipt['steps'] == 4 and receipt['optimizer_batch_indices'] == [0, 1, 2, 3], 'Trial budget differs')
    else:
        budget = plan['budget_per_arm']
        need(receipt['epochs'] == list(range(1, 31)) and all(receipt[k] == budget[k] for k in ('batches', 'images', 'steps', 'optimizer_batch_indices')), 'Completed budget differs')
        need(set(receipt['artifacts']) == {'fit/weights/last.pt', 'fit/results.csv'}, 'Checkpoint selection differs')
        for name, identity in receipt['artifacts'].items():
            checked(out / name, identity)
        for key in ('epoch_sample_order_sha256', 'epoch_consumed_tensor_sha256'):
            need(len(receipt[key]) == 30, 'Missing consumed-data records')
        if arm == ARMS[1]:
            control = verify_arm(work, ARMS[0], plan, runtime)
            for key in ('initial_state_sha256', 'epoch_sample_order_sha256', 'epoch_consumed_tensor_sha256'):
                need(receipt[key] == control[key], 'Paired initial state or consumed augmented inputs differ: ' + key)
    return receipt


def train(root, work, arm, trial=False):
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.utils import SETTINGS
    from pose_checkpoint import check_loaded_pose_model
    from rebuild_additional_front_pilot_r45 import runtime as native_runtime
    plan, runtime = verify_stage(root, work), native_runtime()
    validate_guard(root, work)
    need(arm in ARMS and (not trial or arm == ARMS[1]), 'Unknown training role')
    directory, out = work / 'datasets' / arm, work / ('resource-trial' if trial else arm)
    budget = plan['budget_per_arm']
    if (out / 'receipt.json').exists():
        return verify_arm(work, arm, plan, runtime, trial)
    if not trial:
        verify_arm(work, ARMS[1], plan, runtime, trial=True)
        if arm == ARMS[1]:
            verify_arm(work, ARMS[0], plan, runtime)
    need(not out.exists(), 'Incomplete run preserved; choose a fresh work directory: ' + str(out))
    out.mkdir(parents=True)
    initializer = checked(work / 'initializer/cassette_lower_epoch173.pt', INITIAL_SHA)
    progress = dict(role=arm, trial=trial, training_seed=ACTIVE_SEED, classification_gain=GAINS[arm], runtime=runtime,
        plan_sha256=sha(work/'plan.json'), source_sha256=sha(work/'source.json'), status='starting', epochs=[],
        batches=0, images=0, steps=0, optimizer_batch_indices=[], epoch_sample_order_sha256=[],
        epoch_consumed_tensor_sha256=[], consumed_loss_configuration=[], updated=False)
    def record():
        save(out / 'progress.json', progress)
    class TrialDone(Exception):
        pass
    class Trainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp, 'Use one explicit GPU')
            for event, callback in (('on_train_epoch_start', self.start), ('on_train_batch_end', self.batch_done),
                                    ('on_train_epoch_end', self.epoch_done), ('on_model_save', self.saved)):
                self.add_callback(event, callback)
        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            need(self.batch_size == budget['batch'] and len(self.train_loader) == budget['batches_per_epoch'], 'Batch count differs')
            for split, loader in (('train', self.train_loader), ('val', self.test_loader)):
                verify_loader(directory, plan, arm, split, loader.dataset)
            check_settings(dict(vars(self.args)), ACTIVE_SEED, arm, model=initializer, data=directory/'data.yaml', project=out)
            progress['settings'] = dict(vars(self.args))
            h = hashlib.sha256()
            for name, tensor in sorted(self.model.state_dict().items()):
                value = tensor.detach().cpu().contiguous()
                h.update(name.encode()+str(value.dtype).encode()+str(tuple(value.shape)).encode()+value.numpy().tobytes())
            progress['initial_state_sha256'] = h.hexdigest()
            record()
        def start(self, trainer):
            self.seen, self.sample_order, self.nb, self.consumed_tensors = Counter(), [], 0, []
            if not hasattr(self, '_native_criterion'):
                need(self.model is not self.ema.ema, 'Initialize native criterion after separate EMA creation')
                self._native_criterion = make_criterion(self.model, arm)
                self.model.criterion = self._native_criterion
            need(self.model.criterion is self._native_criterion and getattr(self.ema.ema, 'criterion', None) is not self._native_criterion, 'Criterion routing differs')
            observe(self._native_criterion, arm, self.epoch+1)
        def preprocess_batch(self, batch):
            value = super().preprocess_batch(batch)
            self.ids = [Path(p).stem for p in value['im_file']]
            need(len(self.ids) == value['img'].shape[0], 'Batch image count differs')
            h = hashlib.sha256()
            for key in ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints'):
                tensor = value[key].detach().cpu().contiguous()
                h.update(key.encode()+str(tensor.dtype).encode()+str(tuple(tensor.shape)).encode()+tensor.numpy().tobytes())
            self.consumed_tensors.append(h.hexdigest())
            self.configuration = observe(self._native_criterion, arm, self.epoch+1)
            return value
        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite training loss')
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients), 'Missing or nonfinite gradients')
            parameter = next((p for group in self.optimizer.param_groups if group['lr'] > 0 for p in group['params'] if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
            need(parameter is not None, 'No nonzero gradient at positive learning rate')
            before = parameter.detach().clone()
            super().optimizer_step()
            need(bool(torch.isfinite(parameter).all()), 'Nonfinite parameter after update')
            progress['updated'] |= bool(torch.any(before != parameter.detach()))
            progress['steps'] += 1
            progress['optimizer_batch_indices'].append(progress['batches'])
        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite batch loss')
            self.seen.update(self.ids)
            self.sample_order.append(self.ids)
            progress['consumed_loss_configuration'].append(dict(epoch=self.epoch+1, batch=self.nb+1, configuration=self.configuration))
            self.nb += 1
            progress['batches'] += 1
            progress['images'] += len(self.ids)
            record()
            if trial and progress['batches'] == 4:
                need(progress['updated'] and progress['steps'] == 4, 'Trial did not update parameters')
                raise TrialDone()
        def epoch_done(self, trainer):
            need(self.nb == budget['batches_per_epoch'] and self.seen == Counter(r['id'] for r in plan['roles'][arm] if r['split'] == 'train'), 'Epoch image exposure differs')
            progress['epoch_sample_order_sha256'].append(digest(encoded(self.sample_order)))
            need(len(self.consumed_tensors) == self.nb, 'Consumed tensor inventory differs')
            progress['epoch_consumed_tensor_sha256'].append(digest(encoded(self.consumed_tensors)))
        def saved(self, trainer):
            need(self.last.is_file() and self.epoch+1 == len(progress['epochs'])+1, 'Saved epoch sequence differs')
            progress['epochs'].append(self.epoch+1)
            record()
    SETTINGS.update({n: False for n in ('sync', 'clearml', 'comet', 'dvc', 'mlflow', 'raytune', 'tensorboard', 'wandb')})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = YOLO(str(initializer))
    check_loaded_pose_model(model)
    try:
        model.train(trainer=Trainer, **recipe(ACTIVE_SEED, arm), data=str(directory/'data.yaml'), device='0', workers=0,
                    plots=False, verbose=False, project=str(out), name='fit', exist_ok=False)
        need(not trial, 'Trial did not stop at its fixed budget')
        need(progress['epochs'] == list(range(1, 31)) and progress['updated'] and all(progress[k] == budget[k] for k in ('batches', 'images', 'steps', 'optimizer_batch_indices')), 'Completed training budget differs')
        with (out/'fit/results.csv').open() as stream:
            need([int(r['epoch']) for r in csv.DictReader(stream)] == list(range(1, 31)), 'Training CSV differs')
        verify_stage(root, work)
        progress['artifacts'] = {n: sha(out/n) for n in ('fit/weights/last.pt', 'fit/results.csv')}
        progress['status'] = 'complete'
    except TrialDone:
        progress['status'] = 'trial-complete'
    except Exception as error:
        progress['status'], progress['error'] = 'failed', str(error)
        record()
        raise
    record()
    save(out/'receipt.json', progress)
    return verify_arm(work, arm, plan, runtime, trial)


def verify_result(root, work):
    plan = verify_stage(root, work)
    manifest, refs = prior.verify_package(work, prefix=PREFIX), references(root, work)
    with ZipFile(work/manifest['evidence_file']) as archive:
        result = json.loads(archive.read('summary.json'))
        need(result == read(work/'summary.json') and result['schema'] == 'classification-gain-r85-result-v1'
             and result['training_seed'] == ACTIVE_SEED and result['treatment'] == GAINS, 'Packaged summary differs')
        measurement, details = score(refs, json.loads(gzip.decompress(archive.read('native-predictions.json.gz'))))
        need(measurement == result['measurement'], 'Recognition replay differs')
        for name, value in details.items():
            need(json.loads(gzip.decompress(archive.read(name+'.json.gz'))) == value, 'Evidence replay differs: '+name)
        for arm in ARMS:
            receipt = verify_arm(work, arm, plan, result['runtime'])
            need(receipt['artifacts']['fit/weights/last.pt'] == result['model_sha256'][arm] == manifest['models'][arm]['model_sha256'], 'Checkpoint identity differs')
    frozen(work/'verification.json', encoded(dict(status='passed', models=2, references=4, outputs_per_model=2,
        training_seed=ACTIVE_SEED, all_saved_scores_replayed=True, equal_initial_state_sample_order_augmented_inputs=True,
        native_classification_gain_treatment_verified=True, archive_sha256=sha(work/(PREFIX+'-upload.zip')))))
    return result


# Isolated metadata/validation adapters. Frozen data staging, reference parsing,
# prediction scoring and packaging bodies are reused without rewriting files.
for _name in ('PREFIX', 'PROTOCOL_PATH', 'ARMS', 'protocol', 'plan_from_inputs', 'encoded',
              'source_files', 'source_identity', 'verify_arm', 'verify_result'):
    setattr(ENGINE, _name, globals()[_name])
for _name in ('prepare', 'verify_stage', 'references', 'score', 'evaluate'):
    globals()[_name] = getattr(ENGINE, _name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'trial', 'train', 'evaluate', 'verify'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--script-sha256', required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    set_seed(args.seed)
    root, work, cache = args.root.resolve(), args.work.resolve(), args.cache_dir.resolve()
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a, b in ((root, work), (root, cache), (work, cache))), 'Keep source, work and cache separate')
    source = source_identity(root, args.source_commit, args.script_sha256)
    if args.action == 'prepare':
        return prepare(root, work, cache, source)
    need(read(work/'source.json') == source, 'Saved source identity differs')
    if args.action in ('trial', 'train'):
        need(args.action == 'trial' or args.arm is not None, 'Choose a training arm')
        return train(root, work, ARMS[1] if args.action == 'trial' else args.arm, args.action == 'trial')
    return verify_result(root, work) if args.action == 'verify' or (work/'return-manifest.json').exists() else evaluate(root, work)


if __name__ == '__main__':
    main()
