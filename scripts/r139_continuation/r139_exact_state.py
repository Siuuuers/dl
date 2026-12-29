"""Exact state for the pinned R139 recipe, separate from native EMA exports."""
from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
import random
import textwrap

TRAINER_SHA = '7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def native_loop(base):
    """Two surgical changes: restore the accumulation cursor and do not zero restored grads."""
    source = Path(inspect.getsourcefile(base))
    with source.open('rb') as f:
        require(sha(f) == TRAINER_SHA, 'Unsupported native trainer source')
    body = textwrap.dedent(inspect.getsource(base._do_train))
    def replace(old, new):
        nonlocal body
        require(body.count(old) == 1, 'Pinned trainer anchor differs: ' + old)
        body = body.replace(old, new, 1)
    zero = '    self.optimizer.zero_grad()  # zero any resumed gradients to ensure stability on train start\n'
    replace('    epoch = self.start_epoch\n', '')
    replace(zero, zero + '    last_opt_step = self.restore_exact_boundary()\n    epoch = self.start_epoch\n')
    replace('if epoch > self.start_epoch or self._oom_retries >= 3 or RANK != -1:', 'if True:  # fixed budget: no OOM replay')
    replace('if self._handle_nan_recovery(epoch):', 'if self.reject_recovery(epoch):')
    ns = {}
    exec(compile(body, str(source) + ':r139-exact-resume', 'exec'), base._do_train.__globals__, ns)
    return ns['_do_train']


class RecordSampler:
    """Record the generator at entry to each native batch-sampler iteration."""
    def __init__(self, original, generator):
        self.original, self.generator, self.entry = original, generator, None

    def __len__(self):
        return len(self.original)

    def __iter__(self):
        self.entry = self.generator.get_state()
        yield from self.original


def prepare_loaders(t):
    from torch.utils.data import RandomSampler, SequentialSampler
    for loader in (t.train_loader, t.test_loader):
        sampler = loader.sampler
        require(loader.num_workers == 0 and loader.iterator is None and
                (type(sampler) in (RandomSampler, SequentialSampler) or
                 (loader is t.train_loader and type(sampler).__name__ == "R139ExposureSampler")) and loader.generator is not None,
                'Unsupported R127 loader for exact resume')
        if isinstance(sampler, RandomSampler):
            require(sampler.generator is loader.generator and not sampler.replacement,
                    'Unexpected sampler RNG or replacement')
        loader.batch_sampler.sampler = RecordSampler(loader.batch_sampler.sampler, loader.generator)


def loader_state(loader):
    entry = loader.batch_sampler.sampler.entry
    return {'iterated': loader.iterator is not None, 'entry': entry,
            'position': loader.generator.get_state()}


def restore_loader(loader, state):
    import torch
    require(loader.iterator is None, 'Unexpected early iterator')
    if state['iterated']:
        require(state['entry'] is not None, 'Missing sampler entry state')
        loader.iterator = loader._get_iterator()
        loader.generator.set_state(state['entry'])
        # Replay batch indices only, not dataset reads, augmentation or collate.
        # Keep the iterator suspended at the real boundary, including any
        # outstanding final native sampler RNG draw.
        for _ in range(len(loader)):
            next(loader.iterator._sampler_iter)
        require(torch.equal(loader.generator.get_state(), state['position']),
                'Replayed sampler boundary differs')
    else:
        require(state['entry'] is None, 'Unexpected sampler entry state')
        loader.generator.set_state(state['position'])


def aug_rngs(t):
    """Albumentations owns independent RNGs; native YOLO transforms use globals."""
    import numpy as np
    found = {}
    def visit(node, key):
        if node is None:
            return
        for field, cls in (('random_generator', np.random.Generator), ('py_random', random.Random)):
            rng = getattr(node, field, None)
            if isinstance(rng, cls):
                found[key + '.' + field] = rng
        children = getattr(node, 'transforms', ())
        if isinstance(children, (list, tuple)):
            for i, child in enumerate(children):
                visit(child, f'{key}.{i}:{type(child).__name__}')
        wrapped = getattr(node, 'transform', None)
        if wrapped is not None and hasattr(wrapped, 'transforms'):
            visit(wrapped, key + ':' + type(wrapped).__name__)
    for role, loader in (('train', t.train_loader), ('val', t.test_loader)):
        visit(loader.dataset.transforms, role)
    return found


def rng_read(t):
    import numpy as np
    import torch
    n = np.random.get_state()
    return {'py': random.getstate(), 'np': (n[0], n[1].tolist(), *n[2:]),
            'process_seed': torch.initial_seed(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if t.device.type == 'cuda' else [],
            'aug': {k: (v.getstate() if isinstance(v, random.Random) else json.dumps(v.bit_generator.state))
                    for k, v in aug_rngs(t).items()}}


def rng_write(t, r):
    import numpy as np
    import torch
    random.setstate(r['py'])
    n = r['np']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(r['torch'])
    if t.device.type == 'cuda':
        torch.cuda.set_rng_state_all(r['cuda'])

    from resume_augmentation_seed_r124 import restore_compose_rng

    # The legacy CPU state tensor stores the initial seed from capture.
    seed = r['process_seed']
    def restore_positions():
        # set_random_seed may replace generator objects; discover them now.
        aug = aug_rngs(t)
        require(aug.keys() == r['aug'].keys(), 'Augmentation RNG layout differs')
        for k, v in aug.items():
            if isinstance(v, random.Random):
                v.setstate(r['aug'][k])
            else:
                v.bit_generator.state = json.loads(r['aug'][k])

    # Fixed R121: one native Albumentations wrapper in the train transform
    # tree, none in validation. Reject an unknown or missing pipeline.
    compose = training_compose(t)
    t._r124_seed_restore = restore_compose_rng(
        compose, restore_positions, saved_process_initial_seed=seed,
        get_process_initial_seed=torch.initial_seed)


def training_compose(t):
    from ultralytics.data.augment import Albumentations

    def walk(x):
        if isinstance(x, Albumentations):
            yield x.transform
        for node in getattr(x, 'transforms', ()):
            yield from walk(node)

    train = list(walk(t.train_loader.dataset.transforms))
    val = list(walk(t.test_loader.dataset.transforms))
    require(len(train) == 1 and train[0] is not None and not val,
            'Unexpected R127 Albumentations wrapper layout')
    return train[0]


FIELDS = ('accumulate', 'best_fitness', 'fitness', 'loss_names', 'metrics')
CRITERION = ('updates', 'o2m', 'o2o')


def capture(t, last_step, *, committed_epoch):
    return {'model': t.model.state_dict(), 'ema': t.ema.ema.state_dict(), 'ema_updates': t.ema.updates,
            'grads': {k: p.grad for k, p in t.model.named_parameters() if p.grad is not None},
            'optimizer': t.optimizer.state_dict(), 'scheduler': t.scheduler.state_dict(),
            'scaler': t.scaler.state_dict(), 'fields': {k: getattr(t, k) for k in FIELDS},
            'stopper': vars(t.stopper).copy(), 'criterion': {k: getattr(t.model.criterion, k) for k in CRITERION},
            'last_step': last_step, 'epoch': committed_epoch,
            'loaders': [loader_state(l) for l in (t.train_loader, t.test_loader)], 'rng': rng_read(t)}


def restore(t, s, sampling):
    t.model.load_state_dict(s['model'])
    t.ema.ema.load_state_dict(s['ema'])
    t.ema.updates = s['ema_updates']
    t.optimizer.load_state_dict(s['optimizer'])
    t.scheduler.load_state_dict(s['scheduler'])
    t.scaler.load_state_dict(s['scaler'])
    for key, p in t.model.named_parameters():
        p.grad = s['grads'][key].to(p) if key in s['grads'] else None
    for k in FIELDS:
        setattr(t, k, s['fields'][k])
    for k, v in s['stopper'].items():
        setattr(t.stopper, k, v)
    for k, v in s['criterion'].items():
        setattr(t.model.criterion, k, v)
    t.start_epoch, t._r121_last_step = s['epoch'], s['last_step']
    from copy import deepcopy
    from collections import Counter
    from real_front_slots_r139 import validate_state
    saved = s['slot_sampling']
    validate_state(saved, sampling.schedule, sampling.role, complete_passes=s['epoch'])
    require(saved['native_loader'] == sampling.native_loader and not sampling.epochs,
            'Fresh fixed-slot loader differs')
    # Rebuild exactly the suspended native sampler iterator at the preceding pass.
    # Replay indices only with a temporary empty observation record, then restore
    # the authenticated record and exposures. No data fetching or RNG draws.
    sampling.epochs = deepcopy(saved['epochs'])
    sampling.active_epoch = s['epoch']
    sampling.epochs[-1].update(observed_image_ids=[], sampler_iterations=0,
                               batches_completed=0, completed=False)
    restore_loader(t.train_loader, s['loaders'][0])
    require(sampling.epochs[-1]['sampler_iterations'] == 1, 'Fixed sampler replay did not enter old pass')
    sampling.epochs = deepcopy(saved['epochs'])
    sampling.exposures = Counter(saved['per_image'])
    require(sampling.state() == saved, 'Restored fixed-slot exposure state differs')
    restore_loader(t.test_loader, s['loaders'][1])
    rng_write(t, s['rng'])


