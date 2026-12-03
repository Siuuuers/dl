#!/usr/bin/env python3
"""Inspect trusted, hash-bound PyTorch ZIP tensors without Torch or model code.

Every pickle GLOBAL is replaced by an inert local type/function or a small
builtin allowlist. No external module is imported by the unpickler. This reads
serialization metadata and storage bytes; it does not construct a neural model.
"""
from __future__ import annotations
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import pickle
import zipfile
import numpy as np


class InertObject:
    def __setstate__(self, state):
        assert isinstance(state, dict)
        self.__dict__.update(state)


@dataclass
class Storage:
    kind: str
    key: str
    location: str
    elements: int


@dataclass
class Tensor:
    storage: Storage
    offset: int
    shape: tuple
    stride: tuple
    requires_grad: bool = False


def rebuild_tensor(storage, offset, shape, stride, requires_grad, hooks, *extra):
    assert isinstance(storage, Storage)
    return Tensor(storage, offset, shape, stride, requires_grad)


def rebuild_parameter(data, requires_grad, hooks):
    assert isinstance(data, Tensor)
    data.requires_grad = requires_grad
    return data


class InertUnpickler(pickle.Unpickler):
    classes = {}

    def find_class(self, module, name):
        allow = {('collections', 'OrderedDict'): OrderedDict,
                 ('__builtin__', 'set'): set, ('builtins', 'set'): set,
                 ('torch', 'Size'): tuple,
                 ('torch._utils', '_rebuild_tensor_v2'): rebuild_tensor,
                 ('torch._utils', '_rebuild_parameter'): rebuild_parameter}
        if (module, name) in allow:
            return allow[module, name]
        allowed_storage = module == 'torch' and name in ('HalfStorage', 'FloatStorage', 'LongStorage')
        allowed_module = module.startswith(('torch.nn.modules.', 'ultralytics.nn.'))
        assert allowed_storage or allowed_module, ('Unexpected pickle GLOBAL', module, name)
        key = module + '.' + name
        if key not in self.classes:
            self.classes[key] = type(name, (InertObject,), {'serialized_class': key})
        return self.classes[key]

    def persistent_load(self, identity):
        assert len(identity) == 5 and identity[0] == 'storage'
        _, kind, key, location, elements = identity
        return Storage(kind.serialized_class, key, location, elements)


def tensor_inventory(module, prefix=''):
    for name, tensor in module.__dict__.get('_parameters', {}).items():
        if tensor is not None:
            yield prefix + name, 'parameter', tensor
    for name, tensor in module.__dict__.get('_buffers', {}).items():
        if tensor is not None and name not in module.__dict__.get('_non_persistent_buffers_set', set()):
            yield prefix + name, 'buffer', tensor
    for name, child in module.__dict__.get('_modules', {}).items():
        if child is not None:
            yield from tensor_inventory(child, prefix + name + '.')


def modules(module, prefix=''):
    yield prefix, module
    for name, child in module.__dict__.get('_modules', {}).items():
        if child is not None:
            yield from modules(child, prefix + name + '.')


def inspect_checkpoint(path, expected_sha256):
    path = Path(path)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    assert checksum == expected_sha256
    with zipfile.ZipFile(path) as archive:
        pickle_name, = [name for name in archive.namelist() if name.endswith('/data.pkl')]
        prefix = pickle_name[:-len('data.pkl')]
        assert archive.read(prefix + 'byteorder') == b'little'
        checkpoint = InertUnpickler(io.BytesIO(archive.read(pickle_name))).load()
        model = checkpoint['model']
        inventory = list(tensor_inventory(model))
        digest = hashlib.sha256()
        kinds, storage_types, module_types = Counter(), Counter(), Counter()
        buffers = {}
        finite = True
        for name, kind, tensor in sorted(inventory):
            assert isinstance(tensor, Tensor)
            dtype = {'torch.HalfStorage': np.dtype('<f2'), 'torch.FloatStorage': np.dtype('<f4'),
                     'torch.LongStorage': np.dtype('<i8')}[tensor.storage.kind]
            data = archive.read(prefix + 'data/' + tensor.storage.key)
            assert len(data) == tensor.storage.elements * dtype.itemsize
            value = np.ndarray(tensor.shape, dtype=dtype, buffer=data,
                               offset=tensor.offset * dtype.itemsize,
                               strides=tuple(s * dtype.itemsize for s in tensor.stride))
            value = np.ascontiguousarray(value).reshape(tensor.shape)
            if dtype.kind == 'f':
                value = value.astype(np.float32)
                finite &= bool(np.isfinite(value).all())
                torch_dtype = 'torch.float32'
            else:
                torch_dtype = 'torch.int64'
            digest.update(name.encode() + torch_dtype.encode() + str(tensor.shape).encode() + value.tobytes())
            kinds[kind] += 1
            storage_types[tensor.storage.kind] += 1
            if name.endswith('num_batches_tracked'):
                buffers[name] = int(value)
        for _, item in modules(model):
            module_types[item.serialized_class] += 1
        head = model._modules['model']._modules[str(len(model._modules['model']._modules) - 1)]
        result = {
            'sha256': checksum, 'bytes': path.stat().st_size,
            'serialized_epoch': checkpoint['epoch'],
            'stripped_fields_none': {k: checkpoint.get(k) is None for k in
                                    ('ema', 'optimizer', 'updates', 'scaler', 'best_fitness', 'stopper')},
            'training_results_epochs': checkpoint['train_results']['epoch'],
            'train_args': checkpoint['train_args'],
            'metadata_date': checkpoint['date'], 'ultralytics_version': checkpoint['version'],
            'tensor_counts': dict(kinds), 'storage_dtype_counts': dict(storage_types),
            'state_sha256_after_fp32_conversion': digest.hexdigest(), 'all_floating_tensors_finite': finite,
            'model_class': model.serialized_class, 'head_class': head.serialized_class,
            'batchnorm_modules': module_types['torch.nn.modules.batchnorm.BatchNorm2d'],
            'num_batches_tracked_distribution': dict(Counter(buffers.values())),
            'inspection_imported_torch': False, 'inspection_model_constructions': 0,
            'inspection_model_forwards': 0,
        }
        return result, checkpoint
