#!/usr/bin/env python3
"""Verify/recover the lossless R116 TRAIN-assignment evidence; never load a model."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def content_sha(array):
    array = np.ascontiguousarray(array)
    return sha(str(array.dtype).encode() + str(array.shape).encode() + array.tobytes())


def safe(name):
    p = PurePosixPath(name)
    need(not p.is_absolute() and '..' not in p.parts and str(p) == name and '\\' not in name and ':' not in name,
         'Unsafe archive member: ' + name)


def put(path, data):
    path = Path(path)
    for parent in (path, *path.parents):
        need(not parent.is_symlink(), 'Output symlink refused')
    if path.exists():
        need(path.is_file() and path.read_bytes() == data, 'Different existing output preserved: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def recover(folder, output, restore_arrays):
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    chunks = []
    for index, row in enumerate(manifest['parts'], 1):
        need(row['index'] == index, 'Wrapped part order differs')
        safe(row['file']); safe(row['member'])
        wrapper = (folder / row['file']).read_bytes()
        need(len(wrapper) == row['bytes'] <= 8 * 1024**2 and sha(wrapper) == row['sha256'], 'Wrapped part differs')
        with zipfile.ZipFile(io.BytesIO(wrapper)) as z:
            need(z.namelist() == [row['member']], 'Wrapped part inventory differs')
            chunk = z.read(row['member'])
        need(len(chunk) == row['member_bytes'] and sha(chunk) == row['member_sha256'], 'Chunk identity differs')
        chunks.append(chunk)
    archive = b''.join(chunks)
    need(len(archive) == manifest['archive']['bytes'] and sha(archive) == manifest['archive']['sha256'], 'Capsule differs')
    del chunks
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        need(len(z.namelist()) == len(set(z.namelist())), 'Duplicate capsule members')
        inventory = json.loads(z.read('inventory.json'))
        need(set(z.namelist()) == set(inventory) | {'inventory.json'}, 'Capsule inventory differs')
        need(sum(x.file_size for x in z.infolist()) < 200_000_000, 'Capsule expansion exceeds declared bound')
        for name, row in inventory.items():
            safe(name)
            value = z.read(name)
            need({'bytes': len(value), 'sha256': sha(value)} == row, 'Capsule member identity differs: ' + name)
            if name != 'unique-arrays.npz':
                put(output / name, value)
        array_map = json.loads(z.read('array-map.json'))
        with np.load(io.BytesIO(z.read('unique-arrays.npz')), allow_pickle=False) as pool:
            need(len(pool.files) == 166, 'Unique tensor census differs')
            for key in pool.files:
                need(content_sha(pool[key]) == key and np.isfinite(pool[key]).all(), 'Unique tensor differs: ' + key)
            refs, recovered = 0, []
            for name, item in array_map.items():
                safe(name)
                need(set(item['array_order']) == set(item['arrays']) and len(item['array_order']) == len(item['arrays']),
                     'Original array order differs')
                arrays = {}
                for key in item['array_order']:
                    row = item['arrays'][key]
                    a = pool[row['content_sha256']]
                    need(list(a.shape) == row['shape'] and str(a.dtype) == row['dtype'], 'Array metadata differs')
                    arrays[key] = a
                    refs += 1
                target = io.BytesIO()
                np.savez_compressed(target, **arrays)
                value = target.getvalue()
                need(len(value) == item['bytes'] and sha(value) == item['sha256'], 'Exact original NPZ recovery differs: ' + name)
                if restore_arrays:
                    put(output / name, value)
                recovered.append({'file': name, 'bytes': len(value), 'sha256': sha(value)})
        need(refs == 442 and len(recovered) == 10, 'Scientific array reference census differs')
    receipt = {'schema': 'r116-training-assignment-capsule-verification-v1', 'status': 'passed',
               'archive': manifest['archive'], 'unique_arrays': 166, 'array_references': refs,
               'original_npz_files_reconstructed_hash_exact': recovered, 'array_files_written': restore_arrays,
               'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0, 'optimizer_updates': 0}
    put(output / 'capsule-verification.json', (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode())
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--restore-arrays', action='store_true')
    args = parser.parse_args()
    recover(args.evidence.resolve(), args.output.resolve(), args.restore_arrays)
