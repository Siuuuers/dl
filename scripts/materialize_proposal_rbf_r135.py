#!/usr/bin/env python3
"""Restore the exact sealed R135 NPZ from its two Git transport parts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


FIT = Path(__file__).resolve().parents[1] / 'docs/thesis/evidence/proposal-rbf-r135/fit'
SHA256 = 'f2895c2ef221e79e02aaafd509c8b26c8c0911504d78b422f24f804d4b47d207'
SIZE = 14_155_083


def assemble(directory: Path = FIT) -> Path:
    """Verify every part and final byte identity before writing a missing file."""
    manifest = json.loads((directory / 'support-vectors.storage.json').read_text())
    expected = {'file_name': 'support-vectors.npz', 'bytes': SIZE, 'sha256': SHA256}
    if manifest.get('schema') != 'r135-research-model-storage-v1' or manifest.get('artifact') != expected:
        raise ValueError('R135 storage manifest does not identify the sealed model')
    parts = manifest.get('parts', [])
    if [part.get('file_name') for part in parts] != ['support-vectors.npz.part-000', 'support-vectors.npz.part-001']:
        raise ValueError('R135 transport part order or names differ')
    payloads = []
    for part in parts:
        data = (directory / part['file_name']).read_bytes()
        if len(data) != part['bytes'] or hashlib.sha256(data).hexdigest() != part['sha256']:
            raise ValueError('R135 transport part identity differs: ' + part['file_name'])
        payloads.append(data)
    data = b''.join(payloads)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('Reassembled R135 model differs from the sealed NPZ')
    output = directory / expected['file_name']
    if output.exists():
        if output.read_bytes() != data:
            raise ValueError('An existing R135 NPZ differs; it was left unchanged')
    else:
        # Exclusive creation prevents overwriting a concurrent or user-created file.
        with output.open('xb') as handle:
            handle.write(data)
    return output


if __name__ == '__main__':
    path = assemble()
    print(f'Verified {path.name}: {SIZE} bytes; SHA256 {SHA256}')
