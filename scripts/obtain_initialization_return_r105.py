#!/usr/bin/env python3
"""Fetch and verify the immutable PR181 return without loading either model.

Run with an external working directory, for example::

    python scripts/obtain_initialization_return_r105.py --work-dir /tmp/r105-return

The directory contains the pinned manifest, wrapped downloads, reassembled ZIP,
``return/`` evidence, ``models/`` opaque checkpoint bytes and a verification
receipt. Existing exact files are reused. Conflicting files are preserved and
cause an error, rather than being overwritten or silently downloaded again.
Only the Python standard library is required. No Torch or model deserialization
is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import urllib.request
import zipfile

COMMIT = 'e6a08a907bf674f25ede7ee793621e5311230297'
FOLDER = 'results/t4/baomai-initialization-r104-t4-001'
URL = f'https://raw.githubusercontent.com/Siuuuers/dl/{COMMIT}/{FOLDER}/'
MANIFEST_FILE = 'return-manifest.json'
MANIFEST_BYTES = 4839
MANIFEST_SHA256 = '3f71859626957f6a9391d5282e053b694b362a3fe085ed68f4efad3d6fdf0bbc'
EVIDENCE_SHA256 = '8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8'
MODEL_SHA256 = {
    'candidate': '55e072fd0ca985c5437e66a5a61d68889514a202510af735fcee02574b127b2a',
    'reference': '532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3',
}
MAX_EXTRACTED_BYTES = 2_000_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(data, size, expected, description):
    require(len(data) == size, 'Size differs, existing file preserved: ' + description)
    require(sha(data) == expected, 'SHA-256 differs, existing file preserved: ' + description)
    return data


def directory(path):
    require(not path.is_symlink(), 'Directory symlink refused: ' + str(path))
    if path.exists():
        require(path.is_dir(), 'Existing non-directory preserved: ' + str(path))
    else:
        path.mkdir(parents=True)


def existing_bytes(path):
    require(not path.is_symlink(), 'File symlink refused: ' + str(path))
    require(path.is_file(), 'Existing non-file preserved: ' + str(path))
    return path.read_bytes()


def put(path, data, actions):
    """Create a missing file exclusively, or verify and reuse its exact bytes."""
    if path.exists() or path.is_symlink():
        require(existing_bytes(path) == data, 'Different existing file preserved: ' + str(path))
        actions['reused_files'] += 1
        return
    directory(path.parent)
    with path.open('xb') as stream:
        stream.write(data)
    actions['created_files'] += 1


def leaf(name):
    require(isinstance(name, str) and name and '\\' not in name and ':' not in name
            and PurePosixPath(name).parts == (name,) and name not in ('.', '..'),
            'Unsafe manifest filename: ' + repr(name))
    return name


def obtain(path, size, expected, actions):
    leaf(path.name)
    if path.exists() or path.is_symlink():
        data = checked_bytes(existing_bytes(path), size, expected, str(path))
        actions['reused_files'] += 1
    else:
        with urllib.request.urlopen(URL + path.name, timeout=90) as response:
            data = response.read(size + 1)
        checked_bytes(data, size, expected, path.name)
        put(path, data, actions)
        actions['downloads'] += 1
    return data


def safe_members(archive, target):
    """Validate the entire member inventory and destination chain before writes."""
    members = archive.infolist()
    require(len({m.filename for m in members}) == len(members), 'Duplicate ZIP member')
    require(sum(m.file_size for m in members) < MAX_EXTRACTED_BYTES, 'ZIP expansion exceeds bound')
    normalized = set()
    for member in members:
        name = member.filename
        path = PurePosixPath(name)
        require(name and '\\' not in name and '\x00' not in name and ':' not in name
                and not path.is_absolute() and '..' not in path.parts
                and str(path) == name.rstrip('/') and str(path) not in ('', '.'),
                'Unsafe ZIP member: ' + repr(name))
        require(str(path) not in normalized, 'Duplicate normalized ZIP member: ' + name)
        normalized.add(str(path))
        kind = stat.S_IFMT(member.external_attr >> 16)
        require(kind in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG),
                'Nonregular ZIP member refused: ' + name)
        require(not (member.flag_bits & 1), 'Encrypted ZIP member refused: ' + name)
        destination = target.joinpath(*path.parts)
        require(destination.resolve().is_relative_to(target.resolve()), 'ZIP member escapes target: ' + name)
        current = target
        for part in path.parts:
            current = current / part
            require(not current.is_symlink(), 'Existing destination symlink refused: ' + str(current))
        for parent in destination.parents:
            if parent == target.parent:
                break
            require(not parent.exists() or parent.is_dir(), 'Existing non-directory preserved: ' + str(parent))
        if destination.exists():
            require(destination.is_dir() if member.is_dir() else destination.is_file(),
                    'Existing destination type differs: ' + str(destination))
    return members


def extract_exact(archive, target, actions):
    directory(target)
    members = safe_members(archive, target)
    # Check existing contents and CRCs for every member before creating files.
    for member in members:
        if member.is_dir():
            continue
        data = archive.read(member)
        destination = target / member.filename
        if destination.exists():
            require(existing_bytes(destination) == data,
                    'Different extracted file preserved: ' + str(destination))
    for member in members:
        destination = target / member.filename
        if member.is_dir():
            directory(destination)
        else:
            put(destination, archive.read(member), actions)
    return members


def run(work):
    work = work.expanduser().resolve()
    directory(work)
    actions = Counter(downloads=0, created_files=0, reused_files=0)
    manifest_bytes = obtain(work / MANIFEST_FILE, MANIFEST_BYTES, MANIFEST_SHA256, actions)
    manifest = json.loads(manifest_bytes)
    require(manifest['schema'] == 'initialization-r104-return-v1'
            and manifest['status'] == 'completed', 'Manifest identity differs')
    evidence = manifest['evidence']
    require(evidence['sha256'] == EVIDENCE_SHA256 and evidence['bytes'] == 94002584,
            'Evidence identity differs')
    require(evidence['file'] == 'baomai-initialization-r104-results.zip', 'Evidence filename differs')
    require([p['index'] for p in evidence['parts']] == list(range(1, 7)), 'Evidence part order differs')
    require(set(manifest['models']) == set(MODEL_SHA256), 'Model roles differ')
    for role, item in manifest['models'].items():
        require(item['model_sha256'] == MODEL_SHA256[role] and item['model_bytes'] == 21740718
                and item['model_file'] == role + '-last.pt', 'Model identity differs: ' + role)
        require([p['file'] for p in item['parts']] == [f'{role}-last.pt.part{i:02d}.zip' for i in range(2)],
                'Model part order differs: ' + role)
    parts = evidence['parts'] + [p for m in manifest['models'].values() for p in m['parts']]
    require(len({p['file'] for p in parts}) == len(parts) == 10, 'Wrapped part inventory differs')
    cache = work / 'wrapped'
    directory(cache)
    payloads = {}
    for part in parts:
        filename, member = leaf(part['file']), leaf(part['member'])
        data = obtain(cache / filename, part['bytes'], part['sha256'], actions)
        with zipfile.ZipFile(io.BytesIO(data)) as wrapper:
            require(wrapper.namelist() == [member], 'Wrapper member differs: ' + filename)
            info = wrapper.infolist()[0]
            require(not info.is_dir() and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
                    and info.file_size == part['member_bytes'] and not (info.flag_bits & 1),
                    'Wrapper member type or size differs: ' + filename)
            payload = wrapper.read(info)
        payloads[filename] = checked_bytes(payload, part['member_bytes'], part['member_sha256'], member)
        print('verified', filename, flush=True)
    assembled = b''.join(payloads[p['file']] for p in evidence['parts'])
    checked_bytes(assembled, evidence['bytes'], evidence['sha256'], evidence['file'])
    put(work / evidence['file'], assembled, actions)
    with zipfile.ZipFile(io.BytesIO(assembled)) as archive:
        members = extract_exact(archive, work / 'return', actions)
    models = work / 'models'
    directory(models)
    for role, item in manifest['models'].items():
        data = b''.join(payloads[p['file']] for p in item['parts'])
        checked_bytes(data, item['model_bytes'], item['model_sha256'], item['model_file'])
        put(models / leaf(item['model_file']), data, actions)
    receipt = {
        'schema': 'r105-return-reassembly-v1', 'status': 'passed',
        'result_commit': COMMIT, 'manifest_sha256': sha(manifest_bytes),
        'evidence_sha256': evidence['sha256'], 'evidence_bytes': len(assembled),
        'evidence_members': len(members), 'uncompressed_bytes': sum(p.file_size for p in members),
        'wrapped_parts_verified': len(parts),
        'models': {role: {'bytes': v['model_bytes'], 'sha256': v['model_sha256']}
                   for role, v in manifest['models'].items()},
        'model_deserialization': False, 'model_inference': False, 'training_updates': 0,
    }
    put(work / 'reassembly-validation.json', (json.dumps(receipt, indent=2) + '\n').encode(), actions)
    return {'receipt': receipt, 'file_actions': dict(actions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True,
                        help='Download and extraction directory outside the repository is recommended')
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir), indent=2), flush=True)


if __name__ == '__main__':
    main()
