#!/usr/bin/env python3
"""Recover R120 checkpoint/JPEG bytes through pinned Git objects; never load a model."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True
MODEL_RECEIPT = 'docs/thesis/evidence/training-label-return-r114/model-recovery.json'
MODEL_RECEIPT_SHA = '462c44270c73bd2de5cd0ce2fef48b391d3372a00cc4a6c52702e829a74f0e00'
R44_COMMIT = '61c04d6a6dcb7e9f01ca99c603148b7f1506766b'
R44_PATH = 'results/review/front-mining-r44/review.zip'
R44_BLOB = 'c93f72f95d4b323c8b085a4994b363d862d5a788'
R44_SHA = '100bfaceb9281bcf8c37c48eaaacf5159df14b0d04dd0ec37d5dcd4fc89c672d'
R43_MEMBER = 'history/pr131-r43.zip'
R43_SHA = 'ae3d7310fd6b2d3a623bd7b8760dc9d6ffc75e6df1be28bbf0a2555fdb380d6e'
STAGING_SHA = '4d1fb4b206838047eb4d8e15a43676a1d8035d477d563140b928ba14770c438a'


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def preserve(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == raw, 'Different existing bytes preserved: ' + str(path))
    else:
        path.write_bytes(raw)


def git_blob(repo, blob, output, expected_bytes, expected_sha):
    if output.exists():
        raw = output.read_bytes()
    else:
        raw = subprocess.run(['git', '-C', str(repo), 'cat-file', 'blob', blob],
                             check=True, stdout=subprocess.PIPE).stdout
    need(len(raw) == expected_bytes and digest(raw) == expected_sha,
         'Git blob byte identity differs: ' + blob)
    need(hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == blob,
         'Git object identity differs: ' + blob)
    preserve(output, raw)
    return raw


def recover(args):
    receipt_raw = (args.repo / MODEL_RECEIPT).read_bytes()
    need(digest(receipt_raw) == MODEL_RECEIPT_SHA, 'Frozen R114 receipt differs')
    previous = json.loads(receipt_raw)
    staging_raw = (args.r113 / 'staging.json').read_bytes()
    need(digest(staging_raw) == STAGING_SHA, 'Frozen R113 staging differs')
    stage = json.loads(staging_raw)
    models = {}
    for role, model in previous['models'].items():
        members, parts = [], []
        for part in model['parts']:
            path = args.work / 'cache' / part['file']
            raw = git_blob(args.repo, part['git_blob_sha'], path, part['bytes'], part['sha256'])
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                need(archive.namelist() == [part['member']], 'Unexpected checkpoint wrapper contents')
                member = archive.read(part['member'])
            need(len(member) == part['member_bytes'] and digest(member) == part['member_sha256'],
                 'Checkpoint part bytes differ')
            members.append(member)
            parts.append({**part, 'local_file': str(path.relative_to(args.work))})
        assembled = b''.join(members)
        need(len(assembled) == model['bytes'] and digest(assembled) == model['sha256'],
             'Assembled checkpoint differs: ' + role)
        model_path = args.work / 'models' / (role + '-last.pt')
        preserve(model_path, assembled)
        models[role] = {'file': str(model_path.relative_to(args.work)), 'bytes': len(assembled),
                        'sha256': digest(assembled), 'parts': parts}
        print(role + ' checkpoint byte identity verified', flush=True)

    outer = git_blob(args.repo, R44_BLOB, args.work / 'cache' / 'r44-review.zip', 6599840, R44_SHA)
    with zipfile.ZipFile(io.BytesIO(outer)) as archive:
        nested = archive.read(R43_MEMBER)
    need(digest(nested) == R43_SHA, 'Nested R43 archive differs')
    extras = [r for r in stage['roles']['candidate'] if r['split'] == 'train' and r['source_kind'] != 'original']
    need(len(extras) == 5 and {r['source_kind'] for r in extras} == {'r47_extra'},
         'Supplementary source identity differs')
    images = []
    with zipfile.ZipFile(io.BytesIO(nested)) as archive:
        for row in extras:
            raw = archive.read(row['image_source'])
            need(digest(raw) == row['image_sha256'], 'Supplementary image bytes differ: ' + row['id'])
            path = args.work / 'cache' / row['image_source']
            preserve(path, raw)
            images.append({'id': row['id'], 'file': str(path.relative_to(args.work)),
                           'member': row['image_source'], 'bytes': len(raw), 'sha256': digest(raw)})
    result = {'schema': 'r120-input-byte-recovery-v1', 'status': 'passed',
              'repository': 'Siuuuers/dl', 'model_source_commit': previous['source_commit'],
              'model_source_directory': 'results/l4/baomai-training-labels-r113-l4-001',
              'source_model_receipt': {'file': MODEL_RECEIPT, 'sha256': MODEL_RECEIPT_SHA},
              'models': models,
              'supplementary_source': {'commit': R44_COMMIT, 'path': R44_PATH, 'git_blob': R44_BLOB,
                'bytes': len(outer), 'sha256': R44_SHA, 'nested_member': R43_MEMBER,
                'nested_sha256': R43_SHA, 'images': images},
              'staging_sha256': STAGING_SHA,
              'script_sha256': digest(Path(__file__).read_bytes()),
              'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0,
              'checkpoint_deserialization_performed': False}
    preserve(args.output / 'byte-recovery.json', encode(result))
    print(json.dumps({'status': 'passed', 'models': len(models), 'supplementary_images': len(images)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--r113', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    recover(parser.parse_args())


if __name__ == '__main__':
    main()
