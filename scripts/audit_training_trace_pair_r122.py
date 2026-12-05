#!/usr/bin/env python3
"""Audit original paired trace records without loading images, weights or Torch."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

EDITED = frozenset(('new_000041', 'new_000114'))
PUBLIC_ZIP_SHA256 = '598cf72a739e3cdd3fbe46638b82f0cb67d9d47ea4699a2cdb84b625f92e62eb'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def descriptor(value, context):
    require(isinstance(value, dict), context + ': descriptor must be an object')
    require(isinstance(value.get('dtype'), str) and bool(value['dtype']), context + ': missing dtype')
    require(isinstance(value.get('shape'), list) and
            all(type(v) is int and v >= 0 for v in value['shape']), context + ': invalid shape')
    require(isinstance(value.get('sha256'), str) and
            re.fullmatch('[0-9a-f]{64}', value['sha256']), context + ': invalid SHA-256')


def validate_rows(rows, batches_per_epoch):
    require(rows, 'Trace is empty')
    for i, row in enumerate(rows):
        require(type(row.get('batch_index')) is int and row['batch_index'] == i,
                f'Nonconsecutive global batch index at row {i}')
        require(type(row.get('epoch')) is int and row['epoch'] == i // batches_per_epoch + 1,
                f'Epoch/index disagreement at row {i}')
        ids = row.get('image_ids')
        require(isinstance(ids, list) and ids and all(isinstance(x, str) and x for x in ids)
                and len(ids) == len(set(ids)), f'Invalid image IDs at row {i}')
        descriptor(row.get('image_tensor'), f'row {i} image')
        require(len(row['image_tensor']['shape']) == 4 and row['image_tensor']['shape'][0] == len(ids),
                f'Image tensor/image ID count differs at row {i}')
        labels = row.get('labels_by_image')
        require(isinstance(labels, dict) and set(labels) == set(ids), f'Label membership differs at row {i}')
        for image_id, fields in labels.items():
            require(isinstance(fields, dict) and set(fields) == {'cls', 'bboxes', 'keypoints'},
                    f'Label descriptor fields differ at row {i}: {image_id}')
            for name, value in fields.items():
                descriptor(value, f'row {i} {image_id} {name}')
                require(value['shape'], f'Missing target dimension at row {i}: {image_id}')
            require(len({value['shape'][0] for value in fields.values()}) == 1,
                    f'Inconsistent target counts at row {i}: {image_id}')
        require(isinstance(row.get('consumed_tensor_sha256'), str) and
                re.fullmatch('[0-9a-f]{64}', row['consumed_tensor_sha256']),
                f'Invalid combined tensor hash at row {i}')


def read_trace(path, batches_per_epoch):
    carrier = path.read_bytes()
    payload = gzip.decompress(carrier) if path.suffix == '.gz' else carrier
    rows = [json.loads(line) for line in payload.decode('utf-8').splitlines() if line.strip()]
    validate_rows(rows, batches_per_epoch)
    return rows, {'carrier_name': path.name, 'carrier_bytes': len(carrier),
                  'carrier_sha256': sha(carrier), 'trace_payload_bytes': len(payload),
                  'trace_payload_sha256': sha(payload), 'rows': len(rows)}


def compare_rows(reference, candidate, batches_per_epoch):
    validate_rows(reference, batches_per_epoch)
    validate_rows(candidate, batches_per_epoch)
    require(len(reference) == len(candidate), 'Trace lengths differ; do not silently truncate to zip() length')
    epochs, differences = {}, []
    totals, label_changes = Counter(), Counter()
    exposures = {role: Counter() for role in ('reference', 'candidate')}
    for old, new in zip(reference, candidate):
        epoch = old['epoch']
        record = epochs.setdefault(epoch, {'epoch': epoch, 'batches_compared': 0,
            'image_tensor_hash_mismatches': 0, 'hash_mismatches_without_edited_images': 0})
        record['batches_compared'] += 1
        for role, row in (('reference', old), ('candidate', new)):
            exposures[role].update(row['image_ids'])
        categories = []
        if old['image_ids'] != new['image_ids']:
            totals['batch_image_order_mismatches'] += 1
            categories.append('image_order')
        a, b = old['image_tensor'], new['image_tensor']
        if (a['shape'], a['dtype']) != (b['shape'], b['dtype']):
            totals['tensor_shape_or_dtype_mismatches'] += 1
            categories.append('image_shape_or_dtype')
        if a['sha256'] != b['sha256']:
            totals['augmented_image_tensor_hash_mismatches'] += 1
            record['image_tensor_hash_mismatches'] += 1
            categories.append('image_bytes')
            if not (set(old['image_ids']) | set(new['image_ids'])) & EDITED:
                totals['augmented_image_tensor_hash_mismatches_without_edited_images'] += 1
                record['hash_mismatches_without_edited_images'] += 1
        changed = []
        for identity in sorted(set(old['labels_by_image']) & set(new['labels_by_image'])):
            if old['labels_by_image'][identity] != new['labels_by_image'][identity]:
                label_changes[identity] += 1
                changed.append(identity)
        if set(changed) - EDITED:
            totals['batches_with_unamended_label_differences'] += 1
            categories.append('unamended_supervision')
        if not (set(old['image_ids']) | set(new['image_ids'])) & EDITED and \
                old['consumed_tensor_sha256'] != new['consumed_tensor_sha256']:
            totals['untreated_combined_tensor_mismatches'] += 1
            categories.append('untreated_combined_tensor')
        if categories:
            differences.append({'batch_index_zero_based': old['batch_index'], 'epoch_one_based': epoch,
                'batch_within_epoch_zero_based': old['batch_index'] % batches_per_epoch,
                'categories': categories, 'reference_image_ids': old['image_ids'],
                'candidate_image_ids': new['image_ids'], 'changed_label_image_ids': changed,
                'reference_image_tensor': a, 'candidate_image_tensor': b})
    keys = ('batch_image_order_mismatches', 'tensor_shape_or_dtype_mismatches',
            'augmented_image_tensor_hash_mismatches',
            'augmented_image_tensor_hash_mismatches_without_edited_images',
            'batches_with_unamended_label_differences', 'untreated_combined_tensor_mismatches')
    return {'schema': 'training-trace-pair-r122-v1',
        'pairing_status': 'failed' if differences else 'passed_for_supplied_records',
        'batches_per_arm': len(reference), 'counts': {k: totals[k] for k in keys},
        'image_presentations_per_arm': {k: sum(v.values()) for k, v in exposures.items()},
        'per_image_exposures': {k: dict(sorted(v.items())) for k, v in exposures.items()},
        'changed_label_tensor_counts': dict(sorted(label_changes.items())),
        'first_unauthorized_difference': differences[0] if differences else None,
        'per_epoch': list(epochs.values()), 'all_unauthorized_differences': differences,
        'limits': ['Compares producer-recorded descriptors, not newly observed pixel arrays.',
            'Batch hashes do not identify which image/pixel or transform differs.',
            'No model loading, optimizer update, source authentication or recognition evaluation.']}


def compare_public_claims(report, archive, identities):
    data = archive.read_bytes()
    require(sha(data) == PUBLIC_ZIP_SHA256, 'Published diagnostic ZIP hash differs')
    with ZipFile(io.BytesIO(data)) as z:
        require(set(z.namelist()) == {'README.md', 'audit.json', 'epoch-mismatches.csv'} and
                len(z.namelist()) == 3, 'Unexpected public ZIP membership')
        claim = json.loads(z.read('audit.json'))
        expected_epochs = [{k: int(v) for k, v in row.items()}
                           for row in csv.DictReader(io.StringIO(z.read('epoch-mismatches.csv').decode()))]
    expected_hashes = claim['source_trace_sha256_verified_against_backup_manifest']
    require(all(identities[role]['trace_payload_sha256'] == expected_hashes[role] for role in identities),
            'Original trace bytes do not match the published trace hashes; claim comparison stopped')
    checks = {k: report['counts'][k] == claim[k] for k in
              ('batch_image_order_mismatches', 'tensor_shape_or_dtype_mismatches',
               'augmented_image_tensor_hash_mismatches',
               'augmented_image_tensor_hash_mismatches_without_edited_images')}
    checks['batches_per_arm'] = report['batches_per_arm'] == claim['batches_per_arm']
    checks['per_epoch_csv'] = report['per_epoch'] == expected_epochs
    checks['image_presentations'] = all(v == claim['image_presentations_per_arm']
                                       for v in report['image_presentations_per_arm'].values())
    checks['edited_exposures'] = all(report['per_image_exposures'][role].get(identity, 0) == count
        for role in identities for identity, count in claim['exposures_of_edited_train_images'].items())
    checks['edited_label_changes'] = all(report['changed_label_tensor_counts'].get(identity, 0) == count
        for identity, count in claim['changed_label_tensor_counts_for_edited_train_images'].items())
    first = next((r for r in report['all_unauthorized_differences'] if 'image_bytes' in r['categories']), None)
    checks['first_pixel_mismatch'] = first is not None and \
        first['batch_index_zero_based'] == claim['first_mismatch']['global_batch_index_zero_based'] and \
        first['epoch_one_based'] == claim['first_mismatch']['epoch_one_based']
    return {'archive_sha256': sha(data), 'original_trace_hashes_match_published_claim': True,
            'checks': checks, 'checked_trace_claims_reproduced': all(checks.values()),
            'backup_manifests_independently_verified': False,
            'execution_source_authenticated': False}


def self_test():
    desc = {'dtype': 'torch.float32', 'shape': [1, 1], 'sha256': '0' * 64}
    row = {'batch_index': 0, 'epoch': 1, 'image_ids': ['new_000041', 'old_000001'],
        'image_tensor': {**desc, 'shape': [2, 3, 192, 320]},
        'labels_by_image': {image: {k: copy.deepcopy(desc) for k in ('cls', 'bboxes', 'keypoints')}
                            for image in ('new_000041', 'old_000001')},
        'consumed_tensor_sha256': '0' * 64}
    require(compare_rows([row], [row], 1)['pairing_status'] == 'passed_for_supplied_records', 'Equality test')
    changed = copy.deepcopy(row)
    changed['labels_by_image']['new_000041']['bboxes']['sha256'] = '1' * 64
    require(compare_rows([row], [changed], 1)['pairing_status'] == 'passed_for_supplied_records', 'Allowed label test')
    changed['image_tensor']['sha256'] = '2' * 64
    require(compare_rows([row], [changed], 1)['counts']['augmented_image_tensor_hash_mismatches'] == 1, 'Pixel test')
    changed = copy.deepcopy(row)
    changed['labels_by_image']['old_000001']['keypoints']['sha256'] = '1' * 64
    require(compare_rows([row], [changed], 1)['counts']['batches_with_unamended_label_differences'] == 1,
            'Unaffected supervision test')
    for bad in ([], [row, row]):
        try:
            validate_rows(bad, 1)
        except ValueError:
            continue
        raise AssertionError('Invalid trace accepted')
    try:
        compare_rows([row], [row, {**row, 'batch_index': 1, 'epoch': 2}], 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Unequal trace lengths silently truncated')
    return {'status': 'passed', 'cases': 7, 'synthetic_only': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-trace', type=Path)
    parser.add_argument('--candidate-trace', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reported-zip', type=Path)
    parser.add_argument('--batches-per-epoch', type=int, default=36)
    parser.add_argument('--expected-epochs', type=int, default=200)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        if not args.reference_trace and not args.candidate_trace:
            return
    require(args.reference_trace and args.candidate_trace and args.output, 'Both traces and a fresh output are required')
    require(args.batches_per_epoch > 0 and args.expected_epochs > 0, 'Invalid expected budget')
    require(not args.output.exists(), 'Output already exists; preserve it and select a fresh filename')
    pairs = {role: read_trace(path, args.batches_per_epoch) for role, path in
             (('reference', args.reference_trace), ('candidate', args.candidate_trace))}
    require(all(len(v[0]) == args.expected_epochs * args.batches_per_epoch for v in pairs.values()),
            'Trace length differs from the declared complete audit budget')
    report = compare_rows(pairs['reference'][0], pairs['candidate'][0], args.batches_per_epoch)
    report['declared_audit_budget'] = {'epochs': args.expected_epochs, 'batches_per_epoch': args.batches_per_epoch,
        'scope': 'existing producer records only; does not certify completed training or a source protocol'}
    report['inputs'] = {role: item[1] for role, item in pairs.items()}
    report['auditor_sha256'] = sha(Path(__file__).read_bytes())
    if args.reported_zip:
        report['public_claim_comparison'] = compare_public_claims(report, args.reported_zip, report['inputs'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'pairing_status': report['pairing_status'], 'counts': report['counts']}))


if __name__ == '__main__':
    main()
