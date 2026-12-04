#!/usr/bin/env python3
"""Verify R118 deliverable and frozen evidence integrity without model execution."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[5])
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--images', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    root = repo / 'docs/thesis/evidence/temporal-support-r118'
    manifest = read(root / 'checksums.json')
    counts = {'package_files': 0, 'json_files_parsed': 0, 'python_sources_parsed': 0,
              'frozen_local_sources': 0, 'neighbor_output_hashes': 0,
              'reference_labels': 0, 'raw_inputs': 0, 'original_images': 0}

    def verify(path, expected):
        need(path.is_file(), 'Missing file: ' + str(path))
        need(digest(path) == expected, 'SHA256 differs: ' + str(path))

    for name, record in manifest['files'].items():
        path = (repo / name).resolve()
        need(path.is_relative_to(repo), 'Manifest path escapes repository: ' + name)
        verify(path, record['sha256'])
        need(path.stat().st_size == record['bytes'], 'Size differs: ' + name)
        counts['package_files'] += 1
        if name.endswith(('.json', '.json.gz')):
            read(path)
            counts['json_files_parsed'] += 1
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=name)
            counts['python_sources_parsed'] += 1

    protocol = read(root / 'cutoff/protocol.json')
    summary = read(root / 'cutoff/summary.json')
    verify(root / 'cutoff/protocol.json', summary['protocol_sha256'])
    for name, expected in protocol['source_hashes'].items():
        verify(repo / name, expected)
        counts['frozen_local_sources'] += 1
    for name, expected in protocol['input_hashes']['repo'].items():
        verify(repo / name, expected)
    if args.raw:
        for name, expected in protocol['input_hashes']['evidence'].items():
            verify(args.raw / name, expected)
            counts['raw_inputs'] += 1

    review = root / 'review'
    freeze = read(review / 'input-freeze.json')
    verify(repo / 'scripts/review_cutoff_r118.py', freeze['reviewer_source_sha256'])
    reference = repo / 'data/reviews/fronts-2026-12-03-r116'
    verify(reference / 'manifest.json', freeze['reference_manifest_sha256'])
    for record in freeze['reference_label_receipts'].values():
        verify(reference / record['path'], record['sha256'])
        counts['reference_labels'] += 1
    comparisons = read(review / 'comparison-inputs.json')
    verify(review / 'compare_production.py', comparisons['comparison_source_sha256'])
    for group, folder in [('production', root / 'cutoff'), ('independent', review)]:
        for name, expected in comparisons[group].items():
            verify(folder / name, expected)
    comparison = read(review / 'crossimplementation-receipt.json')
    verify(review / 'comparison-inputs.json', comparison['comparison_inputs_sha256'])
    need(comparison['passed'] is True, 'Independent comparison did not pass')
    for condition, expected in [('baseline_025', (10, 0, 15)), ('lower_010', (4, 7, 131))]:
        result = summary['conditions'][condition]['measurement']['detection']
        actual = tuple(result[k] for k in ['fn', 'duplicate_fp', 'other_fp'])
        need(actual == expected, 'Reported fixed-cutoff counts differ: ' + condition)
        need(comparison['conditions_summary'][condition] ==
             {k: result[k] for k in ['fn', 'duplicate_fp', 'other_fp']},
             'Independent summary differs: ' + condition)

    neighbor = root / 'neighbor'
    receipt = read(neighbor / 'receipt.json')
    verify(neighbor / 'protocol.json', receipt['protocol_sha256'])
    verify(repo / 'scripts/audit_neighbor_support_r118.py', receipt['script_sha256'])
    verify(neighbor / 'source/audit_neighbor_support_r118.py', receipt['script_sha256'])
    for name, record in receipt['outputs'].items():
        verify(neighbor / name, record['sha256'])
        need((neighbor / name).stat().st_size == record['bytes'], 'Neighbor size differs: ' + name)
        counts['neighbor_output_hashes'] += 1
    if args.images:
        for name, record in read(neighbor / 'protocol.json')['inputs']['files'].items():
            verify(args.images / (name + '.png'), record['image_sha256'])
            counts['original_images'] += 1

    report = {'schema': 'r118-package-validation-v1', 'passed': True,
              'package_manifest_sha256': digest(root / 'checksums.json'),
              'checks': counts, 'independent_cutoff_review_passed': True,
              'frozen_sources_and_outputs_unchanged': True,
              'new_model_loads': 0, 'new_detector_forwards': 0,
              'new_registration_runs': 0, 'new_training_updates': 0,
              'scope': 'Package integrity and retained-result consistency, not physical identity or generalization.'}
    if args.report:
        need(not args.report.exists(), 'Preserve existing validation report')
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
