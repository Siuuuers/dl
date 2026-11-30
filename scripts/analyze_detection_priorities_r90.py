#!/usr/bin/env python3
"""Reassess fixed recipes by misses, duplicate extras and other extras.

Replays 44 historical QFL/native rows, adds the same twelve recipes under the
accepted corrected reference, and retains both gain-pair matrices separately.
No model, new threshold, label amendment, training or scalar trade-off weight.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
PRIMARY = ('misses', 'duplicates', 'other_extras')
E = 'docs/thesis/evidence/'
R73 = 'data/reviews/fronts-2026-11-29-r73/'
FIXED_INPUTS = {
    E + 'qfl-output-review-r87/matrix.csv': 'd0bb3a2b1152995fb35c827a2c2528a267baa0cd5ae6542755619270a272f3e1',
    E + 'classification-review-r88/matrix.csv': '829572a08160087753b97595e396ba0ac21a047f45721a90391c035d6e2a4cc3',
    E + 'classification-review-r89/matrix.csv': '01d910c687517733e10fee30096e4024b54e57e30a9ee27ce5b099bb13aa5b46',
    E + 'partial-detection-r68/reference-labels.json.gz': 'e55bc4333d45fecdf8850fc713870bb49b92f2a864adcdec5becc6aaf80b7fec',
    E + 'partial-detection-r68/predictions.json.gz': 'b1b18d997fe6f24bc4e125360f95cb1b175251da08994fdd31b8b91562cc1e28',
    E + 'partial-detection-r68/union-selection.json.gz': 'bfb024f53154dcd3f2d4b3d2a8ea9736faa1c57097bf2becb6726117f8a8b8c2',
    E + 'duplicate-audit-r66/selected-original-indices.json.gz': '82e3b29eff2c036c72f972b8b7d76877c5b48c17d0e86b6331529aa4f373a5a6',
    E + 'corner-suppression-r69/predictions.json.gz': '0e490de9b9fec5e8c3d12c94b4c989c44b1827e7aff61a94cfb0b43e866fd7a7',
    E + 'corner-suppression-r69/selected-indices.json.gz': 'bfd3d836ad4a2dafd61597292a876c62ea6b5ad2fb890c9d5e11193819177012',
    R73 + 'manifest.json': '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c',
}


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = path.read_bytes()
    if path.suffix == '.csv':
        return list(csv.DictReader(io.StringIO(data.decode())))
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def replay_module(root):
    sys.path.insert(0, str(root / 'scripts'))
    name = '_r90_existing_qfl_output_replay'
    spec = importlib.util.spec_from_file_location(name, root / E / 'qfl-output-review-r87/replay.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source_files(root):
    """Exact local source closure for immutable notebook bootstrap manifests."""
    root = Path(root).resolve()
    sys.path.insert(0, str(root / 'scripts'))
    from analyze_corner_suppression_r69 import SOURCES
    for name, expected in FIXED_INPUTS.items():
        require(digest((root / name).read_bytes()) == expected, 'Frozen input differs: ' + name)
    names = set(FIXED_INPUTS)
    names.update('scripts/' + name for name in SOURCES)
    names.update(('scripts/analyze_detection_priorities_r90.py', E + 'qfl-output-review-r87/replay.py'))
    manifest = read(root / R73 / 'manifest.json')
    for identity, row in manifest['files'].items():
        name = R73 + row['path']
        data = (root / name).read_bytes()
        require(len(data) == row['bytes'] and digest(data) == row['sha256'], 'Corrected reference differs: ' + identity)
        names.add(name)
    return {name: digest((root / name).read_bytes()) for name in sorted(names)}


def normalize(row, experiment, method_key='method'):
    def value(*names):
        for name in names:
            if name in row and row[name] not in ('', None):
                return int(row[name])
        return None
    result = {'experiment': experiment, 'reference': row['reference'], 'method': row[method_key],
              'variant': row['variant'], 'fronts': value('fronts'), 'outputs': value('outputs'),
              'misses': value('missed', 'misses'), 'extras': value('extras'),
              'duplicates': value('duplicates'), 'other_extras': value('other_extras'),
              'pair_denominator': value('eligible_pairs', 'pair_denominator'),
              'pair5': value('within5', 'pair5'), 'pair10': value('within10', 'pair10'),
              'known_corner_count': value('known_corner_count'),
              'known_corner_returned': value('known_corner_returned'),
              'known5': value('known_corner_within5', 'known5'),
              'known10': value('known_corner_within10', 'known10')}
    require(all(result[k] is not None and result[k] >= 0 for k in PRIMARY), 'Missing detection count')
    require(result['extras'] == result['duplicates'] + result['other_extras'], 'Duplicate subset accounting differs')
    require(result['outputs'] == result['fronts'] - result['misses'] + result['extras'], 'Detection conservation differs')
    return result


def identity(row):
    return row['method'] + '/' + row['variant']


def dominates(a, b):
    return all(a[k] <= b[k] for k in PRIMARY) and any(a[k] < b[k] for k in PRIMARY)


def comparison(control, candidate):
    require((control['experiment'], control['reference'], control['fronts']) ==
            (candidate['experiment'], candidate['reference'], candidate['fronts']), 'Incompatible comparison')
    status = ('candidate_dominates' if dominates(candidate, control) else
              'control_dominates' if dominates(control, candidate) else
              'equal_primary_counts' if all(control[k] == candidate[k] for k in PRIMARY) else 'tradeoff')
    return {'control': identity(control), 'candidate': identity(candidate), 'relationship': status,
            'candidate_minus_control': {k: candidate[k] - control[k] for k in (*PRIMARY, 'extras')},
            'secondary': {k: {'control': control[k], 'candidate': candidate[k]}
                          for k in ('pair5', 'pair10', 'known5', 'known10', 'known_corner_returned')}}


def replay_qfl(root):
    old = replay_module(root)
    labels = read(root / E / 'partial-detection-r68/reference-labels.json.gz')
    gold = {ref: {image: old.parse_pose_labels(text, 1280, 720, ref + '/' + image)
                  for image, text in images.items()} for ref, images in labels.items()}
    reference = read(root / R73 / 'manifest.json')
    gold['r73'] = {image: old.parse_pose_labels((root / R73 / row['path']).read_text(), 1280, 720, image)
                   for image, row in reference['files'].items()}
    require(len(gold['r73']) == 20 and sum(map(len, gold['r73'].values())) == 658, 'Corrected cohort differs')
    p68 = read(root / E / 'partial-detection-r68/predictions.json.gz')
    p69 = read(root / E / 'corner-suppression-r69/predictions.json.gz')
    s68 = read(root / E / 'partial-detection-r68/union-selection.json.gz')
    s66 = read(root / E / 'duplicate-audit-r66/selected-original-indices.json.gz')
    s69 = read(root / E / 'corner-suppression-r69/selected-indices.json.gz')
    outputs, ids = {}, {}
    for method in old.METHODS:
        base = p68[method]['unchanged']
        require(base == p69[method]['unchanged'], 'Archived baseline identity differs')
        for variant in old.VARIANTS:
            key = method, variant
            if variant == 'unpaired_reflection_union':
                outputs[key] = p68[method][variant]
                ids[key] = {image: row['union_source_ids'] for image, row in s68[method].items()}
            else:
                selection = s69[method][variant] if variant == 'corner_qualified_nms_060' else s66[method][variant]
                outputs[key] = {image: [base[image][i] for i in indices] for image, indices in selection.items()}
                ids[key] = {image: [old.source_id(method, image, i) for i in indices] for image, indices in selection.items()}
                if variant in p69[method]:
                    require(outputs[key] == p69[method][variant], 'Archived selection differs')
    previous = read(root / E / 'qfl-output-review-r87/matrix.csv')
    expected = {(r['reference'], r['method'], r['variant']): r for r in previous}
    keys = list(expected) + [('r73', method, variant) for method in old.METHODS for variant in old.VARIANTS]
    rows, states = [], {}
    for ref, method, variant in keys:
        prediction = outputs[method, variant]
        measurement, _, cases = old.report(gold[ref], prediction)
        row = old.matrix_row(ref, method, variant, measurement, cases, gold[ref], prediction)
        case_map = old.enriched(ref, gold[ref], prediction, ids[method, variant], cases)
        corners = [c for s in case_map.values() for c in s['known_corner_outcomes']]
        one = [c for s in case_map.values() if s['known_corners'] == 1 for c in s['known_corner_outcomes']]
        row.update(known_corner_count=len(corners),
                   known_corner_returned=sum(c['available'] for c in corners),
                   known_corner_within5=sum(c['within5'] for c in corners),
                   known_corner_within10=sum(c['within10'] for c in corners),
                   one_known_corner_returned=sum(c['available'] for c in one),
                   one_known_corner_within5=sum(c['within5'] for c in one),
                   one_known_corner_within10=sum(c['within10'] for c in one))
        if (ref, method, variant) in expected:
            for key, value in expected[ref, method, variant].items():
                if key != 'existing_runs':
                    require(str(row[key]) == value, 'Historical QFL metric differs: ' + str((ref, method, variant, key)))
        states[ref, method, variant] = case_map
        rows.append(normalize(row, 'qfl_pr157'))
    changes = []
    for method in old.METHODS:
        baseline = states['r73', method, 'unchanged']
        for variant in old.VARIANTS:
            if variant != 'unchanged':
                changes.append({'comparison': 'within_model_rule', 'reference': 'r73', 'method': method, 'variant': variant,
                                **old.changes(baseline, states['r73', method, variant], True)})
    for variant in old.VARIANTS:
        changes.append({'comparison': 'full_recipe', 'reference': 'r73',
                        'control': 'pr157_native/unchanged', 'candidate': 'pr157_qfl/' + variant,
                        **old.changes(states['r73', 'pr157_native', 'unchanged'],
                                      states['r73', 'pr157_qfl', variant], False)})
    return rows, changes


def analyze(root):
    sources = source_files(root)
    rows, changes = replay_qfl(root)
    for seed, rev in ((46, 88), (47, 89)):
        rows.extend(normalize(row, 'classification_gain_seed' + str(seed), 'arm')
                    for row in read(root / E / f'classification-review-r{rev}/matrix.csv'))
    require(len(rows) == 104, 'Recipe inventory differs')
    groups = defaultdict(list)
    for row in rows:
        groups[row['experiment'], row['reference']].append(row)
    fronts, matched_controls, recipe_controls = [], [], []
    for (experiment, ref), group in sorted(groups.items()):
        require(len({r['fronts'] for r in group}) == 1, 'Mixed reference denominators')
        witnesses = {identity(row): [identity(other) for other in group if dominates(other, row)] for row in group}
        fronts.append({'experiment': experiment, 'reference': ref, 'recipe_count': len(group),
                       'nondominated': [identity(r) for r in group if not witnesses[identity(r)]],
                       'dominated_by': witnesses})
        methods = ('pr157_native', 'pr157_qfl') if experiment == 'qfl_pr157' else ('cls_0p5', 'cls_1p0')
        base = next(r for r in group if r['method'] == methods[0] and r['variant'] == 'unchanged')
        for variant in sorted({r['variant'] for r in group}):
            control, candidate = [next(r for r in group if r['method'] == method and r['variant'] == variant) for method in methods]
            matched_controls.append({'experiment': experiment, 'reference': ref, 'rule': variant,
                                     **comparison(control, candidate)})
        for row in group:
            if row is not base:
                recipe_controls.append({'experiment': experiment, 'reference': ref,
                                        **comparison(base, row)})
    focused_changes = next(c for c in changes if c['comparison'] == 'full_recipe'
                           and c['candidate'] == 'pr157_qfl/additional_nms_050')
    summary = {'schema': 'detection-priorities-r90-v1', 'status': 'passed',
               'objective': {'minimize': list(PRIMARY), 'extras_equal_duplicates_plus_other_extras': True,
                             'five_pixel_accuracy_is_secondary': True, 'corner_metric_veto': False,
                             'numeric_tradeoff_weights': None, 'automatic_promotion': False},
               'existing_qfl_rows_exactly_replayed': 44, 'new_corrected_reference_rows': 12,
               'classification_rows_retained': 48, 'total_recipe_rows': len(rows),
               'corrected_reference_qfl_050_vs_native_unchanged': {
                   key: focused_changes[key] for key in ('detection_gain_ids', 'detection_loss_ids',
                                                         'known_corner_threshold_change_ids')},
               'nondominated_groups': fronts, 'same_rule_paired_training_comparisons': matched_controls,
               'full_recipe_vs_unchanged_control': recipe_controls,
               'source_files_sha256': sources, 'script_sha256': digest(Path(__file__).read_bytes()),
               'model_forwards': 0, 'optimizer_updates': 0, 'new_thresholds': False,
               'annotations_changed': False, 'limits': [
                   'Pareto comparisons are descriptive on the same reused development photographs, not independent tests.',
                   'Each experiment/reference is analyzed separately. Different training cohorts and seed/runtime pairs are not pooled.',
                   'Full-recipe comparisons change training and output handling together. Same-rule contrasts separately isolate the returned training treatment.',
                   'The 0.50 and 0.60 variants are additional suppression after the existing pipeline, not a rerun of native NMS at another threshold.',
                   'Five-pixel accuracy is secondary. The unchanged five-pixel prediction-agreement filter parameter serves a different purpose.',
                   'Non-dominance is not proof of physical correctness or a deployment decision. Partial-front losses and corner outcomes remain visible.']}
    return summary, rows, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary, rows, changes = analyze(args.root.resolve())
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    files = {'matrix.csv': stream.getvalue().encode(),
             'corrected-reference-case-changes.json': encoded(changes)}
    summary['output_sha256'] = {name: digest(data) for name, data in files.items()}
    files['summary.json'] = encoded(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = args.output / name
        require(not path.exists() or path.read_bytes() == data, 'Existing result differs and is preserved: ' + str(path))
    for name, data in files.items():
        (args.output / name).write_bytes(data)
    focus = [r for r in summary['full_recipe_vs_unchanged_control'] if r['experiment'] == 'qfl_pr157'
             and r['reference'] in ('r50', 'r73') and r['candidate'] == 'pr157_qfl/additional_nms_050']
    print(json.dumps({'status': 'passed', 'rows': len(rows), 'model_forwards': 0, 'qfl_recipe_comparison': focus}))


if __name__ == '__main__':
    main()
