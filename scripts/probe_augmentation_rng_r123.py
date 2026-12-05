#!/usr/bin/env python3
"""Probe four pinned Albumentations RNG methods without importing the package.

This is a fixed, synthetic RNG-tree fixture, not an image transform, checkpoint
implementation, or reproduction of the returned Colab run. Requires NumPy only.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import platform
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'docs/thesis/evidence/training-continuation-r123/rng-probe'
VERSION = '2.0.8'
SEED = 47
PREFIX_CALLS = 11
CONTINUATION_CALLS = 8
SCHEMA = 'r123-fixed-augmentation-rng-fixture-v1'
SOURCES = {
    'composition.py': {
        'path': 'albumentations/core/composition.py',
        'class': 'BaseCompose',
        'sha256': '6c0265a1c8930de8bf68cc4a05857fa8781d3d0fca573e6a2b2b36ed24790592',
        'git_blob_sha1': '5155f74f260fcb5dc21be32bf22d09487236aa6c',
    },
    'transforms_interface.py': {
        'path': 'albumentations/core/transforms_interface.py',
        'class': 'BasicTransform',
        'sha256': '8027dab6aa3f7d2364188e7d90aeb004c6606476477fa669f36b8f9188e20167',
        'git_blob_sha1': 'f0227bb8e0543d08eba4d2cf92db39f2d304a333',
    },
}
for _source in SOURCES.values():
    _source['url'] = f"https://github.com/albumentations-team/albumentations/blob/{VERSION}/{_source['path']}"
    _source['raw_url'] = f"https://raw.githubusercontent.com/albumentations-team/albumentations/{VERSION}/{_source['path']}"
METHODS = ('set_random_seed', 'set_random_state')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return sha256(encoded(value))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def verify_source(name, data):
    spec = SOURCES[name]
    require(sha256(data) == spec['sha256'], f'{name}: SHA-256 differs from official-source pin')
    blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    require(blob == spec['git_blob_sha1'], f'{name}: Git blob differs from fetched official source')


def load_methods(source_dir, download):
    """Verify whole official files, then compile only the four named methods."""
    fetched = {}
    if download:
        for name, spec in SOURCES.items():
            with urllib.request.urlopen(spec['raw_url'], timeout=30) as response:
                data = response.read()
            verify_source(name, data)
            fetched[name] = data
        source_dir.mkdir(parents=True, exist_ok=True)
        for name, data in fetched.items():
            (source_dir / name).write_bytes(data)

    classes, provenance = [], {}
    for name in ('transforms_interface.py', 'composition.py'):
        spec = SOURCES[name]
        data = (source_dir / name).read_bytes()
        verify_source(name, data)
        source_tree = ast.parse(data, filename=spec['url'])
        cls = next(n for n in source_tree.body if isinstance(n, ast.ClassDef) and n.name == spec['class'])
        methods = [copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
        require(sorted(n.name for n in methods) == sorted(METHODS), f'{name}: method inventory differs')
        classes.append(ast.ClassDef(name=cls.name, bases=[], keywords=[], body=methods, decorator_list=[], type_params=[]))
        provenance[name] = {
            **spec, 'bytes': len(data),
            'methods': {n.name: {'first_line': n.lineno, 'last_line': n.end_lineno,
                                 'ast_sha256': sha256(ast.dump(n, include_attributes=False).encode())}
                        for n in methods},
        }
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *classes], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {'np': np, 'random': random}
    exec(compile(module, '<four-pinned-Albumentations-RNG-methods>', 'exec'), namespace)
    return namespace, provenance, ast.unparse(module) + '\n'


def fixture(namespace, shared=False):
    """Four nodes: a root, one nested composition, and two basic leaves."""
    root, nested = namespace['BaseCompose'](), namespace['BaseCompose']()
    left, right = namespace['BasicTransform'](), namespace['BasicTransform']()
    root.transforms = [nested, right]
    nested.transforms = [left]
    root.set_random_seed(SEED)
    if shared:
        # An explicit fixture choice tests that aliases survive restoration.
        # It is not a claim that default Albumentations shares these generators.
        right.set_random_state(left.random_generator, left.py_random)
    return root


def walk(root):
    seen, result = set(), []

    def visit(node, path):
        require(id(node) not in seen, 'Fixture requires a tree of distinct transform nodes')
        seen.add(id(node))
        require(type(node).__name__ in ('BaseCompose', 'BasicTransform'), 'Unsupported fixture node')
        result.append((path, node))
        for i, child in enumerate(getattr(node, 'transforms', [])):
            visit(child, f'{path}/{i}')
    visit(root, 'root')
    return result


def graph(root):
    return [{'path': path, 'class': type(node).__name__, 'seed': node.seed,
             'children': len(getattr(node, 'transforms', []))} for path, node in walk(root)]


def capture(root):
    """Capture only this fixture's two RNG fields, with object aliases intact."""
    identifiers, generators, links = {}, {}, {}
    for path, node in walk(root):
        links[path] = {}
        for field, kind in [('py_random', 'python'), ('random_generator', 'numpy')]:
            generator = getattr(node, field)
            identity = (kind, id(generator))
            if identity not in identifiers:
                token = f'{kind}_{len(identifiers)}'
                identifiers[identity] = token
                if kind == 'python':
                    require(type(generator) is random.Random, 'Unsupported Python RNG class')
                    value = {'kind': kind, 'state': generator.getstate()}
                else:
                    require(type(generator) is np.random.Generator and type(generator.bit_generator) is np.random.PCG64,
                            'Fixture supports NumPy PCG64 only')
                    value = {'kind': kind, 'bit_generator': 'PCG64', 'state': copy.deepcopy(generator.bit_generator.state)}
                generators[token] = value
            links[path][field] = identifiers[identity]
    return {'schema': SCHEMA, 'source_sha256': {k: v['sha256'] for k, v in SOURCES.items()},
            'graph': graph(root), 'generators': generators, 'links': links}


def nested_tuple(value):
    return tuple(nested_tuple(x) for x in value) if isinstance(value, (list, tuple)) else value


def materialize(item):
    if item['kind'] == 'python':
        result = random.Random(0)
        result.setstate(nested_tuple(item['state']))
        return result
    require(item['kind'] == 'numpy' and item.get('bit_generator') == 'PCG64', 'Unsupported RNG schema')
    result = np.random.Generator(np.random.PCG64(0))
    result.bit_generator.state = copy.deepcopy(item['state'])
    return result


def restore(root, saved):
    """Fixture-only restoration; directly reattach each saved generator object.

    Calling the recursive Compose setter here would collapse generator aliases.
    This routine is not a serializer for arbitrary transform configuration.
    """
    require(saved['schema'] == SCHEMA, 'Snapshot schema differs')
    require(saved['source_sha256'] == {k: v['sha256'] for k, v in SOURCES.items()}, 'Method-source schema differs')
    require(saved['graph'] == graph(root), 'Fixture transform graph/seed schema differs')
    require(set(saved['links']) == {path for path, _ in walk(root)}, 'Node links differ')
    generators = {token: materialize(item) for token, item in saved['generators'].items()}
    assignments = []
    for path, node in walk(root):
        require(set(saved['links'][path]) == {'py_random', 'random_generator'}, 'RNG field schema differs')
        for field in ('py_random', 'random_generator'):
            token = saved['links'][path][field]
            require(token in generators, 'Unknown RNG alias')
            expected = random.Random if field == 'py_random' else np.random.Generator
            require(type(generators[token]) is expected, 'RNG alias type differs')
            assignments.append((node, field, generators[token]))
    for node, field, generator in assignments:
        setattr(node, field, generator)
    require(digest(capture(root)) == digest(saved), 'Restored RNG states or alias pattern differ')


def draws(root, start, count):
    """Synthetic invocation schedule; it performs no image-transform calls."""
    rows = []
    for call in range(start, start + count):
        for index, (path, node) in enumerate(walk(root)):
            amount = 1 + (call + index) % 3
            rows.append({'call': call, 'node': path,
                         'python': [node.py_random.random().hex() for _ in range(amount)],
                         'numpy': node.random_generator.integers(0, 2 ** 31, size=amount, dtype=np.int64).tolist()})
    return rows


def alias_summary(saved):
    groups = {}
    for path, fields in saved['links'].items():
        for field, token in fields.items():
            groups.setdefault(token, []).append(f'{path}.{field}')
    return sorted(sorted(members) for members in groups.values())


def compare(expected, actual):
    require(len(expected) == len(actual), 'Synthetic trace lengths differ')
    different = [i for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
    first = different[0] if different else None
    return {'equal': not different, 'records': len(expected), 'different_records': len(different),
            'expected_sha256': digest(expected), 'actual_sha256': digest(actual),
            'first_difference': None if first is None else {'record_index': first, 'expected': expected[first], 'actual': actual[first]}}


def run_probe(namespace):
    uninterrupted = fixture(namespace)
    draws(uninterrupted, 0, PREFIX_CALLS)
    saved = capture(uninterrupted)
    # Exercise serialization, not an in-memory deepcopy-only restoration.
    portable = json.loads(encoded(saved))
    expected = draws(uninterrupted, PREFIX_CALLS, CONTINUATION_CALLS)
    variants, trajectories = {}, {'independent_uninterrupted': expected}

    fresh = fixture(namespace)
    global_python, global_numpy = random.getstate(), np.random.get_state()
    random.setstate(global_python)
    np.random.set_state(global_numpy)
    actual = draws(fresh, PREFIX_CALLS, CONTINUATION_CALLS)
    variants['fresh_same_seed_global_states_retained'] = compare(expected, actual)
    trajectories['fresh_same_seed_global_states_retained'] = actual

    top = fixture(namespace)
    root_links = portable['links']['root']
    top.set_random_state(materialize(portable['generators'][root_links['random_generator']]),
                         materialize(portable['generators'][root_links['py_random']]))
    top_snapshot = capture(top)
    actual = draws(top, PREFIX_CALLS, CONTINUATION_CALLS)
    variants['restore_top_level_via_compose_setter'] = {
        **compare(expected, actual), 'original_alias_groups': alias_summary(portable),
        'restored_alias_groups': alias_summary(top_snapshot)}
    trajectories['restore_top_level_via_compose_setter'] = actual

    full = fixture(namespace)
    restore(full, portable)
    full_snapshot = capture(full)
    actual = draws(full, PREFIX_CALLS, CONTINUATION_CALLS)
    variants['recursive_restore_independent_generators'] = {
        **compare(expected, actual), 'snapshot_equal_after_restore': digest(full_snapshot) == digest(portable),
        'alias_pattern_equal': alias_summary(full_snapshot) == alias_summary(portable)}
    trajectories['recursive_restore_independent_generators'] = actual

    shared = fixture(namespace, shared=True)
    draws(shared, 0, PREFIX_CALLS)
    shared_saved = json.loads(encoded(capture(shared)))
    shared_expected = draws(shared, PREFIX_CALLS, CONTINUATION_CALLS)
    shared_restored = fixture(namespace)  # starts unaliased; restore must recreate sharing
    restore(shared_restored, shared_saved)
    shared_snapshot = capture(shared_restored)
    shared_actual = draws(shared_restored, PREFIX_CALLS, CONTINUATION_CALLS)
    variants['recursive_restore_preserves_existing_aliases'] = {
        **compare(shared_expected, shared_actual),
        'snapshot_equal_after_restore': digest(shared_snapshot) == digest(shared_saved),
        'alias_pattern_equal': alias_summary(shared_snapshot) == alias_summary(shared_saved),
        'original_alias_groups': alias_summary(shared_saved)}
    trajectories['shared_uninterrupted'] = shared_expected
    trajectories['recursive_restore_preserves_existing_aliases'] = shared_actual

    changed = fixture(namespace)
    extra = namespace['BasicTransform']()
    extra.set_random_seed(SEED)
    changed.transforms.append(extra)
    before = digest(capture(changed))
    try:
        restore(changed, portable)
    except ValueError as error:
        graph_check = {'rejected': True, 'reason': str(error), 'no_mutation': before == digest(capture(changed))}
    else:
        raise AssertionError('Changed transform graph was incorrectly accepted')

    require(not variants['fresh_same_seed_global_states_retained']['equal'], 'Seed-reset negative control unexpectedly matched')
    require(not variants['restore_top_level_via_compose_setter']['equal'], 'Top-level restore negative control unexpectedly matched')
    for key in ['recursive_restore_independent_generators', 'recursive_restore_preserves_existing_aliases']:
        require(variants[key]['equal'] and variants[key]['snapshot_equal_after_restore'] and variants[key]['alias_pattern_equal'],
                f'{key}: continuation did not match')
    require(graph_check['no_mutation'], 'Graph rejection mutated target RNG state')
    return variants, graph_check, trajectories, {'independent': portable, 'shared_leaf_generators': shared_saved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_OUTPUT / 'sources')
    parser.add_argument('--download-source', action='store_true', help='Fetch both official files, verify pinned hashes, then save them.')
    args = parser.parse_args()
    namespace, provenance, extracted = load_methods(args.source_dir, args.download_source)
    variants, graph_check, trajectories, snapshots = run_probe(namespace)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'trajectories.json', trajectories)
    write_json(args.output / 'rng-snapshots.json', snapshots)
    (args.output / 'extracted-methods.py').write_text(extracted)
    report = {
        'schema': 'r123-exact-method-rng-probe-v1', 'status': 'passed',
        'scope': 'Four exact RNG methods extracted from official Albumentations 2.0.8; synthetic fixed tree and draw schedule only.',
        'historical_runtime_version_known': False, 'albumentations_package_imported': False,
        'native_image_transform_calls': 0, 'model_forwards': 0, 'training_updates': 0,
        'full_checkpoint_restoration_tested': False,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform()},
        'script_sha256': sha256(Path(__file__).read_bytes()),
        'sources': provenance, 'fixture_seed': SEED, 'prefix_calls': PREFIX_CALLS,
        'continuation_calls': CONTINUATION_CALLS, 'nodes': 4,
        'fixture_schema_scope': 'Named RNG fields of this fixed class/seed tree, with PCG64; no arbitrary transform configuration serializer.',
        'cases': variants, 'changed_graph_check': graph_check,
        'limitations': [
            'This does not establish the installed Albumentations version or restoration code used by PR200.',
            'The invocation schedule is synthetic; it is not the probability or call path of any image transformation.',
            'Matching RNG continuations do not certify image bytes, loader state, model state, optimizer state, or a full training continuation.',
            'No claim is made about compatibility across NumPy/Python versions or changed transform graphs.',
        ],
    }
    write_json(args.output / 'report.json', report)
    rows = ['| Controlled case | Matches uninterrupted RNG draws? |', '|---|---|']
    rows.extend(f"| `{name}` | {'Yes' if value['equal'] else 'No'} |" for name, value in variants.items())
    readme = '\n'.join([
        '# R123 controlled private-RNG continuation probe', '',
        '**Passed as an RNG-only mechanism experiment. No images, model execution or historical-run reproduction occurred.**', '',
        'The probe verifies complete official Albumentations **2.0.8** source files, then compiles only `set_random_seed` and `set_random_state` from `BaseCompose` and `BasicTransform`. Minimal class scaffolds supply a fixed four-node tree. The other package code is neither imported nor executed. Version 2.0.8 is a pinned reference; the returned Colab runtime version is not known.', '',
        '## Controlled result', '', *rows, '',
        'The seed setter creates separate generator objects recursively. The composition state setter instead propagates the supplied objects to all descendants. Therefore applying only that setter to restore the root changes the default independent-generator layout in this fixture. Direct recursive restoration reproduces each saved stream and its original aliases, including a separately declared fixture with two leaves sharing generators.', '',
        'The changed-graph negative check rejects an additional node before mutating generator fields. This is a fixture-specific schema check, not support for arbitrary Albumentations pipelines. All snapshots pass through JSON serialization before restoration.', '',
        '## Reproduce', '', 'From the repository root, with NumPy installed:', '',
        '```bash', 'python scripts/probe_augmentation_rng_r123.py', '```', '',
        'To retrieve the same official source again, add `--download-source`. Both SHA-256 and Git blob SHA-1 must match before downloaded files are used. The ordinary command is offline.', '',
        '## Retained evidence', '',
        '- [report.json](report.json): controls, runtime, source hashes, exact method locations, comparisons and limitations.',
        '- [trajectories.json](trajectories.json): every synthetic Python/NumPy draw compared.',
        '- [rng-snapshots.json](rng-snapshots.json): saved generator states and alias relationships.',
        '- [extracted-methods.py](extracted-methods.py): four compiled methods, with AST provenance in the report.',
        '- [manifest.json](manifest.json): output hashes.', '',
        '## Official reference sources', '',
        *[f"- [{name}]({spec['url']}): SHA-256 `{spec['sha256']}`; Git blob `{spec['git_blob_sha1']}`." for name, spec in SOURCES.items()], '',
        'This result supports inspecting every transform-local RNG when reviewing checkpoint continuation. It does not identify the cause of PR200\'s pixel differences, certify a general checkpoint implementation, or justify changing the original pairing gate.', '',
    ])
    (args.output / 'README.md').write_text(readme)
    names = ['README.md', 'report.json', 'trajectories.json', 'rng-snapshots.json', 'extracted-methods.py']
    write_json(args.output / 'manifest.json', {
        'schema': 'r123-rng-probe-output-manifest-v1',
        'files': {name: {'bytes': (args.output / name).stat().st_size,
                         'sha256': sha256((args.output / name).read_bytes())} for name in names},
        'official_source_sha256': {name: spec['sha256'] for name, spec in SOURCES.items()},
    })
    print(json.dumps({'status': report['status'], 'image_transform_calls': 0,
                      'cases': {k: v['equal'] for k, v in variants.items()},
                      'changed_graph_rejected': graph_check['rejected'], 'report': str(args.output / 'report.json')}, indent=2))


if __name__ == '__main__':
    main()
