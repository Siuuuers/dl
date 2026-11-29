#!/usr/bin/env python3
"""Independent R77 adapter/identity review; intentionally requires no tensor runtime."""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path('/workspace/scratch/feca962dcc27/dl')
ARCHIVE = Path('/workspace/scratch/feca962dcc27/r76-return/evidence')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'scripts'))
import run_branch_schedule_r76 as parent
import run_branch_schedule_r77 as study
import build_branch_schedule_r77_notebook as builder
from pose_checkpoint import get_recipe


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def rejection(function, fragment):
    try:
        function()
    except (RuntimeError, ValueError) as error:
        require(fragment in str(error), 'Unexpected rejection: ' + str(error))
        return str(error)
    raise RuntimeError('No rejection: ' + fragment)


def main():
    checks = {}
    old_sources = parent.source_files(ROOT)
    for name, identity in old_sources.items():
        require(identity == digest(ARCHIVE / 'source' / name), 'Parent dependency changed: ' + name)
    checks['all_96_parent_source_files_match_verified_r76_return_bytes'] = len(old_sources) == 96
    require(study.ENGINE is not parent, 'Ordinary parent module was reused')
    require(parent.RECIPE_ID == study.PARENT_RECIPE_ID, 'Ordinary parent recipe mutated')
    require(study._base_train.__globals__ is study.ENGINE.__dict__, 'Training globals differ')
    require(study._base_train.__globals__['RECIPE_ID'] == study.RECIPE_ID, 'Actual training recipe is not R77')
    require(study.ENGINE.train is study.train, 'Main entry point does not call guarded wrapper')
    checks['private_module_isolation_and_actual_training_recipe_binding'] = True

    old_recipe = get_recipe(study.PARENT_RECIPE_ID)
    new_recipe = get_recipe(study.RECIPE_ID)
    delta = {k: [old_recipe.get(k), new_recipe.get(k)] for k in old_recipe.keys() | new_recipe.keys()
             if old_recipe.get(k) != new_recipe.get(k)}
    require(delta == {'seed': [46, 47]}, 'Scientific recipe difference exceeds seed')
    checks['recipe_delta'] = delta
    cache = ARCHIVE / 'inputs'
    require(digest(cache / 'training-labels-pr158.zip') == study.ARCHIVE_SHA, 'Archived ZIP bytes differ')
    with ZipFile(cache / 'training-labels-pr158.zip') as archive:
        original_bytes = archive.read('plan.json')
        original = json.loads(original_bytes)
        require(hashlib.sha256(original_bytes).hexdigest() == study.PLAN_SHA, 'Raw original plan bytes differ')
        require(study.archived_plan(cache) == original, 'Archive adapter mutates original input')
        labels = {}
        for row in original['roles']['reviewed_labels']:
            raw = archive.read('source/' + row['label_source'])
            require(hashlib.sha256(raw).hexdigest() == row['label_sha256'], 'Label bytes differ')
            values = [list(map(float, line.split())) for line in raw.decode().splitlines() if line.strip()]
            count = labels.setdefault(row['split'], {'images': 0, 'fronts': 0, 'empty_images': 0})
            count['images'] += 1
            count['fronts'] += len(values)
            count['empty_images'] += int(not values)
    require(labels['train'] == {'images': 137, 'fronts': 3784, 'empty_images': 13}, 'Training labels differ')
    require(labels['val'] == {'images': 20, 'fronts': 664, 'empty_images': 3}, 'Trainer validation labels differ')
    checks['independently_counted_exact_archived_labels'] = labels

    previous_plan = parent.plan_from_inputs(ROOT, cache)
    plan = study.plan_from_inputs(ROOT, cache)
    expected_changed = {'schema', 'protocol', 'recipe', 'recipe_settings', 'interpretation',
                        'replication', 'archived_input_recipe'}
    changes = {k for k in previous_plan.keys() | plan.keys() if previous_plan.get(k) != plan.get(k)}
    require(changes == expected_changed, 'Unexpected execution-plan change')
    require(plan['archived_input_recipe'] == original['recipe'], 'Original recipe identity lost')
    require(plan['recipe_settings'] == new_recipe and original['recipe_settings'] == old_recipe,
            'Input/execution recipes conflated')
    require(plan['roles']['native_decay'] == plan['roles']['constant_many'] == original['roles']['reviewed_labels'],
            'Paired inventories differ')
    checks['execution_plan_changed_fields'] = sorted(changes)
    checks['frozen_inputs_budget_references_and_initializer_unchanged'] = True
    checks['execution_plan_sha256'] = hashlib.sha256(study.encoded(plan)).hexdigest()

    protocol = study.protocol()
    require(protocol == study.read(ROOT / study.PROTOCOL_PATH), 'Saved protocol differs')
    require(protocol['evaluation'] == parent.protocol()['evaluation'], 'Evaluation protocol changed')
    schedule_checks = 0
    for arm in ('native_decay', 'constant_many'):
        for epoch, row in enumerate(protocol['arms'][arm]['epochs'], start=1):
            # Reconstruct the same epoch indexing without invoking the schedule helper.
            final = 0.1 if arm == 'native_decay' else 0.8
            weight = 0.8 + (final - 0.8) * (epoch - 1) / 29
            require(row == parent.protocol()['arms'][arm]['epochs'][epoch-1], 'R76 schedule changed')
            # Exact representation is already checked against frozen parent; arithmetic below uses a tolerance.
            require(abs(row['one2many'] - weight) < 1e-14 and abs(row['one2one'] - (1-weight)) < 1e-14,
                    'Independent schedule arithmetic differs')
            schedule_checks += 1
    checks['independent_schedule_records'] = schedule_checks

    sample = {'schema': 'branch-schedule-r76-result-v1', 'status': 'completed',
              'measurement': {'fixture_only': {'value': 0.5}}, 'model_sha256': {'fixture_only': 'unchanged'}}
    before = deepcopy(sample)
    result = json.loads(study.encoded(sample))
    require(sample == before and result['measurement'] == sample['measurement']
            and result['model_sha256'] == sample['model_sha256'], 'Measurement serialization changed')
    require(result['schema'] == 'branch-schedule-r77-result-v1', 'Result schema unchanged')
    checks['metadata_only_result_adapter_synthetic_fixture'] = True

    with TemporaryDirectory(prefix='r77-independent-metadata-') as directory:
        work = Path(directory)
        (work / 'plan.json').write_bytes(b'explicit metadata-only plan fixture\n')
        (work / 'source.json').write_bytes(b'explicit metadata-only source fixture\n')
        guard = {'schema': 'branch-schedule-r77-cpu-guard-v1', 'training_seed': 47, 'guard_fixture_seed': 46,
                 'plan_sha256': digest(work / 'plan.json'), 'source_sha256_file': digest(work / 'source.json'),
                 'replication': study.replication(),
                 'source_sha256': {n: digest(ROOT / 'scripts' / n)
                                   for n in ('run_branch_schedule_r77.py', 'check_branch_schedule_r77.py')}}
        def install(value):
            (work / 'cpu-guard.json').write_bytes(study.encoded(value))
        install(guard)
        study.validate_guard(work)
        failures = {}
        for key, bad, fragment in [('schema', 'branch-schedule-r76-cpu-guard-v1', 'R77 native guard required'),
                                   ('training_seed', 46, 'R77 native guard required'),
                                   ('guard_fixture_seed', 47, 'R77 native guard required'),
                                   ('plan_sha256', '0'*64, 'plan/source binding differs'),
                                   ('source_sha256_file', '0'*64, 'plan/source binding differs')]:
            install({**guard, key: bad})
            failures[key] = rejection(lambda: study.validate_guard(work), fragment)
        bad = deepcopy(guard)
        bad['source_sha256']['run_branch_schedule_r77.py'] = '0'*64
        install(bad)
        failures['driver_hash'] = rejection(lambda: study.validate_guard(work), 'guard source differs')
        checks['metadata_guard_rejections_synthetic_only'] = failures
        install(guard)
        with patch.object(study, '_base_train', return_value='delegation-only-fixture') as delegated:
            require(study.train(ROOT, work, 'native_decay', False) == 'delegation-only-fixture', 'Training delegate differs')
            delegated.assert_called_once_with(ROOT, work, 'native_decay', False)
        checks['guarded_training_wrapper_delegates_unchanged_arguments_synthetic_only'] = True

    closure = study.source_files(ROOT)
    require(set(old_sources).issubset(closure), 'R77 closure omits parent dependencies')
    for name in ('run_branch_schedule_r77.py', 'check_branch_schedule_r77.py',
                 'build_branch_schedule_r77_notebook.py', 'validate_branch_schedule_r77.py'):
        require('scripts/' + name in closure, 'R77 source missing from closure')
        ast.parse((ROOT / 'scripts' / name).read_text())
    checks['source_closure_files'] = len(closure)
    driver_sha = digest(ROOT / 'scripts/run_branch_schedule_r77.py')
    notebook = builder.build('0' * 40, driver_sha)  # In-memory syntax fixture, never saved as a runnable notebook.
    cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    require(len(cells) == 4, 'Unexpected notebook cell count')
    for cell in cells:
        require(cell.get('execution_count') is None and not cell.get('outputs'), 'Notebook is executed')
        compile(''.join(cell['source']), 'independent-r77-notebook-syntax', 'exec')
    code = '\n'.join(''.join(c['source']) for c in cells)
    require('scripts/run_branch_schedule_r77.py' in code and 'scripts/check_branch_schedule_r77.py' in code,
            'Notebook calls wrong driver/guard')
    require('BAOMAI_BRANCH_REPLICATION_BASE' in code and '/content/baomai-branch-schedule-r77' in code,
            'Notebook reuses old work directory')
    require('"trial"' in code and '"native_decay"' in code and '"constant_many"' in code
            and '"evaluate"' in code and '"verify"' in code, 'Notebook omits required stage')
    require('/' + study.PROTOCOL_PATH in builder.SPARSE
            and '/docs/thesis/evidence/branch-schedule-r76/protocol.json' in builder.SPARSE,
            'Sparse checkout omits new/parent protocol')
    checks['notebook_four_unexecuted_cells_and_run_paths_syntax_only_not_saved'] = True
    checks['incomplete_pin_rejected'] = rejection(
        lambda: study.source_identity(ROOT, 'pending', driver_sha), 'Complete published source identities required')
    require('torch' not in sys.modules, 'Unexpected tensor runtime import')

    receipt = {'schema': 'branch-schedule-r77-independent-contract-review-v1',
               'status': 'passed-non-tensor-independent-review', 'reviewer': 'diagnostic_audit',
               'reviewed_utc': datetime.now(timezone.utc).isoformat(),
               'experiment_status': 'prepared-not-executed', 'source_commit': None,
               'source_pin_status': 'pending-publication', 'frozen_parent_commit': study.PARENT_COMMIT,
               'driver_sha256': driver_sha, 'protocol_sha256': digest(ROOT / study.PROTOCOL_PATH),
               'source_files_sha256': closure, 'frozen_parent_source_sha256': old_sources,
               'checks': checks, 'issues': [],
               'runtime': {'python': sys.version, 'torch_available': importlib.util.find_spec('torch') is not None,
                           'torch_imported': False},
               'training_executed': False, 'fresh_inference_executed': False,
               'native_tensor_guard_executed': False, 'results_available': False,
               'interpretation': 'R77 implements a second paired training seed with unchanged R76 scientific treatment and evaluation. '
                                 'The seed-46 archive remains immutable; only the declared training recipe seed becomes 47. '
                                 'The native CPU guard keeps its seed-46 implementation fixture and must execute in the pinned notebook.',
               'limits': ['This independent review checks code, actual archived bytes, plans, schedule arithmetic and synthetic metadata rejection paths.',
                          'No tensor loss, gradient, GPU resource trial, training or inference was executed in this environment.',
                          'The real clean-checkout published-source gate must be checked after publication; this review contains no fabricated source pin.',
                          'The unchanged trainer and final native guard remain runtime gates, not completed R77 experiment evidence.'],
               'review_script': {'path': str(Path(__file__).resolve()), 'sha256': digest(Path(__file__))}}
    out = ROOT / 'docs/thesis/evidence/branch-schedule-r77/independent-contract-review.json'
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': receipt['status'], 'path': str(out), 'sha256': digest(out),
                      'checks': len(checks), 'training_executed': False, 'native_tensor_guard_executed': False}, indent=2))


if __name__ == '__main__':
    main()
