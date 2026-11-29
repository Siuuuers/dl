#!/usr/bin/env python3
"""No-tensor R77 source, archive, adapter and notebook prepublication checks."""
import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import build_branch_schedule_r77_notebook as builder
import run_branch_schedule_r76 as parent
import run_branch_schedule_r77 as study
from pose_checkpoint import PINNED_TRAINER_DEFAULTS, check_training_settings


def rejects(function, fragment):
    try:
        function()
    except (RuntimeError, ValueError) as error:
        study.need(fragment in str(error), 'Unexpected rejection: ' + str(error))
        return str(error)
    raise RuntimeError('Expected rejection did not occur: ' + fragment)


def validate(root, cache, command):
    checks = {}
    study.check_frozen_sources(root)
    study.need(parent.RECIPE_ID == study.PARENT_RECIPE_ID and parent.PREFIX.endswith('r76'),
               'Ordinary R76 module was modified')
    checks['frozen_parent_sources_and_isolated_module'] = True
    checks['recipe_delta'] = study.recipe_delta()
    protocol = study.protocol()
    study.need(study.read(root / study.PROTOCOL_PATH) == protocol, 'Saved protocol differs')
    parent_protocol = parent.protocol()
    allowed = {'schema', 'recipe', 'recipe_settings', 'interpretation', 'replication'}
    changes = {key for key in set(protocol) | set(parent_protocol) if protocol.get(key) != parent_protocol.get(key)}
    study.need(changes == allowed, 'Undeclared protocol difference')
    study.need(protocol['arms'] == parent_protocol['arms'] and protocol['evaluation'] == parent_protocol['evaluation'],
               'Schedules or evaluation rules differ')
    checks['protocol_changed_fields'] = sorted(changes)
    checks['arm_epoch_schedules_equal'] = sum(len(value['epochs']) for value in protocol['arms'].values())
    for name in ('prepare', 'verify_stage', 'references', 'verify_arm', 'score', 'evaluate', 'verify_result', 'main'):
        study.need(getattr(study, name).__code__.co_code == getattr(parent, name).__code__.co_code,
                   'Frozen execution body differs: ' + name)
    study.need(study._base_train.__code__.co_code == parent.train.__code__.co_code, 'Frozen training body differs')
    checks['frozen_native_bodies_reused'] = ['prepare', 'verify_stage', 'references', 'verify_arm', 'score',
                                           'train', 'evaluate', 'verify_result', 'main']

    original = parent.archived_plan(cache)
    study.need(study.archived_plan(cache) == original, 'Archived seed-46 plan adaptation changed input')
    old_plan = parent.plan_from_inputs(root, cache)
    plan = study.plan_from_inputs(root, cache)
    for key in ('roles', 'counts', 'initial_model', 'budget_per_arm', 'references', 'PR158_archive_sha256',
                'PR158_plan_sha256', 'r73_manifest_sha256', 'annotation_values_modified',
                'final_epoch_selection', 'automatic_promotion'):
        study.need(plan[key] == old_plan[key], 'Replication input differs: ' + key)
    study.need(plan['recipe'] == study.recipe_identity(study.RECIPE_ID)
               and plan['recipe_settings'] == study.get_recipe(study.RECIPE_ID)
               and plan['archived_input_recipe'] == original['recipe'], 'Execution/archive recipe distinction differs')
    budget = plan['budget_per_arm']
    study.need((budget['epochs'], budget['batches'], budget['images'], budget['steps']) == (30, 1050, 4110, 78),
               'Replication budget differs')
    checks['verified_archive'] = {'sha256': study.ARCHIVE_SHA, 'plan_sha256': study.PLAN_SHA,
                                  'archived_seed': 46, 'execution_seed': 47,
                                  'reviewed_rows_sha256': study.ROWS_SHA}
    checks['unchanged_roles_initializer_budget_and_references'] = True

    arguments = {'model': '/fixture/initializer.pt', 'data': '/fixture/data.yaml',
                 'device': '0', 'project': '/fixture/run'}
    settings = {**PINNED_TRAINER_DEFAULTS, **study.get_recipe(study.RECIPE_ID), **arguments,
                'save_dir': '/fixture/run/fit'}
    check_training_settings(settings, study.RECIPE_ID, **arguments)
    checks['wrong_training_seed_rejected'] = rejects(
        lambda: check_training_settings({**settings, 'seed': 46}, study.RECIPE_ID, **arguments),
        'training setting differs from declared recipe: seed')
    checks['changed_learning_rate_rejected'] = rejects(
        lambda: check_training_settings({**settings, 'lr0': settings['lr0'] * 2}, study.RECIPE_ID, **arguments),
        'training setting differs from declared recipe: lr0')

    sample = {'schema': 'branch-schedule-r76-result-v1', 'status': 'completed',
              'measurement': {'fixture_only': [1, 2, {'value': 0.5}]}, 'other': ['preserve']}
    before = deepcopy(sample)
    adapted = json.loads(study.encoded(sample))
    study.need(sample == before and adapted['measurement'] == sample['measurement'], 'Result values changed')
    study.need({k: v for k, v in adapted.items() if k not in {'schema', 'replication', 'reused_producer_schema'}}
               == {k: v for k, v in sample.items() if k != 'schema'}, 'Non-header result values changed')
    plain = {'schema': 'other', 'measurement': [1, 2]}
    study.need(study.encoded(plain) == parent.encoded(plain), 'Non-result serialization changed')
    checks['result_metadata_adapter_preserves_measurements_synthetic_fixture'] = True

    with TemporaryDirectory(prefix='r77-metadata-check-') as directory:
        fixture = Path(directory)
        (fixture / 'plan.json').write_bytes(b'fixture plan; not a staged training plan\n')
        (fixture / 'source.json').write_bytes(b'fixture source; not a published identity\n')
        guard = {'schema': 'branch-schedule-r77-cpu-guard-v1', 'training_seed': 47, 'guard_fixture_seed': 46,
                 'plan_sha256': study.sha(fixture / 'plan.json'), 'source_sha256_file': study.sha(fixture / 'source.json'),
                 'replication': study.replication(),
                 'source_sha256': {name: study.sha(root / 'scripts' / name)
                                   for name in ('run_branch_schedule_r77.py', 'check_branch_schedule_r77.py')}}
        (fixture / 'cpu-guard.json').write_bytes(study.encoded(guard))
        study.validate_guard(fixture)
        stale = {**guard, 'schema': 'branch-schedule-r76-cpu-guard-v1'}
        (fixture / 'cpu-guard.json').write_bytes(study.encoded(stale))
        checks['old_guard_header_rejected_synthetic_fixture'] = rejects(lambda: study.validate_guard(fixture), 'R77 native guard required')
        (fixture / 'cpu-guard.json').write_bytes(study.encoded(guard))
        (fixture / 'plan.json').write_bytes(b'changed fixture plan\n')
        checks['wrong_guard_plan_rejected_synthetic_fixture'] = rejects(lambda: study.validate_guard(fixture), 'plan/source binding differs')
        (fixture / 'training-labels-pr158.zip').write_bytes(b'changed archive fixture')
        checks['altered_archive_rejected'] = rejects(lambda: study.archived_plan(fixture), 'differs')

    driver_sha = study.sha(root / 'scripts/run_branch_schedule_r77.py')
    checks['incomplete_source_pin_rejected'] = rejects(lambda: study.source_identity(root, 'pending', driver_sha),
                                                       'Complete published source identities required')
    with patch.object(study.subprocess, 'check_output', side_effect=['a' * 40 + '\n', ' M scripts/changed.py\n']):
        checks['dirty_source_gate_rejected_synthetic_git_response'] = rejects(
            lambda: study.source_identity(root, 'a' * 40, driver_sha), 'Changed source preserved')
    notebook = builder.build('0' * 40, driver_sha)  # In-memory syntax fixture only; never saved as a runnable artifact.
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    study.need(len(cells) == 4 and all(c.get('execution_count') is None and not c.get('outputs') for c in cells),
               'Notebook execution state differs')
    text = '\n'.join(''.join(c['source']) for c in notebook['cells'])
    for required in ('scripts/run_branch_schedule_r77.py', 'scripts/check_branch_schedule_r77.py',
                     'BAOMAI_BRANCH_REPLICATION_BASE', 'training seed 47', 'diagnostic fixture uses seed 46'):
        study.need(required in text, 'Notebook contract missing: ' + required)
    for cell in cells:
        compile(''.join(cell['source']), 'r77-validation-cell', 'exec')
    checks['notebook_four_unexecuted_cells_syntax_checked_in_memory'] = True
    checks['notebook_fixture_not_a_published_or_saved_notebook'] = True
    closure = study.source_files(root)
    for name in ('run_branch_schedule_r77.py', 'check_branch_schedule_r77.py', 'build_branch_schedule_r77_notebook.py',
                 'validate_branch_schedule_r77.py', 'run_branch_schedule_r76.py', 'branch_schedule_r76.py',
                 'check_branch_schedule_r76.py', 'build_branch_schedule_r76_notebook.py', 'pose_checkpoint.py'):
        study.need('scripts/' + name in closure, 'Source closure missing: ' + name)
    checks['source_closure_files'] = len(closure)
    return {
        'schema': 'branch-schedule-r77-prepublication-validation-v1', 'status': 'passed-non-tensor-checks',
        'experiment_status': 'prepared-not-executed', 'command': command,
        'source_commit': None, 'source_pin_status': 'pending-publication',
        'driver_sha256': driver_sha, 'protocol_sha256': study.sha(root / study.PROTOCOL_PATH),
        'source_files_sha256': closure, 'checks': checks,
        'runtime': {'python': sys.version, 'torch_available': importlib.util.find_spec('torch') is not None},
        'training_executed': False, 'fresh_inference_executed': False,
        'native_tensor_guard_executed': False, 'results_available': False,
        'limits': ['This receipt validates source, plans, exact archived bytes, metadata gates and notebook syntax only.',
                   'Synthetic fixtures exercise rejection paths; they are not native loss/gradient or training results.',
                   'The published clean-checkout source gate has not been run before publication.',
                   'The actual native CPU guard, GPU resource trial, both training arms and inference must run in the pinned notebook.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True, help='Directory containing the unchanged training-labels-pr158.zip')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    command = ' '.join([sys.executable, '-B', *sys.argv])
    result = validate(study.ROOT, args.cache_dir.resolve(), command)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'], 'path': str(args.output),
                      'checks': len(result['checks']), 'training_executed': False, 'native_tensor_guard_executed': False}))


if __name__ == '__main__':
    main()
