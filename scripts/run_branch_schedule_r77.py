#!/usr/bin/env python3
"""Replicate the frozen R76 pair at seed 47 through explicit metadata adapters."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-branch-schedule-r77'
PROTOCOL_PATH = 'docs/thesis/evidence/branch-schedule-r77/protocol.json'
PARENT_COMMIT = '0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed'
FROZEN_SOURCE_SHA256 = {
    'scripts/run_branch_schedule_r76.py': '42d069c48407fe42d46fd65e8d6f95c0a04f334bc23b871fc42bcb397fa0eef8',
    'scripts/branch_schedule_r76.py': '537368c48a9398069f36e13812ac15414e85883409cd727ba63be133ef69ab3b',
    'scripts/check_branch_schedule_r76.py': '57a32cbeab572a07c78ce3a60e92096cba04bdc268ce17d217beb2b5414cbdfc',
    'scripts/build_branch_schedule_r76_notebook.py': '73c6029b339489d97bdb42851ffad3c5ef5c8ad1fdc9371050682868276ec0fc',
    'scripts/pose_checkpoint.py': 'c1311307fd49b37e60f2939c9b084bc36690c1d13b6b31b9e4c51ea9353562d4',
    'docs/thesis/evidence/branch-schedule-r76/protocol.json': '8fba5bcfdccc033bfc882c58fa8b0a3b6b5c49954e6d9c76c658bc841ac023cc',
}


def check_frozen_sources(root):
    for relative, expected_sha in FROZEN_SOURCE_SHA256.items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != expected_sha:
            raise RuntimeError('Frozen R76 source differs: ' + relative)


def load_private(name, path):
    """Load an isolated module; never rewrite or patch the ordinary R76 import."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


check_frozen_sources(ROOT)
ENGINE = load_private('_r77_frozen_r76_driver', ROOT / 'scripts/run_branch_schedule_r76.py')
from pose_checkpoint import INCREMENTAL_CONFIRMATION_RECIPE_ID, get_recipe, recipe_identity

RECIPE_ID = INCREMENTAL_CONFIRMATION_RECIPE_ID
PARENT_RECIPE_ID = ENGINE.RECIPE_ID
ARMS = ENGINE.ARMS
INITIAL_SHA, ARCHIVE_SHA, PLAN_SHA, ROWS_SHA = ENGINE.INITIAL_SHA, ENGINE.ARCHIVE_SHA, ENGINE.PLAN_SHA, ENGINE.ROWS_SHA
R73, R73_SHA = ENGINE.R73, ENGINE.R73_SHA
need, sha, read, frozen, checked, digest = ENGINE.need, ENGINE.sha, ENGINE.read, ENGINE.frozen, ENGINE.checked, ENGINE.digest
_base_protocol, _base_plan, _base_encoded = ENGINE.protocol, ENGINE.plan_from_inputs, ENGINE.encoded
_base_train = ENGINE.train


def recipe_delta():
    old, new = get_recipe(PARENT_RECIPE_ID), get_recipe(RECIPE_ID)
    need(set(old) == set(new), 'Replication recipe keys differ')
    delta = {key: {'r76': old[key], 'r77': new[key]} for key in old if old[key] != new[key]}
    need(delta == {'seed': {'r76': 46, 'r77': 47}}, 'Replication must change only the declared seed')
    return delta


def replication():
    return {
        'parent_experiment': 'branch-schedule-r76', 'parent_source_commit': PARENT_COMMIT,
        'parent_recipe': recipe_identity(PARENT_RECIPE_ID), 'training_seed': 47,
        'seed_selected_before_r77_training': True, 'new_paired_seeds': [47],
        'recipe_delta_from_r76': recipe_delta(),
        'initializer_fixed_across_arms_and_seeds': True,
        'guard_fixture_seed': 46, 'guard_fixture_is_training_or_accuracy_run': False,
        'frozen_parent_source_sha256': dict(FROZEN_SOURCE_SHA256),
    }


def protocol():
    result = _base_protocol()
    result.update({
        'schema': 'branch-schedule-r77-protocol-v1', 'replication': replication(),
        'interpretation': 'One additional predeclared paired seed replicates the R76 branch-weight contrast. '
            'The initializer is fixed; randomized training conditions change. Compare each seed within its own pair, '
            'retaining detection and corner outcomes together. Two paired seeds on repeatedly reused development '
            'photographs do not establish seed stability, gradient conflict, or new-capture generalization. '
            'There is no loss, architecture, annotation, threshold or checkpoint-selection change and no automatic promotion.',
    })
    return result


def archived_plan(cache):
    """The archived PR158 input remains the original seed-46 document, byte for byte."""
    with ZipFile(checked(cache / 'training-labels-pr158.zip', ARCHIVE_SHA)) as archive:
        payload = archive.read('plan.json')
        need(digest(payload) == PLAN_SHA, 'PR158 plan differs')
        plan = json.loads(payload)
    need(digest(_base_encoded(plan['roles']['reviewed_labels'])) == ROWS_SHA, 'Reviewed image/label inventory differs')
    need(plan['recipe_settings'] == get_recipe(PARENT_RECIPE_ID), 'Archived seed-46 recipe differs')
    need(plan['recipe'] == recipe_identity(PARENT_RECIPE_ID), 'Archived recipe identity differs')
    need(plan['initial_model']['sha256'] == INITIAL_SHA, 'Shared initializer differs')
    return plan


def plan_from_inputs(root, cache):
    result = _base_plan(root, cache)
    need(result['recipe_settings'] == get_recipe(PARENT_RECIPE_ID), 'Base plan no longer preserves the archive recipe')
    result.update({
        'schema': 'branch-schedule-r77-plan-v1', 'recipe': recipe_identity(RECIPE_ID),
        'recipe_settings': get_recipe(RECIPE_ID), 'replication': replication(),
        'archived_input_recipe': result['recipe'],
    })
    return result


def encoded(value):
    """Adapt only the frozen producer's result header; measurements remain untouched."""
    if isinstance(value, dict) and value.get('schema') == 'branch-schedule-r76-result-v1':
        need('measurement' in value and value.get('status') == 'completed', 'Unexpected result metadata')
        value = {**value, 'schema': 'branch-schedule-r77-result-v1', 'replication': replication(),
                 'reused_producer_schema': 'branch-schedule-r76-result-v1'}
    return _base_encoded(value)


def validate_guard(work):
    guard = read(work / 'cpu-guard.json')
    need(guard.get('schema') == 'branch-schedule-r77-cpu-guard-v1'
         and guard.get('training_seed') == 47 and guard.get('guard_fixture_seed') == 46,
         'R77 native guard required; an earlier run is not interchangeable')
    need(guard.get('plan_sha256') == sha(work / 'plan.json')
         and guard.get('source_sha256_file') == sha(work / 'source.json'), 'Native guard plan/source binding differs')
    need(guard.get('replication') == replication(), 'Native guard replication metadata differs')
    for name in ('run_branch_schedule_r77.py', 'check_branch_schedule_r77.py'):
        need(guard.get('source_sha256', {}).get(name) == sha(ROOT / 'scripts' / name), 'R77 guard source differs: ' + name)
    return guard


def train(root, work, arm, trial=False):
    validate_guard(work)
    return _base_train(root, work, arm, trial)


def source_files(root):
    # Dynamic imports are explicit roots; ordinary local imports are then followed recursively.
    pending = {Path(__file__).name, 'check_branch_schedule_r77.py', 'build_branch_schedule_r77_notebook.py',
               'validate_branch_schedule_r77.py', 'run_branch_schedule_r76.py', 'branch_schedule_r76.py',
               'check_branch_schedule_r76.py', 'build_branch_schedule_r76_notebook.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file(), 'Missing source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                candidate = module.split('.')[0] + '.py'
                if (root / 'scripts' / candidate).is_file():
                    pending.add(candidate)
    return {'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)}


def source_identity(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch('[0-9a-f]{40}', commit or '')
         and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Complete published source identities required')
    need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == commit, 'Wrong source commit')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(),
         'Changed source preserved; use fresh pinned checkout')
    checked(Path(__file__), driver_sha)
    check_frozen_sources(root)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    files = source_files(root)
    for path in [root / PROTOCOL_PATH, root / 'docs/thesis/evidence/branch-schedule-r76/protocol.json',
                 root / R73 / 'manifest.json', *sorted((root / R73 / 'labels').glob('*.txt'))]:
        files[str(path.relative_to(root))] = sha(path)
    return {'commit': commit, 'driver_sha256': driver_sha, 'files_sha256': files,
            'experiment': 'branch-schedule-r77', 'replication': replication()}


# These are the complete adapters. Training, assignment, criterion, evaluation,
# staging, consumed-tensor gates, receipts and result replay retain frozen bodies.
ADAPTER_NAMES = ('PREFIX', 'RECIPE_ID', 'PROTOCOL_PATH', 'protocol', 'archived_plan',
                 'plan_from_inputs', 'encoded', 'source_files', 'source_identity', 'train')
for _name in ADAPTER_NAMES:
    setattr(ENGINE, _name, globals()[_name])
for _name in ('prepare', 'verify_stage', 'references', 'verify_arm', 'score',
              'evaluate', 'verify_result', 'main', 'expected'):
    globals()[_name] = getattr(ENGINE, _name)


if __name__ == '__main__':
    main()
