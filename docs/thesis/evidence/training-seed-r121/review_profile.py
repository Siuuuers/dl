#!/usr/bin/env python3
"""Check fixed-profile compatibility and optional replay of the archived pair."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument('--legacy-revision', default='38c11f1f581649523dd9f0cee2c19727180aa8ec')
    parser.add_argument('--returned-evaluation', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'scripts'))
    import run_training_labels_r113 as runner
    import build_training_seed_r121_notebook as notebook

    def previous(path):
        return subprocess.check_output(['git', 'show', args.legacy_revision + ':' + path], cwd=root)

    legacy_bytes = previous('docs/thesis/evidence/training-labels-r113/protocol.json')
    legacy = json.loads(legacy_bytes)
    require(runner.PROFILE == 'r113' and runner.protocol() == legacy, 'Legacy default protocol changed')
    require(runner.encoded(runner.protocol()) == legacy_bytes, 'Legacy canonical protocol bytes changed')
    original_ast = ast.parse(previous('scripts/run_training_labels_r113.py'))
    current_ast = ast.parse((root / 'scripts/run_training_labels_r113.py').read_text())
    preserved = ['expected_budget', 'consumed_trace', 'verify_trace_pair', 'verify_role_inputs', 'verify_pair']
    for name in preserved:
        old = next(x for x in original_ast.body if isinstance(x, ast.FunctionDef) and x.name == name)
        new = next(x for x in current_ast.body if isinstance(x, ast.FunctionDef) and x.name == name)
        require(ast.dump(old) == ast.dump(new), 'Paired execution check changed: ' + name)
    old_trainer = next(x for x in ast.walk(original_ast) if isinstance(x, ast.ClassDef) and x.name == 'Trainer')
    new_trainer = next(x for x in ast.walk(current_ast) if isinstance(x, ast.ClassDef) and x.name == 'Trainer')
    require(ast.dump(old_trainer) == ast.dump(new_trainer), 'Native training treatment changed')

    runner.configure_profile('r121-seed47')
    new_protocol = runner.protocol()
    require(json.loads((root / runner.PROTOCOL_PATH).read_text()) == new_protocol, 'Published new protocol differs')
    differences = {key: [legacy['recipe'].get(key), runner.recipe().get(key)]
                   for key in legacy['recipe'].keys() | runner.recipe().keys()
                   if legacy['recipe'].get(key) != runner.recipe().get(key)}
    require(differences == {'seed': [46, 47]}, 'More than the seed changed')
    require(runner.expected_budget() == legacy['per_arm_budget'], 'Training budget changed')
    gold, sources = runner.references_and_sources(root)
    require(list(gold) == ['r116', 'r111'], 'Reference inventory changed')
    require(new_protocol['evaluation']['primary_reference'] == 'r116'
            and new_protocol['evaluation']['replication_reference'] == 'r111', 'Reference purposes differ')
    source_closure = runner.local_source_files(root)
    driver_sha = hashlib.sha256((root / notebook.DRIVER).read_bytes()).hexdigest()
    built = notebook.build('0' * 40, driver_sha, template=True)
    code = [cell for cell in built['cells'] if cell['cell_type'] == 'code']
    require(len(code) == 4, 'Notebook code-cell count differs')
    for index, cell in enumerate(code, 1):
        compile(''.join(cell['source']), '<seed47-cell-' + str(index) + '>', 'exec')
    try:
        exec(compile(''.join(code[0]['source']), '<template-stop>', 'exec'), {})
    except RuntimeError as error:
        require('Unreleased authoring template' in str(error), 'Unexpected template failure')
    else:
        raise ValueError('Authoring template did not stop before external work')

    with tempfile.TemporaryDirectory(prefix='r121-package-review-') as directory:
        packaging = runner.package_fixture(Path(directory))

    replay = None
    if args.returned_evaluation:
        folder = args.returned_evaluation.resolve()
        saved = runner.load_gzip(folder / 'native-predictions.json.gz')
        old_measurement = json.loads((folder / 'summary.json').read_text())['measurement']
        runner.configure_profile('r113')
        legacy_measurement, legacy_details = runner.score_outputs(root, saved['predictions'], saved['anchor_ids'])
        require(legacy_measurement == old_measurement, 'Legacy archived scoring changed')
        runner.configure_profile('r121-seed47')
        measurement, details = runner.score_outputs(root, saved['predictions'], saved['anchor_ids'])
        amended = json.loads((root / 'docs/thesis/evidence/annotation-assignment-r116/reference/replay/amended-measurements.json').read_text())
        for section in ('references', 'paired_changes'):
            require(measurement[section]['r111'] == legacy_measurement[section]['r111'], 'Replication scoring changed')
            require(measurement[section]['r116'] == amended[section]['r116'], 'Current-reference scoring changed')
        require(details['predictions'] == legacy_details['predictions'], 'Reference choice changed predictions')
        replay = {'archived_seed': 46, 'legacy_reference_exact': True, 'current_reference_exact': True,
                  'unchanged_predictions': True, 'detector_forwards': 0, 'optimizer_updates': 0}

    runner.configure_profile('r113')
    require(runner.protocol() == legacy, 'Reset failed to restore legacy protocol')
    print(json.dumps({'schema': 'training-seed-r121-profile-review-v1', 'status': 'passed',
        'legacy_revision': args.legacy_revision, 'driver_sha256': driver_sha,
        'legacy_protocol_exact': True, 'legacy_protocol_bytes_exact': True,
        'legacy_protocol_sha256': hashlib.sha256(legacy_bytes).hexdigest(),
        'recipe_differences': differences, 'budget_exact': True,
        'paired_checks_and_trainer_unchanged': True, 'reference_manifests': sources,
        'driver_python_dependencies': len(source_closure), 'notebook_python_dependencies': len(built['metadata']['source_files_sha256']),
        'notebook_code_cells': len(code), 'authoring_template_stops': True,
        'synthetic_packaging': packaging, 'archived_prediction_replay': replay,
        'model_loads': 0, 'detector_forwards': 0, 'optimizer_updates': 0,
        'scope': 'Source/profile, reference, saved-prediction and synthetic packaging review. No CPU/GPU prefix or measured training is claimed.'}, indent=2))


if __name__ == '__main__':
    main()
