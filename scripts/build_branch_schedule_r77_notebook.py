#!/usr/bin/env python3
"""Build the four-cell R77 seed-47 replication from a published immutable pin."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import build_branch_schedule_r76_notebook as parent
import run_branch_schedule_r77 as study

SPARSE = [*parent.SPARSE, '/' + study.PROTOCOL_PATH]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Frozen notebook template differs: ' + old)
    return text.replace(old, new, 1)


def build(commit, driver_sha):
    notebook = parent.build(commit, driver_sha)
    code = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    study.need(len(code) == 4, 'Expected four code cells')
    first = ''.join(code[0]['source'])
    for old, new in (
        ('BAOMAI_BRANCH_SCHEDULE_BASE', 'BAOMAI_BRANCH_REPLICATION_BASE'),
        ('/content/baomai-branch-schedule-r76', '/content/baomai-branch-schedule-r77'),
        ('scripts/run_branch_schedule_r76.py', 'scripts/run_branch_schedule_r77.py'),
        (repr(parent.SPARSE), repr(SPARSE)),
    ):
        first = replace_once(first, old, new)
    code[0]['source'] = first.splitlines(keepends=True)
    code[2]['source'] = replace_once(''.join(code[2]['source']), 'scripts/check_branch_schedule_r76.py',
                                    'scripts/check_branch_schedule_r77.py').splitlines(keepends=True)
    code[3]['source'] = replace_once(''.join(code[3]['source']), 'baomai-branch-schedule-r76-upload.zip',
                                    'baomai-branch-schedule-r77-upload.zip').splitlines(keepends=True)
    notebook['cells'][0]['source'] = [
        '# R77: repeat the branch-weight comparison at seed 47\n\n',
        '**Choose a GPU runtime, then Run all.** This is one additional predeclared paired seed. ',
        'It repeats the two R76 arms without a new loss, architecture, annotation, or threshold. No accuracy gain is assumed.\n\n',
        'Both arms start afresh from the same fixed supplied epoch-173 model and use the exact PR158 reviewed labels: ',
        '137 training photographs and 3,784 fronts. The native one-to-many weight decreases from 0.8 to 0.1; ',
        'the candidate retains 0.8. The one-to-one weight is its complement. All other training settings are identical.\n\n',
        'Relative to R76, only the training seed changes from 46 to 47. Seed 47 is shared within this pair; ',
        'the initializer stays fixed across arms and seeds. Evaluation retains the established one-to-many path.\n\n',
        'The pinned native head detaches the one-to-one backbone inputs, so the intervention changes backbone/one-to-many ',
        'gradient scale and one-to-one-head emphasis. Equal weight sums do not imply equal gradient norms. ',
        'This experiment does not test a proposed conflict between box and corner gradients.\n',
    ]
    for entry in notebook['cells'][1:]:
        if entry['cell_type'] != 'markdown':
            continue
        text = ''.join(entry['source']).replace('BAOMAI_BRANCH_SCHEDULE_BASE', 'BAOMAI_BRANCH_REPLICATION_BASE')
        text = text.replace('with seed 46,', 'with the predeclared training seed 47,')
        text = text.replace('It makes no optimizer update.',
                            'Its unchanged diagnostic fixture uses seed 46, separately from training seed 47. It makes no optimizer update.')
        text = text.replace('A useful change here still\nneeds confirmation on independent captures and a second training seed.',
                            'This adds only one paired seed to R76. Two paired seeds do not establish seed stability or generalization to new captures.')
        entry['source'] = text.splitlines(keepends=True)
    notebook['metadata'].update({
        'experiment': 'paired_branch_schedule_r77', 'replication_of': 'paired_branch_schedule_r76',
        'training_seed': 47, 'guard_fixture_seed': 46, 'status': 'prepared-not-executed',
        'results_available': False, 'protocol_schema': 'branch-schedule-r77-protocol-v1',
    })
    for entry in code:
        study.need(entry.get('execution_count') is None and not entry.get('outputs'), 'Notebook must remain unexecuted')
        compile(''.join(entry['source']), 'r77-notebook-cell', 'exec')
    study.need('a second training seed' not in ''.join(''.join(c['source']) for c in notebook['cells']),
               'Stale first-seed interpretation remains')
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = study.source_files(root)
    files.update(study.FROZEN_SOURCE_SHA256)
    files[study.PROTOCOL_PATH] = study.sha(root / study.PROTOCOL_PATH)
    for relative, expected in files.items():
        payload = subprocess.check_output(['git', 'show', args.source_commit + ':' + relative], cwd=root)
        study.need(hashlib.sha256(payload).hexdigest() == expected, 'Published source does not match: ' + relative)
    driver = study.sha(root / 'scripts/run_branch_schedule_r77.py')
    notebook = build(args.source_commit, driver)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + '\n')
    print(json.dumps({'path': str(args.output), 'source_commit': args.source_commit, 'driver_sha256': driver,
                      'status': 'prepared-not-executed', 'training_seed': 47}))


if __name__ == '__main__':
    main()
