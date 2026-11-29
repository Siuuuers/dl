#!/usr/bin/env python3
"""Run the unchanged R76 native CPU guard against the staged R77 seed-47 plan."""
import argparse
import json
from pathlib import Path

import run_branch_schedule_r77 as study


def run(root, work):
    saved_source = study.read(work / 'source.json')
    study.need(saved_source == study.source_identity(root, saved_source['commit'], saved_source['driver_sha256']),
               'Staged source identity differs')
    guard = study.load_private('_r77_frozen_r76_cpu_guard', root / 'scripts/check_branch_schedule_r76.py')
    guard.study = study.ENGINE
    result = guard.run(root, work)
    study.need(result['schema'] == 'branch-schedule-r76-cpu-guard-v1', 'Native guard schema differs')
    result.update({
        'schema': 'branch-schedule-r77-cpu-guard-v1',
        'reused_guard_schema': 'branch-schedule-r76-cpu-guard-v1',
        'guard_fixture_seed': 46, 'training_seed': 47,
        'plan_sha256': study.sha(work / 'plan.json'), 'source_sha256_file': study.sha(work / 'source.json'),
        'replication': study.replication(),
    })
    for name in ('run_branch_schedule_r77.py', 'check_branch_schedule_r77.py'):
        result['source_sha256'][name] = study.sha(root / 'scripts' / name)
    result['limits'].append('The fixed seed-46 guard fixture validates unchanged implementation behavior; seed-47 training runs separately.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root.resolve(), args.work.resolve())
    study.frozen(args.output, study.encoded(result))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
