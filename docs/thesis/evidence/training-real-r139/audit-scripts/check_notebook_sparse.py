"""Execute the notebook's sparse-source contract in a separate clean worktree."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path('/workspace/scratch/07941ed53701')
REPO = BASE / 'dl'
NOTEBOOK = BASE / 'working/r139-audit/baomai_training_real_r139.ipynb'
ARCHIVE = BASE / 'r139-input-cache/archive/baomai-additional-front-pilot-r47-results.zip'
PYTHON = BASE / 'r139-venv/bin/python'
parser = argparse.ArgumentParser()
parser.add_argument('--source-commit', default='693fc8e27d4141d298576c9cb9a2bc1e3e4fbfa0')
parser.add_argument('--output', type=Path)
args = parser.parse_args()
COMMIT = args.source_commit
WORKTREE = BASE / ('working/r139-audit/notebook-source-smoke' +
                   ('' if COMMIT.startswith('693fc8e') else '-' + COMMIT[:10]))
ENV = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'GIT_LFS_SKIP_SMUDGE': '1'}

def run(arguments, cwd=None):
    return subprocess.check_output(list(map(str, arguments)), cwd=cwd, env=ENV,
                                   stderr=subprocess.STDOUT, text=True)

notebook = json.loads(NOTEBOOK.read_text())
setup = ast.parse(''.join(notebook['cells'][2]['source']))
sparse = next(ast.literal_eval(node.value) for node in setup.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'SPARSE' for t in node.targets))
if not WORKTREE.exists():
    run(['git', 'worktree', 'add', '--no-checkout', '--detach', WORKTREE, COMMIT], REPO)
run(['git', 'sparse-checkout', 'init', '--no-cone'], WORKTREE)
run(['git', 'sparse-checkout', 'set', *sparse], WORKTREE)
run(['git', 'checkout', '--detach', COMMIT], WORKTREE)
if run(['git', 'rev-parse', 'HEAD'], WORKTREE).strip() != COMMIT:
    raise RuntimeError('Source commit mismatch')
if run(['git', 'status', '--porcelain', '--untracked-files=all'], WORKTREE):
    raise RuntimeError('Worktree not clean')
driver = WORKTREE / 'scripts/run_training_real_r139.py'
driver_sha = hashlib.sha256(driver.read_bytes()).hexdigest()
source = json.loads(run([PYTHON, '-B', driver, 'source-check', '--root', WORKTREE,
                        '--source-revision', COMMIT, '--script-sha256', driver_sha]))
payload = run([PYTHON, '-B', '-c',
    "import json,sys; from pathlib import Path; "
    "sys.path.insert(0,str(Path(sys.argv[1])/'scripts')); "
    "import real_front_data_r139 as m; "
    "plan,labels,provenance=m.label_plan(Path(sys.argv[1]),Path(sys.argv[2])); "
    "print(json.dumps({'counts':plan['counts'],'schedule_sha256':plan['slot_schedule']['sha256'],"
    "'source':plan['source'],'source_files':len(plan['source_files_sha256'])}))",
    WORKTREE, ARCHIVE])
plan = json.loads(payload)
if run(['git', 'status', '--porcelain', '--untracked-files=all'], WORKTREE):
    raise RuntimeError('Source check or planning changed source files')
report = {'schema': 'r139-notebook-source-smoke-v1', 'status': 'pass',
          'notebook_sha256': hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
          'source_commit': COMMIT, 'driver_sha256': driver_sha,
          'sparse_patterns': sparse, 'source_contract_sha256': hashlib.sha256(
              json.dumps(source, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
          'label_plan': plan, 'native_model_forwards': 0, 'optimizer_updates': 0,
          'gpu_execution': False, 'source_worktree_clean_after': True}
out = args.output or BASE / ('working/r139-audit/notebook-source-smoke-' + COMMIT[:10] + '.json')
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
