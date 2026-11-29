#!/usr/bin/env python3
"""Execute the four unchanged published-pin notebook cells in one real interpreter."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

REPO = Path('/workspace/scratch/2f9af1ce5501/dl-work')
NOTEBOOK = REPO / 'notebooks/baomai_spatial_value_probe_r81.ipynb'
OUT = REPO / 'docs/thesis/evidence/spatial-value-probe-r81-return'
CONTROL = Path('/workspace/scratch/2f9af1ce5501/r81-notebook-execution')
OUT.mkdir(parents=True, exist_ok=True)
original = NOTEBOOK.read_bytes()
notebook = json.loads(original)
cells = [(index, cell) for index, cell in enumerate(notebook['cells']) if cell['cell_type'] == 'code']
assert len(cells) == 4 and all(cell['execution_count'] is None and not cell['outputs'] for _, cell in cells)
namespace = {'__name__': '__main__'}
receipt = {'schema': 'spatial-value-probe-r81-notebook-execution-v1', 'status': 'running',
    'notebook_sha256': hashlib.sha256(original).hexdigest(), 'source_commit': notebook['metadata']['source_commit'],
    'driver_sha256': notebook['metadata']['driver_sha256'], 'python_executable': sys.executable,
    'method': 'exec of each exact unchanged code-cell string, sequentially in one interpreter; real subprocess calls execute the driver. FD-level stream capture records child processes. A declared pause after cell 2 permits visual inspection before inference.',
    'environment': {key: os.environ.get(key) for key in ('PYTHONPATH','BAOMAI_SPATIAL_VALUE_DEVICE','BAOMAI_SPATIAL_VALUE_BASE','BAOMAI_SPATIAL_VALUE_CACHE')},
    'cells': [], 'training': False}

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def persist():
    (OUT / 'executed-notebook.ipynb').write_text(json.dumps(notebook, indent=1)+'\n')
    (OUT / 'notebook-execution.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')

with (OUT / 'execution.log').open('w') as combined:
    for execution_count, (index, cell) in enumerate(cells, 1):
        source = ''.join(cell['source'])
        entry = {'cell_index': index, 'execution_count': execution_count,
            'code_sha256': hashlib.sha256(source.encode()).hexdigest(), 'started_utc': utc(), 'status': 'running'}
        receipt['cells'].append(entry)
        persist()
        print('Starting actual code cell', execution_count, flush=True)
        combined.write(f'=== Actual unchanged code cell {execution_count} ===\n'); combined.flush()
        start = time.perf_counter()
        cell_path = OUT / f'cell-{execution_count}.log'
        failure = None
        with cell_path.open('w') as stream:
            sys.stdout.flush(); sys.stderr.flush()
            saved_out, saved_err = os.dup(1), os.dup(2)
            os.dup2(stream.fileno(), 1); os.dup2(stream.fileno(), 2)
            try:
                exec(compile(source, f'r81-notebook-cell-{execution_count}', 'exec'), namespace)
            except BaseException as error:
                failure = error
                traceback.print_exc()
            finally:
                sys.stdout.flush(); sys.stderr.flush()
                os.dup2(saved_out, 1); os.dup2(saved_err, 2)
                os.close(saved_out); os.close(saved_err)
        output = cell_path.read_text()
        combined.write(output); combined.flush()
        entry.update({'ended_utc': utc(), 'seconds': time.perf_counter()-start,
            'status': 'failed' if failure else 'passed', 'output_sha256': hashlib.sha256(output.encode()).hexdigest()})
        cell['execution_count'] = execution_count
        cell['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': output.splitlines(keepends=True)}]
        if failure:
            cell['outputs'].append({'output_type': 'error', 'ename': type(failure).__name__, 'evalue': str(failure), 'traceback': output.splitlines()})
            receipt['status'] = 'failed'; persist(); raise failure
        persist()
        print('Completed actual code cell', execution_count, 'in', round(entry['seconds'], 2), 'seconds', flush=True)
        if execution_count == 2:
            (CONTROL / 'ready-for-panel.json').write_text(json.dumps({'status':'prepared_before_inference','time':utc()})+'\n')
            print('Paused for the fixed panel inspection before cell 3.', flush=True)
            while not (CONTROL / 'panel-reviewed.json').exists(): time.sleep(.25)
            panel_receipt = json.loads((CONTROL / 'panel-reviewed.json').read_text())
            assert panel_receipt['status'] == 'passed' and panel_receipt['fresh_inference_before_review'] is False
            receipt['before_inference_panel_review'] = panel_receipt
    receipt['status'] = 'passed'
    receipt['completed_utc'] = utc()
    receipt['unchanged_code_cells_executed'] = 4
    receipt['result_status'] = namespace['summary']['status']
    receipt['inference_calls'] = namespace['summary']['inference_calls']
    receipt['interpretation_allowed'] = namespace['summary']['interpretation_allowed']
    archive = namespace['ARCHIVE']
    receipt['archive'] = {'path':str(archive),'bytes':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
    notebook['metadata']['execution_receipt_status'] = 'passed'
    notebook['metadata']['result_status'] = receipt['result_status']
    persist()
    print('Four actual cells completed:', receipt['result_status'], flush=True)
