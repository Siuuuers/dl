#!/usr/bin/env python3
"""Build separately pinned, unexecuted seed46/47 native classification-gain pairs."""
import argparse
import json
from pathlib import Path
import subprocess

import build_branch_schedule_r76_notebook as parent
import run_classification_gain_r85 as study

SPARSE = ['/scripts/', '/' + study.PROTOCOL_PATH, '/data/reviews/fronts-2026-11-29-r73/']


def replace_once(text, old, new):
    study.need(text.count(old) == 1, 'Frozen notebook template differs: ' + old)
    return text.replace(old, new, 1)


def build(commit, driver_sha, seed):
    study.set_seed(seed)
    notebook = parent.build(commit, driver_sha)
    code = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    study.need(len(code) == 4, 'Expected four executable cells')
    text = ''.join(code[0]['source'])
    text = replace_once(text, f'DRIVER_SHA256="{driver_sha}"', f'DRIVER_SHA256="{driver_sha}"\nSEED={seed}')
    text = replace_once(text, 'BASE=Path(os.environ.get("BAOMAI_BRANCH_SCHEDULE_BASE","/content/baomai-branch-schedule-r76")).resolve()',
                        'BASE=Path(os.environ.get("BAOMAI_CLASS_GAIN_BASE","/content/baomai-classification-gain-r85")).resolve()/f"seed{SEED}"')
    text = replace_once(text, 'scripts/run_branch_schedule_r76.py', 'scripts/run_classification_gain_r85.py')
    text = replace_once(text, repr(parent.SPARSE), repr(SPARSE))
    text = replace_once(text, '"--source-commit",SOURCE_COMMIT,"--script-sha256",DRIVER_SHA256,*extra]',
                        '"--source-commit",SOURCE_COMMIT,"--script-sha256",DRIVER_SHA256,"--seed",SEED,*extra]')
    code[0]['source'] = text.splitlines(keepends=True)
    code[2]['source'] = [
        'run([sys.executable,"-B",SOURCE/"scripts/check_classification_gain_r85.py",\n',
        '     "--root",SOURCE,"--work",WORK,"--output",WORK/"cpu-guard.json","--seed",SEED])\n',
        'run(command("trial"))\n',
        'run(command("train","--arm","cls_0p5"))\n',
        'run(command("train","--arm","cls_1p0"))\n',
    ]
    code[3]['source'] = replace_once(''.join(code[3]['source']), 'baomai-branch-schedule-r76-upload.zip',
                                    study.PREFIX+'-upload.zip').splitlines(keepends=True)
    markdown = [c for c in notebook['cells'] if c['cell_type'] == 'markdown']
    study.need(len(markdown) == 5, 'Unexpected markdown template')
    sections = [
        f'''# R85: native classification strength — seed {seed}

**Choose a GPU runtime, then Run all.** Both 30-epoch arms start afresh from the same supplied epoch-173 model. The native classification gain is **0.5** in the control and **1.0** in the candidate.

This is a prepared experiment. No GPU training or recognition improvement is claimed. Run seed 46 first. Seed 47 is fixed in advance for a separate confirmation if the first comparison is useful.

The change tests classification strength relative to box and corner losses. It doubles foreground and background classification terms together in both native branches. It changes no target assignment, label, geometry loss, architecture, branch-decay schedule, confidence threshold, or checkpoint-selection rule. It is not a new loss and does not correct foreground/background imbalance.

A score is pushed toward its assigned soft target. Doubling this term can strengthen useful corrections and unsuitable corrections, so inspect both misses and extras, with corner quality, before drawing a conclusion.
''',
        '''## 1. Verify the fixed source

For persistent runs, set `BAOMAI_CLASS_GAIN_BASE` to an already mounted folder. Each predeclared seed has a separate subfolder. `BAOMAI_R61_CACHE` can reuse previously verified images and the initializer. Changed or incomplete runs are preserved.
''',
        '''## 2. Prepare the exact shared inputs

Both arms use the same 137 reviewed training photographs, 3,784 fronts and 13 empty photographs. Image, label and initializer hashes are checked. The trainer uses the same supplied 664-front validation labels. R73 is the primary evaluation reference, with three historical sensitivity references on the same 20 development photographs.
''',
        f'''## 3. Verify the treatment, then train the pair

The CPU guard constructs the native 1280-pixel loaders and checks cached label coordinates and paired first augmented batches. On a smaller mixed-visibility fixture, it verifies identical native control outputs, exactly doubled classification loss and score gradients, identical soft targets and geometry terms, and the unchanged native decay. It performs no optimizer step.

A separate four-batch GPU resource trial checks the actual setup. Its four optimizer updates are recorded and its weights are discarded. Each full arm then starts from the original initializer with seed {seed}: 30 epochs, batch 4, 1,050 batches, 4,110 image presentations and 78 expected optimizer updates. Actual initialization, every consumed augmented batch, native gain/decay, and update indices are verified.

Both final-epoch checkpoints are evaluated. The user-facing result includes gains and losses in detection and corner quality. Training may change future geometry through shared features even though the geometry loss formulas are unchanged.
''',
        '''## 4. Evaluate, verify and download

Compare missed fronts, all unmatched outputs, their duplicate subset, both-corner successes within five/ten pixels, partial-front outcomes, invalid outputs and empty-scene outputs together. Original-view and established two-view corner averaging results are retained.

The training contrast uses the established inference path. The separate corner-qualified suppression experiment is not mixed into this treatment. These are reused development images, so neither one nor two seeds proves generalization to new captures. No model is promoted automatically.

Keep the full seed-labelled download. For GitHub return, extract only the outer upload ZIP and upload its result ZIP, manifest and all wrapped model parts together. Leave the model-part ZIPs wrapped.
''',
    ]
    for entry, section in zip(markdown, sections):
        entry['source'] = section.splitlines(keepends=True)
    notebook['metadata'].update(experiment='paired_classification_gain_r85', training_seed=seed,
        predeclared_seeds=list(study.SEEDS), status='prepared-not-executed', results_available=False,
        protocol_schema='classification-gain-r85-protocol-v1')
    for entry in code:
        study.need(entry.get('execution_count') is None and not entry.get('outputs'), 'GPU notebook must remain unexecuted')
        compile(''.join(entry['source']), 'r85-notebook-cell', 'exec')
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1]/'notebooks')
    parser.add_argument('--seed', type=int, choices=study.SEEDS)
    args = parser.parse_args()
    root = study.ROOT
    study.check_frozen_sources(root)
    files = {**study.source_files(root), study.PROTOCOL_PATH: study.sha(root/study.PROTOCOL_PATH)}
    for relative, expected in files.items():
        payload = subprocess.check_output(['git', 'show', args.source_commit+':'+relative], cwd=root)
        study.need(study.digest(payload) == expected, 'Published source differs: '+relative)
    driver = study.sha(root/'scripts/run_classification_gain_r85.py')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in (study.SEEDS if args.seed is None else (args.seed,)):
        path = args.output_dir/f'baomai_classification_gain_r85_seed{seed}.ipynb'
        path.write_text(json.dumps(build(args.source_commit, driver, seed), indent=1)+'\n')
        print(json.dumps(dict(path=str(path), source_commit=args.source_commit, driver_sha256=driver,
                              training_seed=seed, status='prepared-not-executed')))


if __name__ == '__main__':
    main()
