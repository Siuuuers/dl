#!/usr/bin/env python3
"""Build a four-cell standard-library-only cached cohort audit notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import textwrap


SPARSE = [
    '/scripts/audit_current_augmentation_r80.py',
    '/scripts/build_current_augmentation_r80_notebook.py',
    '/docs/thesis/evidence/current-augmentation-r80/protocol.json',
    '/docs/thesis/evidence/augmentation-audit/plan.json',
    '/docs/thesis/evidence/augmentation-audit/results/details.json.gz',
    '/docs/thesis/evidence/augmentation-audit/results/summary.json',
    '/docs/thesis/evidence/branch-schedule-r76-return/plan.json',
    '/data/reviews/fronts-2026-11-26-r37/labels/train/',
    '/data/labels/train/',
]


def cell(kind,text):
    source=textwrap.dedent(text).strip()+'\n'
    value={'cell_type':kind,'id':hashlib.sha256((kind+source).encode()).hexdigest()[:12],'metadata':{},'source':source}
    if kind=='code':value.update({'execution_count':None,'outputs':[]})
    return value


def build(source_commit, driver_sha):
    if not re.fullmatch('[0-9a-f]{40}',source_commit) or not re.fullmatch('[0-9a-f]{64}',driver_sha):
        raise ValueError('Complete source commit and driver SHA256 required')
    cells=[cell('markdown','''
        # What the current cassette training cohort experienced in cached augmentation draws

        **Use a CPU runtime and Run all. No package installation, photographs, model weights or GPU are needed.**

        The current 137 training photographs are an exact image-and-label subset
        of an earlier 142-photograph augmentation audit. This notebook verifies
        those identities and the unchanged training recipe, then measures the
        corresponding cached rows. It does not generate new transformations.

        Three previously executed diagnostic passes supply 411 image presentations
        and 11,352 object presentations. Their recorded seeds retain the original
        142-image indexing. These draws do not reproduce historical training.

        The output separates row removal, corner availability and the geometric
        expansion of an axis-aligned rectangle after rotation. Rectangle envelope
        area is not visible cassette area and does not establish training harm.
        '''),cell('markdown','''
        ## 1 Get the fixed source and verify its identity

        Only the small cached records, source labels and audit code are checked
        out. Existing incompatible work is preserved. Set
        `BAOMAI_CURRENT_AUGMENTATION_BASE` to a fresh folder for an independent run.
        '''),cell('code',f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        sys.dont_write_bytecode = True
        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        assert SOURCE_COMMIT != "0" * 40, "This draft requires its published source pin."
        BASE = Path(os.environ.get("BAOMAI_CURRENT_AUGMENTATION_BASE", "/content/baomai-current-augmentation-r80")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        BASE.mkdir(parents=True, exist_ok=True)
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}}
        def run(command, cwd=None):
            subprocess.run(list(map(str, command)), cwd=cwd, env=ENV, check=True)
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=SOURCE, env=ENV, text=True).strip()
        if not (SOURCE / ".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Nonempty source preserved; choose a fresh BAOMAI_CURRENT_AUGMENTATION_BASE.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Changed source preserved; choose a fresh BAOMAI_CURRENT_AUGMENTATION_BASE.")
        SCRIPT = SOURCE / "scripts/audit_current_augmentation_r80.py"
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == DRIVER_SHA256
        def command(action):
            return [sys.executable, "-B", SCRIPT, action, "--root", SOURCE, "--work", WORK,
                    "--source-revision", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256]
        run(command("source-check"))
        print("Pinned source:", SOURCE_COMMIT)
        print("Outputs:", WORK)
        '''),cell('markdown','''
        ## 2 Measure the verified current cohort

        The audit checks image and label hashes, actual source-label bytes and
        coordinates, unchanged recipe settings, original sample seeds, and every
        source-row identity. It checks the recorded affine boxes independently
        by transforming all four source rectangle corners.

        Outputs retain all source and final widths, heights, areas, short sides,
        known-corner transitions, native filtering and clipping decisions.
        '''),cell('code','''
        run(command("analyze"))
        result = json.loads((WORK / "summary.json").read_text())
        print(json.dumps({key: result["counts"][key] for key in (
            "source_fronts", "image_presentations", "object_presentations",
            "retained", "removed", "retained_clipped", "known_corner_transitions")}, indent=2))
        '''),cell('markdown','''
        ## 3 Replay the calculations and read the findings

        A second calculation must reproduce the saved bytes. The largest envelope
        example in each known-corner group is selected by a fixed rule among
        retained, unclipped rows. These examples identify geometry to inspect.
        They do not select an augmentation setting or a detector.
        '''),cell('code','''
        run(command("verify"))
        report = (WORK / "results.md").read_text()
        try:
            from IPython.display import Markdown, display
        except ImportError:
            print(report)
        else:
            display(Markdown(report))
        '''),cell('markdown','''
        ## 4 Download the compact result

        The archive includes the summary, every selected cached row with the
        calculated geometry, a readable report and validation identities.
        It contains no photographs or model weights. No further GPU run is
        required to obtain these diagnostic results.
        '''),cell('code','''
        run(command("package"))
        RETURN = WORK / "baomai-current-augmentation-r80-results.zip"
        print("Verified return:", RETURN.name, "bytes:", RETURN.stat().st_size)
        print("SHA256:", hashlib.sha256(RETURN.read_bytes()).hexdigest())
        try:
            from google.colab import files
        except ImportError:
            try:
                from IPython.display import FileLink, display
            except ImportError:
                print(RETURN)
            else:
                display(FileLink(str(RETURN)))
        else:
            files.download(str(RETURN))
        ''')]
    return {'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},
        'source_commit':source_commit,'driver_sha256':driver_sha,'source_published':source_commit!='0'*40,
        'experiment':'cached_current_cohort_augmentation','training_required':False,
        'fresh_transform_calls':0,'model_forwards':0,'model_accuracy_result_available':False,
        'colab':{'name':'baomai_current_augmentation_r80.ipynb','provenance':[]}}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    driver_sha=hashlib.sha256((root/'scripts/audit_current_augmentation_r80.py').read_bytes()).hexdigest()
    path=args.output or root/'notebooks/baomai_current_augmentation_r80.ipynb'
    path.write_text(json.dumps(build(args.source_commit,driver_sha),indent=1)+'\n')
    print(json.dumps({'path':str(path),'source_commit':args.source_commit,'driver_sha256':driver_sha}))


if __name__=='__main__':main()
