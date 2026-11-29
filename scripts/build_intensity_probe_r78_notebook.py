#!/usr/bin/env python3
"""Build four simple inference-only cells after publishing the R78 source."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell
import run_intensity_probe_r78 as study


def build(commit, driver_sha):
    if not re.fullmatch('[0-9a-f]{40}', commit) or not re.fullmatch('[0-9a-f]{64}', driver_sha):
        raise ValueError('Complete published source and driver identities required')
    cells = [cell('markdown', '''
        # R78: image-intensity sensitivity of four fixed checkpoints

        **Choose a GPU runtime, then Run all.** No training is performed.
        This notebook tests the two R76 and two R77 checkpoints on the same
        20 development photographs, using gains **0.8, 1.0 and 1.2**.

        Every whole image keeps its original geometry. Gain 1.0 preserves the
        original pixels exactly. The other gains multiply encoded BGR values,
        round to the nearest integer and clip to 0–255. This is a digital
        appearance intervention, not a measurement of physical illumination.

        All four unchanged controls must reproduce their archived outputs
        before either nonidentity gain runs. The fixed 480-call study retains
        original-view outputs and the existing reflected-corner average.
        It changes no training, deployed model, threshold or production path.
        '''), cell('markdown', '''
        ## 1. Load the fixed source

        Set `BAOMAI_INTENSITY_BASE` to an already mounted persistent folder
        before running if needed. Separate source, work and cache directories
        preserve existing files. A changed source checkout is not overwritten.
        '''), cell('code', f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        SOURCE_COMMIT = "{commit}"
        DRIVER_SHA256 = "{driver_sha}"
        BASE = Path(os.environ.get("BAOMAI_INTENSITY_BASE", "/content/baomai-intensity-r78")).resolve()
        SOURCE, WORK, CACHE = BASE / "source", BASE / "work", BASE / "cache"
        for directory in (BASE, WORK, CACHE): directory.mkdir(parents=True, exist_ok=True)
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0", "PYTHONDONTWRITEBYTECODE": "1"}}
        def run(command, cwd=None): subprocess.run(list(map(str, command)), cwd=cwd, env=ENV, check=True)
        def git(*args): return subprocess.check_output(["git", *args], cwd=SOURCE, env=ENV, text=True).strip()
        if not (SOURCE / ".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()): raise RuntimeError("Existing source preserved; choose a new base directory.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", "/scripts/", "/{study.PROTOCOL_PATH}"], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved; choose a new base directory.")
        SCRIPT = SOURCE / "scripts/run_intensity_probe_r78.py"
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == DRIVER_SHA256
        def command(action, *extra):
            return [sys.executable, "-B", SCRIPT, action, "--root", SOURCE, "--work", WORK,
                    "--cache-dir", CACHE, "--source-commit", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256, *extra]
        print("Verified published source:", SOURCE_COMMIT)
        '''), cell('markdown', '''
        ## 2. Verify the returned checkpoints and original data

        CPU preparation reconstructs the four SHA-verified checkpoint files,
        retrieves only the 20 development images, and replays the archived
        predictions against all four unchanged references. It does not load
        model code or retrieve the training-image collection.
        '''), cell('code', '''
        run(command("prepare"))
        print(json.loads((WORK / "preflight.json").read_text()))
        '''), cell('markdown', '''
        ## 3. Run the identity controls, then the two fixed gains

        The package versions and inference sources are fixed. Torch and
        torchvision retain the runtime's compatible pair. No augmentation
        dependency is added. A CPU run is available by explicitly setting
        `BAOMAI_INTENSITY_DEVICE=cpu`; a GPU is recommended.

        Failure to reproduce any identity control stops the nonidentity calls
        and still creates a diagnostic return. Do not loosen the gate to get
        a result. There is no parameter search or image-specific gain choice.
        '''), cell('code', '''
        from importlib.metadata import version
        import torch
        DEVICE = os.environ.get("BAOMAI_INTENSITY_DEVICE", "0")
        assert DEVICE in ("cpu", "0") and (DEVICE == "cpu" or torch.cuda.is_available()), "Choose a GPU runtime or explicitly request CPU."
        constraints = BASE / "torch-constraints.txt"
        constraints.write_text("".join(f"{name}=={version(name)}" + chr(10) for name in ("torch", "torchvision")))
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", constraints,
             "ultralytics==8.4.182", "opencv-python==5.0.0.93", "numpy==2.4.6", "Pillow==13.0.0"])
        run(command("run", "--device", DEVICE))
        '''), cell('markdown', '''
        ## 4. Replay, inspect and download

        Keep detection misses, extras, duplicates and corner outcomes together.
        Clipping fractions and paired gained/lost reference identities are
        included. R73 is the primary reference; the others are sensitivity
        views of these same photographs. The download omits model weights
        and photographs because their verified originals remain upstream.

        This repeatedly reused development set cannot establish new-capture
        generalization. A completed sensitivity probe does not select a
        brightness enhancer or prove why the unmodified photographs fail.
        '''), cell('code', '''
        run(command("verify"))
        summary = json.loads((WORK / "summary.json").read_text())
        print("Status:", summary["status"], "| interpretation allowed:", summary["interpretation_allowed"])
        print("Checkpoint | gain | output | misses | extras | duplicates | pair5 | pair10")
        for checkpoint, measurement in summary["measurement"].items():
            for gain, outputs in measurement["references"]["r73"].items():
                for output, values in outputs.items():
                    d, p = values["detection"], values["pairs"]
                    print(checkpoint, gain, output, d["fn"], d["fp"], d["duplicate_fp"],
                          f"{p['within5']}/{p['eligible']}", f"{p['within10']}/{p['eligible']}", sep=" | ")
        ARCHIVE = WORK / "baomai-intensity-probe-r78-results.zip"
        from IPython.display import FileLink, display
        try: from google.colab import files
        except ImportError: display(FileLink(str(ARCHIVE)))
        else: files.download(str(ARCHIVE))
        ''')]
    for c in cells:
        if c['cell_type'] == 'code': compile(''.join(c['source']), 'r78-notebook-cell', 'exec')
    return {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}, 'source_commit': commit, 'driver_sha256': driver_sha,
            'experiment': 'intensity-probe-r78', 'status': 'prepared-not-executed', 'training': False,
            'automatic_promotion': False, 'inference_calls': 480}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = study.ROOT
    for relative, expected in study.source_files(root).items():
        payload = subprocess.check_output(['git', 'show', args.source_commit + ':' + relative], cwd=root)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError('Published source differs: ' + relative)
    driver = study.sha(root / 'scripts/run_intensity_probe_r78.py')
    notebook = build(args.source_commit, driver)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + '\n')
    print(json.dumps({'path': str(args.output), 'source_commit': args.source_commit,
        'driver_sha256': driver, 'status': 'prepared-not-executed', 'code_cells': 4}))


if __name__ == '__main__':
    main()
