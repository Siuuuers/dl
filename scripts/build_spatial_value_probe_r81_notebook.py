#!/usr/bin/env python3
"""Build four reproducible R81 cells after publishing the experiment source."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell
import run_spatial_value_probe_r81 as study


def build(commit, driver_sha):
    if not re.fullmatch('[0-9a-f]{40}', commit) or not re.fullmatch('[0-9a-f]{64}', driver_sha):
        raise ValueError('Complete published source and driver identities required')
    cells = [cell('markdown', '''
        # R81: fixed global and local value curves

        **Choose a GPU runtime, then Run all.** Set
        `BAOMAI_SPATIAL_VALUE_DEVICE=cpu` for an explicit CPU run.
        No training is performed. Four existing checkpoints each see the same
        20 complete 1280×720 development photographs in original and reflected
        views. The three fixed treatments are **identity**, **global_curve**
        and **local_curve**.

        The global treatment brightens encoded maximum-channel value with
        `V + 0.5*V*(1-V)`. The local treatment smoothly reduces that gain in
        regions with high Gaussian-smoothed value. Both use one gain shared
        by all three channels. They preserve black and maximum-value pixels,
        round once, and apply no output clipping. This is a fixed engineering
        probe, not gamma correction or a learned enhancement network.

        All 160 unchanged identity calls must pass the archived R78 numeric
        and exact-decision gates before the 320 treatment calls may run.
        The mask uses pixels only. Parameters, scoring, thresholds, reference
        labels, image coordinates and checkpoints are fixed before outcomes.
        '''), cell('markdown', '''
        ## 1. Load the immutable source

        Set `BAOMAI_SPATIAL_VALUE_BASE` to a persistent folder if desired.
        `BAOMAI_SPATIAL_VALUE_CACHE` can point to an existing verified R78
        asset cache. Source, work and cache remain separate; different files
        are preserved and cause a clear stop.
        '''), cell('code', f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        SOURCE_COMMIT = "{commit}"
        DRIVER_SHA256 = "{driver_sha}"
        BASE = Path(os.environ.get("BAOMAI_SPATIAL_VALUE_BASE", "/content/baomai-spatial-value-r81")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_SPATIAL_VALUE_CACHE", str(BASE / "cache"))).resolve()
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
            run(["git", "sparse-checkout", "set", "/scripts/", "/{study.PROTOCOL_PATH}",
                 "/{study.INHERITED_SOURCE_PATH}", "/{study.prior.PROTOCOL_PATH}"], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved; choose a new base directory.")
        SCRIPT = SOURCE / "scripts/run_spatial_value_probe_r81.py"
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == DRIVER_SHA256
        def command(action, *extra):
            return [sys.executable, "-B", SCRIPT, action, "--root", SOURCE, "--work", WORK,
                    "--cache-dir", CACHE, "--source-commit", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256, *extra]
        print("Verified published source:", SOURCE_COMMIT)
        '''), cell('markdown', '''
        ## 2. Verify original assets and archived results

        Reuse the unchanged R78 preparation: verify the four checkpoint
        hashes and chunk wrappers, retrieve only the 20 original images,
        and replay archived scores on all four unchanged references.
        This step does not import a checkpoint or run the model.
        '''), cell('code', '''
        run(command("prepare"))
        print(json.loads((WORK / "preflight.json").read_text()))
        '''), cell('markdown', '''
        ## 3. Run all controls, then the fixed curves

        The original Ultralytics, NumPy, OpenCV and Pillow versions remain
        pinned. Torch and torchvision retain the runtime's compatible pair.
        No additional image-enhancement package is needed.

        The local mask uses a 193×193 Gaussian kernel with σ=32 pixels and
        REFLECT_101 borders, followed by a fixed smooth transition between
        smoothed values 0.25 and 0.75. Each treatment is made once from the
        original raster, then reflected. A failed identity gate produces a
        blocked return with zero treatment inference; do not loosen it.
        '''), cell('code', '''
        from importlib.metadata import version, PackageNotFoundError
        import torch
        DEVICE = os.environ.get("BAOMAI_SPATIAL_VALUE_DEVICE", "0")
        assert DEVICE in ("cpu", "0") and (DEVICE == "cpu" or torch.cuda.is_available()), "Choose a GPU runtime or explicitly request CPU."
        required = {"ultralytics": "8.4.182", "opencv-python": "5.0.0.93", "numpy": "2.4.6", "Pillow": "13.0.0"}
        def installed(name):
            try: return version(name)
            except PackageNotFoundError: return None
        if any(installed(name) != wanted for name, wanted in required.items()):
            constraints = BASE / "torch-constraints.txt"
            constraints.write_text("".join(f"{name}=={version(name)}" + chr(10) for name in ("torch", "torchvision")))
            run([sys.executable, "-m", "pip", "install", "--quiet", "-c", constraints,
                 *[f"{name}=={wanted}" for name, wanted in required.items()]])
        run(command("run", "--device", DEVICE))
        '''), cell('markdown', '''
        ## 4. Replay, inspect and download

        Verification recomputes all masks and pixel hashes from the original
        photographs, replays the gates and all returned scores, and checks
        control-before-treatment call order. The archive contains predictions,
        score details, source, masks' numerical summaries and hashes; upstream
        model weights and photographs are omitted.

        Read misses, extras, duplicate extras and corner pairs together.
        R73 is the primary reference. Repeated use of these development photos
        does not establish unseen-session accuracy or temporal stability for
        the moving arm-mounted camera. A completed probe selects no policy.
        '''), cell('code', '''
        run(command("verify"))
        summary = json.loads((WORK / "summary.json").read_text())
        print("Status:", summary["status"], "| interpretation allowed:", summary["interpretation_allowed"])
        print("Checkpoint | treatment | output | misses | extras | duplicates | pair5 | pair10")
        for checkpoint, measurement in summary["measurement"].items():
            for treatment, outputs in measurement["references"]["r73"].items():
                for output, values in outputs.items():
                    detection, pairs = values["detection"], values["pairs"]
                    print(checkpoint, treatment, output, detection["fn"], detection["fp"], detection["duplicate_fp"],
                          f"{pairs['within5']}/{pairs['eligible']}", f"{pairs['within10']}/{pairs['eligible']}", sep=" | ")
        ARCHIVE = WORK / "baomai-spatial-value-probe-r81-results.zip"
        if not summary["interpretation_allowed"]:
            from zipfile import ZipFile
            with ZipFile(ARCHIVE) as archive: gates = json.loads(archive.read("baseline-gates.json"))
            for checkpoint, gate in gates.items():
                print(checkpoint, "control passed:", gate["passed"], "maximum drift:", gate["maximum_drift"], "failure count:", len(gate["failures"]))
        from IPython.display import FileLink, display
        try: from google.colab import files
        except ImportError: display(FileLink(str(ARCHIVE)))
        else: files.download(str(ARCHIVE))
        ''')]
    for item in cells:
        if item['cell_type'] == 'code': compile(''.join(item['source']), 'r81-notebook-cell', 'exec')
    return {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}, 'source_commit': commit, 'driver_sha256': driver_sha,
            'experiment': 'spatial-value-probe-r81', 'status': 'prepared-not-executed', 'training': False,
            'automatic_promotion': False, 'inference_calls_if_controls_pass': 480}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for relative, expected in study.source_files(study.ROOT).items():
        payload = subprocess.check_output(['git', 'show', args.source_commit + ':' + relative], cwd=study.ROOT)
        if hashlib.sha256(payload).hexdigest() != expected: raise RuntimeError('Published source differs: ' + relative)
    driver = study.sha(study.ROOT / 'scripts/run_spatial_value_probe_r81.py')
    notebook = build(args.source_commit, driver)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + '\n')
    print(json.dumps({'path': str(args.output), 'source_commit': args.source_commit, 'driver_sha256': driver,
        'status': 'prepared-not-executed', 'code_cells': 4}))


if __name__ == '__main__':
    main()
