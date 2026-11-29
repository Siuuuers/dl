#!/usr/bin/env python3
"""Build four CPU cells for the immutable current-checkpoint proposal diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell
import diagnose_current_proposals_r82 as study


def build(commit, driver_sha):
    if not re.fullmatch('[0-9a-f]{40}', commit) or not re.fullmatch('[0-9a-f]{64}', driver_sha):
        raise ValueError('Complete published source and driver identities required')
    sparse = ['/scripts/', *['/' + name for name in sorted(study.source_files(study.ROOT)) if not name.startswith('scripts/')]]
    cells = [cell('markdown', '''
        # R82: current-checkpoint proposal stages and fixed corner-rule replay

        **Run all in a CPU runtime. No GPU or training is required.** This
        diagnostic makes exactly 80 original-image prediction calls: four
        current R76/R77 checkpoints × the same 20 development photographs.
        It preserves every decoded FP32 box, score and lower-corner proposal.

        Every retained native record must match the previous R81 CPU identity
        output exactly, including both corners, before stage results may be
        interpreted. Confidence, suppression and matching thresholds remain
        fixed. No brightness treatment, new image or training update is added.

        After passing these controls, a separate frozen companion replays the
        existing box-only and corner-qualified suppression rules on cached
        current two-view outputs. That comparison uses **zero extra forwards**.
        It changes no deployed policy and selects no parameter.
        '''), cell('markdown', '''
        ## 1. Load the published source

        Set `BAOMAI_PROPOSALS_BASE` to a persistent folder if desired.
        `BAOMAI_PROPOSALS_CACHE` may point to an existing verified R78/R81
        cache. Source, work and cache remain separate. A different or changed
        checkout is preserved and causes a clear stop.
        '''), cell('code', f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        SOURCE_COMMIT = "{commit}"
        DRIVER_SHA256 = "{driver_sha}"
        BASE = Path(os.environ.get("BAOMAI_PROPOSALS_BASE", "/content/baomai-current-proposals-r82")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_PROPOSALS_CACHE", str(BASE / "cache"))).resolve()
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
            run(["git", "sparse-checkout", "set", *{sparse!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved; choose a new base directory.")
        SCRIPT = SOURCE / "scripts/diagnose_current_proposals_r82.py"
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == DRIVER_SHA256
        def command(action):
            return [sys.executable, "-B", SCRIPT, action, "--root", SOURCE, "--work", WORK,
                    "--cache-dir", CACHE, "--source-commit", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256]
        print("Verified published source:", SOURCE_COMMIT)
        '''), cell('markdown', '''
        ## 2. Check the runtime and original inputs

        Keep the original Ultralytics, NumPy, OpenCV and Pillow pins and the
        runtime's compatible Torch/torchvision pair. The exact-record gate
        determines whether that CPU runtime reproduces R81; it is never
        relaxed. Preparation verifies four checkpoint hashes, 20 original
        images, all references and archived input scores without model calls.
        '''), cell('code', '''
        from importlib.metadata import version, PackageNotFoundError
        required = {"ultralytics": "8.4.182", "opencv-python": "5.0.0.93", "numpy": "2.4.6", "Pillow": "13.0.0"}
        def installed(name):
            try: return version(name)
            except PackageNotFoundError: return None
        if any(installed(name) != wanted for name, wanted in required.items()):
            constraints = BASE / "torch-constraints.txt"
            constraints.write_text("".join(f"{name}=={version(name)}" + chr(10) for name in ("torch", "torchvision")))
            run([sys.executable, "-m", "pip", "install", "--quiet", "-c", constraints,
                 *[f"{name}=={wanted}" for name, wanted in required.items()]])
        run(command("prepare"))
        print(json.loads((WORK / "preflight.json").read_text()))
        '''), cell('markdown', '''
        ## 3. Capture 80 original views and apply the exact gate

        Record full decoded proposals, confidence survival, native NMS indices
        and suppression witnesses, image-coordinate mapping, and final
        postclip lineage. Each checkpoint receives its own compressed NPZ
        file; no raw tensor is quantized or duplicated in the compact ZIP.

        A failed exact control produces a blocked return with no stage
        interpretation and skips the companion. A passing trace permits the
        predeclared current corner-rule replay, which loads only cached data.
        '''), cell('code', '''
        run(command("run"))
        summary = json.loads((WORK / "summary.json").read_text())
        print("Trace:", summary["status"], "| image calls:", summary["inference_calls"], "| setup forwards:", summary["setup_forwards"])
        if summary["status"] == "completed" and summary["interpretation_allowed"]:
            run([sys.executable, "-B", SOURCE / "scripts/replay_current_corner_rule_r82.py",
                 "--root", SOURCE, "--prepared-work", WORK, "--trace-summary", WORK / "summary.json",
                 "--output", WORK / "corner-rule", "--source-commit", SOURCE_COMMIT])
        else:
            print("Exact identity gate failed: no stage claims or companion intervention are authorized.")
        '''), cell('markdown', '''
        ## 4. Replay, inspect and keep all result files

        The corrected 658-front reference is primary. For each fixed stage,
        distinguish geometric support from maximum one-to-one matching.
        A candidate selected by reference overlap is diagnostic; it may
        describe a neighboring physical front and is not a recovery policy.

        Keep all four raw NPZ files beside the compact trace ZIP for full
        replay. They contain about 68 MB of uncompressed FP32 tensors before
        lossless compression. The companion has a separate small ZIP.
        No model weights or photographs are included in the output download.
        '''), cell('code', '''
        run(command("verify"))
        summary = json.loads((WORK / "summary.json").read_text())
        print("Status:", summary["status"], "| interpretation allowed:", summary["interpretation_allowed"])
        for checkpoint, values in summary["models"].items():
            print(checkpoint, "misses:", values["misses"], "extras:", values["extras"], "duplicates:", values["duplicate_extras"])
            print("  First-lost stages:", values["miss_stage_counts"])
            for stage, counts in values["stage_coverage"].items():
                print(" ", stage, "any support:", counts["references_with_any_candidate"], "maximum matching:", counts["maximum_one_to_one_matches"])
        ARTIFACTS = [WORK / "baomai-current-proposals-r82-results.zip"]
        ARTIFACTS += [WORK / row["filename"] for row in summary["raw_files"].values()]
        companion = WORK / "corner-rule/baomai-current-corner-rule-r82-results.zip"
        if summary["interpretation_allowed"]:
            assert companion.is_file(), "Passing trace requires the declared companion output."
            ARTIFACTS.append(companion)
            companion_summary = json.loads((WORK / "corner-rule/summary.json").read_text())
            print("Companion rows:", len(companion_summary["matrix"]), "| additional model forwards: 0")
        from IPython.display import FileLink, display
        try: from google.colab import files
        except ImportError:
            for artifact in ARTIFACTS: display(FileLink(str(artifact)))
        else:
            for artifact in ARTIFACTS: files.download(str(artifact))
        ''')]
    for item in cells:
        if item['cell_type'] == 'code': compile(''.join(item['source']), 'r82-notebook-cell', 'exec')
    return {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}, 'source_commit': commit, 'driver_sha256': driver_sha,
            'experiment': 'current-proposals-r82', 'status': 'prepared-not-executed', 'training': False,
            'automatic_promotion': False, 'image_predict_calls': 80, 'companion_forwards': 0}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for relative, expected in study.source_files(study.ROOT).items():
        payload = subprocess.check_output(['git', 'show', args.source_commit + ':' + relative], cwd=study.ROOT)
        if hashlib.sha256(payload).hexdigest() != expected: raise RuntimeError('Published source differs: ' + relative)
    driver = study.sha(study.ROOT / 'scripts/diagnose_current_proposals_r82.py')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build(args.source_commit, driver), indent=1)+'\n')
    print(json.dumps({'path': str(args.output), 'source_commit': args.source_commit, 'driver_sha256': driver,
        'status': 'prepared-not-executed', 'code_cells': 4}))


if __name__ == '__main__':
    main()
