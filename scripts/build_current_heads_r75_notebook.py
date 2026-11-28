#!/usr/bin/env python3
"""Build the four-cell CPU notebook for the frozen current-head replication."""
import argparse
import json
from pathlib import Path
import re

import run_current_heads_r75 as study
from build_inference_ablation_r53_notebooks import cell

SPARSE = ["/scripts/", "/data/reviews/fronts-2026-11-29-r73/",
          "/docs/thesis/evidence/current-proposals-r69/traces.json.gz",
          "/docs/thesis/evidence/current-heads-r75/protocol.json",
          "/docs/thesis/research-current-heads-r75.md"]


def build(source_commit, driver_sha, root):
    root = Path(root).resolve()
    if re.fullmatch("[0-9a-f]{40}", source_commit) is None or re.fullmatch("[0-9a-f]{64}", driver_sha) is None:
        raise ValueError("Complete immutable source commit and driver SHA256 required")
    if study.sha(root / "scripts/run_current_heads_r75.py") != driver_sha or study.read(root / study.PROTOCOL_PATH) != study.protocol():
        raise ValueError("Source or fixed protocol differs")
    hashes = {**study.source_files(root), **study.fixed_files(root)}
    cells = [cell("markdown", """
        # R75: compare the current model's two trained heads

        **CPU only. Run all four code cells. No training or crops.**

        This is a bounded replication of an earlier head comparison on the
        current PR158 reviewed-label checkpoint and corrected R73 reference.
        One frozen forward for each of 20 original photographs and their
        reflections supplies both native heads: 40 full-model forwards total.

        Both paths keep the existing postclip suppression and corner averaging.
        The one-to-one native path omits ordinary NMS; the complete pipeline
        still includes the shared postclip pass. All thresholds are fixed.
        Results concern the existing development photographs only.
        """), cell("markdown", """
        ## 1. Obtain and verify immutable source

        Set `BAOMAI_CURRENT_HEADS_BASE` for a fresh run directory. The optional
        `BAOMAI_R75_INPUTS` variable can reuse an existing R74 input cache.
        Source changes or pre-existing different results are preserved and rejected.
        """), cell("code", f"""
        from pathlib import Path
        import hashlib, json, os, subprocess, sys

        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        SOURCE_HASHES = {hashes!r}
        BASE = Path(os.environ.get("BAOMAI_CURRENT_HEADS_BASE", "/content/baomai-current-heads-r75")).resolve()
        SOURCE, WORK = BASE/"source", BASE/"work"
        INPUTS = Path(os.environ.get("BAOMAI_R75_INPUTS", str(BASE/"inputs"))).resolve()
        LOGS = WORK/"notebook-logs"
        for path in (BASE, WORK, INPUTS, LOGS):
            path.mkdir(parents=True, exist_ok=True)
        CELL_LOG = LOGS/"cell-1-source.log"
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE":"1", "GIT_TERMINAL_PROMPT":"0",
               "PYTHONDONTWRITEBYTECODE":"1", "YOLO_CONFIG_DIR":str(WORK/"runtime-config"), "CUDA_VISIBLE_DEVICES":""}}

        def run(command, cwd=None):
            command = list(map(str, command))
            with CELL_LOG.open("a", encoding="utf-8") as log:
                log.write("COMMAND " + json.dumps(command) + "\\n")
                log.flush()
                process = subprocess.Popen(command, cwd=cwd, env=ENV, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
                log.write("EXIT " + str(code) + "\\n")
            if code:
                raise subprocess.CalledProcessError(code, command)

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=SOURCE, env=ENV, text=True).strip()

        if not (SOURCE/".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh BAOMAI_CURRENT_HEADS_BASE.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)

        def verify_source():
            if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
                raise RuntimeError("Source differs. Choose a fresh BAOMAI_CURRENT_HEADS_BASE.")
            for name, expected in SOURCE_HASHES.items():
                if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Pinned source or input differs: " + name)

        def driver(action, *extra):
            verify_source()
            run([sys.executable, SOURCE/"scripts/run_current_heads_r75.py", action,
                 "--root", SOURCE, "--work", WORK, "--inputs", INPUTS,
                 "--source-commit", SOURCE_COMMIT, "--driver-sha", DRIVER_SHA256, *extra])

        verify_source()
        print("Verified source:", SOURCE_COMMIT)
        print("Results directory:", WORK)
        """), cell("markdown", """
        ## 2. Prepare the exact CPU runtime and development inputs

        Package versions, native source, checkpoint bytes, 20 photographs and
        corrected labels are verified. Preparation runs no image inference.
        """), cell("code", """
        CELL_LOG = LOGS/"cell-2-prepare.log"
        from importlib.metadata import version, PackageNotFoundError
        def installed(name):
            try:
                return version(name)
            except PackageNotFoundError:
                return None

        if installed("torch") != "2.10.0+cpu" or installed("torchvision") != "0.25.0+cpu":
            run([sys.executable, "-m", "pip", "install", "--quiet",
                 "--index-url", "https://download.pytorch.org/whl/cpu",
                 "torch==2.10.0+cpu", "torchvision==0.25.0+cpu"])
        required = {"ultralytics":"8.4.182", "numpy":"2.4.6", "opencv-python":"5.0.0.93", "Pillow":"13.0.0"}
        missing = [name+"=="+expected for name, expected in required.items() if installed(name) != expected]
        if missing:
            constraints = WORK/"runtime-constraints.txt"
            constraints.write_text("torch==2.10.0+cpu\\ntorchvision==0.25.0+cpu\\n" +
                                   "".join(name+"=="+expected+"\\n" for name, expected in required.items()))
            run([sys.executable, "-m", "pip", "install", "--quiet", "--constraint", constraints, *missing])
        driver("prepare", "--download")
        """), cell("markdown", """
        ## 3. Compare both native heads and replay the complete measurement

        There are exactly 40 shared full-model forwards, no warmup forwards and
        no optimizer updates. Both native decoders and suppression paths retain
        the fixed cutoff and 300-output limit. Invalid clipped boxes are counted.

        Cached candidate arrays then reproduce native rows and anchor identities.
        An independent inverse-letterbox calculation checks coordinate mapping.
        The same downstream evaluator reports original and corner-averaged views,
        all missed targets, extras, duplicates and five-/ten-pixel corner results.
        """), cell("code", """
        CELL_LOG = LOGS/"cell-3-run.log"
        driver("run")
        summary = json.loads((WORK/"results/summary.json").read_text())
        print("Model forwards:", summary["runtime"]["image_forwards"])
        print(json.dumps(summary["rows"], indent=2))
        print("No model is automatically selected by this notebook.")
        """), cell("markdown", """
        ## 4. Package and download verified results

        This cell repeats the cached-stage and scoring verification without model
        inference, then packages all predictions, traces, identities, source and
        result receipts. It contains no newly trained weights.
        """), cell("code", """
        CELL_LOG = LOGS/"cell-4-package.log"
        driver("package")
        verify_source()
        receipt = json.loads((WORK/"archive-receipt.json").read_text())
        name = receipt["filename"]
        if Path(name).name != name or receipt["source_commit"] != SOURCE_COMMIT or receipt["completed"] is not True:
            raise RuntimeError("Archive receipt identity differs")
        RESULT = WORK/name
        if RESULT.stat().st_size != receipt["bytes"] or hashlib.sha256(RESULT.read_bytes()).hexdigest() != receipt["sha256"]:
            raise RuntimeError("Archive bytes differ")
        print(json.dumps(receipt, indent=2))
        from IPython.display import FileLink, display
        try:
            from google.colab import files
        except ImportError:
            display(FileLink(str(RESULT)))
        else:
            files.download(str(RESULT))
        """)]
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "source_commit": source_commit,
        "driver_sha256": driver_sha, "source_hashes": hashes,
        "CPU_only": True, "image_forward_calls": 40, "optimizer_updates": 0,
    }, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--driver-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    notebook = build(args.source_commit, args.driver_sha, Path(__file__).resolve().parents[1])
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    if len(cells) != 4:
        raise ValueError("Expected four code cells")
    for index, item in enumerate(cells, 1):
        compile("".join(item["source"]), "cell-" + str(index), "exec")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(args.output, args.output.stat().st_size, "bytes; four code cells syntax checked")


if __name__ == "__main__":
    main()
