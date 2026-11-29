#!/usr/bin/env python3
"""Build the four-cell, CPU-only current-checkpoint assignment diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import audit_current_assignment_r74 as study
from build_inference_ablation_r53_notebooks import cell


SPARSE = [
    "/scripts/",
    "/docs/thesis/evidence/current-proposals-r69/",
    "/docs/thesis/evidence/partial-front-r74/",
    "/docs/thesis/evidence/current-assignment-r74/protocol.json",
    "/data/reviews/fronts-2026-11-29-r73/",
]


def build(source_commit, driver_sha, root):
    if re.fullmatch("[0-9a-f]{40}", source_commit) is None or re.fullmatch("[0-9a-f]{64}", driver_sha) is None:
        raise ValueError("Complete published source commit and driver SHA256 are required")
    root = Path(root).resolve()
    if study.sha(root/"scripts/audit_current_assignment_r74.py") != driver_sha:
        raise ValueError("Driver SHA256 differs from the source being packaged")
    if study.read(root/study.PROTOCOL_PATH) != study.protocol():
        raise ValueError("Published protocol differs from the fixed implementation")
    source_hashes = study.source_files(root)
    fixed_paths = [study.PROTOCOL_PATH, study.R73+"/manifest.json",
                   study.PARTIAL+"/development-join-cases.json", study.PARTIAL+"/targets.json.gz",
                   study.PARTIAL+"/misses.json.gz", study.R69+"/traces.json.gz", study.R69+"/repository-storage.json"]
    fixed_paths += [str(p.relative_to(root)) for p in sorted((root/study.R73/"labels").glob("*.txt"))]
    fixed_hashes = {name: study.sha(root/name) for name in fixed_paths}
    cells = [cell("markdown", """
        # R74: understand partial-front scores and box extent

        **CPU only. Run all four code cells.**

        This notebook examines the current PR158 reviewed-label checkpoint on
        the exact 137 training photographs and 20 development photographs.
        The groups remain separate. It performs one frozen forward pass per
        photograph, with no optimizer updates, augmentation or additional views.

        The ordinary one-to-many inference branch is the primary diagnostic.
        Its native assignments, predicted scores, normalized targets, box
        quality and known-corner quality are recorded. The other native branch
        provides a secondary comparison from the same image forwards.

        A final calculation uses the cached boxes to compare the native box
        objective with one fixed CIoU/NWD mixture. It differentiates independent
        box-coordinate tensors. It does not run another image forward or update
        the model. The results describe score supervision and local geometric
        gradients, rather than a new recognition accuracy result.
        """), cell("markdown", """
        ## 1. Load and verify the published source

        Source, reusable inputs and generated results have separate directories.
        To create a fresh run, set `BAOMAI_CURRENT_ASSIGNMENT_BASE` before this
        cell. `BAOMAI_R74_INPUTS` can point to an existing verified input cache.
        Changed source checkouts are preserved and rejected.
        """), cell("code", f"""
        from pathlib import Path
        import hashlib, json, os, subprocess, sys

        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        SOURCE_HASHES = {source_hashes!r}
        FIXED_HASHES = {fixed_hashes!r}
        BASE = Path(os.environ.get("BAOMAI_CURRENT_ASSIGNMENT_BASE", "/content/baomai-current-assignment-r74")).resolve()
        SOURCE, WORK = BASE/"source", BASE/"work"
        INPUTS = Path(os.environ.get("BAOMAI_R74_INPUTS", str(BASE/"inputs"))).resolve()
        LOGS = WORK/"notebook-logs"
        for folder in (BASE, WORK, INPUTS, LOGS):
            folder.mkdir(parents=True, exist_ok=True)
        CELL_LOG = LOGS/"cell-1-source.log"
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE":"1", "GIT_TERMINAL_PROMPT":"0",
               "PYTHONDONTWRITEBYTECODE":"1", "YOLO_CONFIG_DIR":str(WORK/"runtime-config"),
               "CUDA_VISIBLE_DEVICES":""}}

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
                raise RuntimeError("Existing source preserved. Choose a fresh BAOMAI_CURRENT_ASSIGNMENT_BASE.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)

        def verify_source():
            if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
                raise RuntimeError("Source changed. Choose a fresh BAOMAI_CURRENT_ASSIGNMENT_BASE.")
            for name, expected in {{**SOURCE_HASHES, **FIXED_HASHES}}.items():
                if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Pinned source or input differs: " + name)

        def driver(action, *extra):
            verify_source()
            run([sys.executable, SOURCE/"scripts/audit_current_assignment_r74.py", action,
                 "--root", SOURCE, "--work", WORK, "--inputs", INPUTS,
                 "--source-commit", SOURCE_COMMIT, "--driver-sha", DRIVER_SHA256, *extra])

        verify_source()
        print("Verified source:", SOURCE_COMMIT)
        print("Run directory:", WORK)
        """), cell("markdown", """
        ## 2. Prepare the exact CPU runtime and inputs

        Missing or differing packages are installed at the recorded versions.
        The driver verifies the checkpoint, original photographs, exact reviewed
        training labels, R73 development labels and fixed case inventory.
        This preparation performs no model inference.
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
        print("Prepared the exact 137 training and 20 development photographs.")
        """), cell("markdown", """
        ## 3. Run the frozen assignment and cached-box analysis

        Exactly 157 image forwards provide both native branch diagnostics.
        The script checks native assignment outputs and records every selected
        positive, including any zero-weight assignment. The fixed 18 missed-front
        and 50 unmatched-output identities retain their actual assignment owners.

        Box-gradient calculations use the cached one-to-many outputs. Their
        NWD scale comes only from the 3784 unique training boxes. Native loss and
        derivative checks run before the fixed comparison. Anchor statistics and
        per-target statistics remain separate.
        """), cell("code", """
        CELL_LOG = LOGS/"cell-3-audit.log"
        driver("audit")
        summary = json.loads((WORK/"results/summary.json").read_text())
        print("Completed:", summary["completed"])
        print("Image forwards:", summary["invariants"]["image_forwards"])
        gradient = summary["box_gradient_summary"]
        print("Cached-box comparison:", gradient["status"])
        print("Training-derived NWD scale:", gradient["training_scale"]["C_px"], "pixels")
        print("Gradient records:", json.dumps(gradient["counts"], indent=2))
        """), cell("markdown", """
        ## 4. Package and download the verified results

        The archive contains the fixed protocol and source files, exact input
        identities, both native branch traces, case records, and the cached-box
        gradient comparison. It contains no newly trained checkpoint.
        Per-cell subprocess logs are retained in the run directory.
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
            raise RuntimeError("Result archive differs from its receipt")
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
        "driver_sha256": driver_sha, "source_hashes": source_hashes, "fixed_input_hashes": fixed_hashes,
        "CPU_only": True, "image_forward_calls": 157, "optimizer_updates": 0,
    }, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--driver-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    notebook = build(args.source_commit, args.driver_sha, Path(__file__).resolve().parents[1])
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    if len(code_cells) != 4:
        raise ValueError("Notebook must have exactly four code cells")
    for index, item in enumerate(code_cells, 1):
        compile("".join(item["source"]), "cell-"+str(index), "exec")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1)+"\n")
    print(args.output, args.output.stat().st_size, "bytes, four code cells syntax checked")


if __name__ == "__main__":
    main()
