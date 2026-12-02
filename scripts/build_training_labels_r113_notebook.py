#!/usr/bin/env python3
"""Build a four-cell, immutable-source training-label comparison notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell

ROOT = Path(__file__).resolve().parents[1]
DRIVER = "scripts/run_training_labels_r113.py"
SPARSE = [
    "/scripts/", "/metadata/", "/models/cassette_lower_yolo26s_pose.yaml",
    "/data/manifest.json", "/data/labels/",
    "/data/candidates/front-review-2026-11-26-r37/",
    "/data/references/sequence-refined-reference-2026-11-18/",
    "/data/references/visible-front-completion-2026-11-14/",
    "/data/reviews/fronts-2026-11-26-r38/",
    "/data/reviews/fronts-2026-11-27-r48/",
    "/data/reviews/fronts-2026-11-27-r50/",
    "/data/reviews/additional-fronts-2026-11-27-r47/",
    "/results/review/front-review-20261126-r38/row-maps.json",
    "/data/reviews/fronts-2026-11-29-r73/",
    "/data/reviews/fronts-2026-12-03-r111/",
    "/data/reviews/training-fronts-2026-12-03-r113/",
    "/docs/thesis/evidence/training-labels-r113/protocol.json",
]


def source_files(root, *, template=False):
    pending = {Path(__file__).name, Path(DRIVER).name}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / "scripts" / name
        if template and name == Path(DRIVER).name and not path.exists():
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing regular Python dependency: " + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([v.name for v in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                local = module.split(".")[0] + ".py"
                if (root / "scripts" / local).is_file():
                    pending.add(local)
    return {"scripts/" + name: hashlib.sha256((root / "scripts" / name).read_bytes()).hexdigest()
            for name in sorted(seen)}


def build(source_commit, driver_sha, *, template=False):
    if (not re.fullmatch(r"[0-9a-f]{40}", source_commit or "")
            or not re.fullmatch(r"[0-9a-f]{64}", driver_sha or "")):
        raise ValueError("Complete source and driver hashes are required")
    if not template and (source_commit == "0" * 40 or driver_sha == "0" * 64):
        raise ValueError("A runnable notebook requires immutable published source")
    hashes = source_files(ROOT, template=template)
    if not template and hashes.get(DRIVER) != driver_sha:
        raise ValueError("Driver hash differs from local source closure")
    notice = ("**Unreleased authoring template. The first cell stops before any download or training.**\n\n"
              if template else "")
    cells = [cell("markdown", notice + """
        # Test the two corrected training annotations

        **Select one GPU runtime, then Run all four code cells.**
        This experiment tests whether the accepted training-label corrections
        improve the current cassette detector. The control uses the exact
        previously consumed labels. The candidate narrows the separate front
        in image 41 and joins image 114's cap to its existing cassette owner.

        Both arms start from identical supplied epoch-173 weights and use the
        same 142 training images, current model, beta-two QFL and established
        200-epoch recipe. Control and candidate have 3999 and 3998 fronts.
        Training image pixels, augmentation, ordering and unaffected-image
        label tensors must agree. Only the two reviewed files may differ.

        **Plan approximately 3.5–4 hours of training on a comparable T4 GPU,**
        plus setup and evaluation. Each arm has 7200 batches, 28400 image
        presentations and 463 optimizer updates. This estimate comes from the
        preceding completed run and is not a Colab runtime guarantee.

        The final checkpoints are measured against the same current 666-front
        reference on 20 development images. No new accuracy result exists
        until this pair completes, and no model is automatically promoted.
        """), cell("markdown", """
        ## 1. Mount backup storage and verify the fixed source

        Google Drive stores verified completed-arm backups. Interrupted
        partial arms are preserved and are not silently resumed. Drive does
        not prevent Colab from ending a runtime. For a separate execution,
        choose a fresh `BAOMAI_TRAINING_LABELS_R113_BASE` and backup folder.
        Source, work, cache and backup folders remain separate.
        """), cell("code", f'''
        from pathlib import Path
        import hashlib, json, os, re, subprocess, sys
        sys.dont_write_bytecode = True
        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        SOURCE_HASHES = {hashes!r}
        TEMPLATE = {template!r}
        if (TEMPLATE or SOURCE_COMMIT == "0" * 40 or DRIVER_SHA256 == "0" * 64
                or not re.fullmatch(r"[0-9a-f]{{40}}", SOURCE_COMMIT)):
            raise RuntimeError("Unreleased authoring template. Open the final source-pinned R113 notebook.")

        from google.colab import drive
        drive.mount("/content/drive")
        mounted = Path("/content/drive/MyDrive")
        if not mounted.is_dir():
            raise RuntimeError("Google Drive did not mount. Training has not started.")
        BASE = Path(os.environ.get("BAOMAI_TRAINING_LABELS_R113_BASE", "/content/baomai-training-labels-r113")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_TRAINING_LABELS_R113_CACHE", "/content/baomai-training-labels-r113-cache")).resolve()
        INPUTS = CACHE / "assets"
        BACKUP = Path(os.environ.get("BAOMAI_TRAINING_LABELS_R113_BACKUP", str(mounted / "baomai-training-labels-r113"))).resolve()
        locations = (SOURCE, WORK, CACHE, BACKUP)
        for i, left in enumerate(locations):
            for right in locations[i + 1:]:
                if left == right or left in right.parents or right in left.parents:
                    raise RuntimeError("Source, work, cache and backup must be separate and cannot nest.")
        for directory in (BASE, CACHE, BACKUP):
            directory.mkdir(parents=True, exist_ok=True)
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "46",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "YOLO_CONFIG_DIR": str(WORK / "runtime-config")}}
        def run(arguments, cwd=None):
            subprocess.run(list(map(str, arguments)), cwd=cwd, env=ENV, check=True)
        def git(*arguments):
            return subprocess.check_output(["git", *arguments], cwd=SOURCE, env=ENV, text=True).strip()
        if not (SOURCE / ".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh R113 base folder.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved. Choose a fresh R113 base folder.")
        run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
        run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
        SCRIPT = SOURCE / "{DRIVER}"
        def verify_source():
            if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
                raise RuntimeError("Pinned source changed. Existing files are preserved.")
            for name, expected in SOURCE_HASHES.items():
                p = SOURCE / name
                if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Pinned Python dependency differs: " + name)
        def command(action, *extra):
            verify_source()
            return [sys.executable, "-B", SCRIPT, action, "--source-revision", SOURCE_COMMIT,
                    "--script-sha256", DRIVER_SHA256, "--root", SOURCE, "--work", WORK, *extra]
        run(command("source-check"))
        print("Verified immutable source:", SOURCE_COMMIT)
        print("Work:", WORK)
        print("Completed-arm backup:", BACKUP)
        '''), cell("markdown", """
        ## 2. Prepare the fixed labels and check the training pipeline

        Keep the installed compatible Torch/Torchvision pair and install the
        pinned model/image packages. Download verified source images, the
        existing reviewed-label capsule and one shared supplied initializer.
        The frozen patch changes only two training-label files. Development
        labels used by the native monitor remain identical between arms.

        A disposable two-minibatch CPU prefix per arm uses a reduced input
        size to check construction, finite loss, real parameter updates and
        common image input pairing. Native loader checks bind every staged
        label coordinate and count. Prefix models are discarded before the
        measured runs and produce no accuracy claim.
        """), cell("code", '''
        from importlib.metadata import version
        import torch
        verify_source()
        constraints = BASE / "torch-constraints.txt"
        constraints.write_text("".join(f"{name}=={version(name)}\\n" for name in ("torch", "torchvision")))
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", constraints,
             "ultralytics==8.4.182", "opencv-python==5.0.0.93", "numpy==2.4.6", "Pillow==13.0.0"])
        verify_source()
        sys.path.insert(0, str(SOURCE / "scripts"))
        import audit_additional_front_pilot_r47_results as prior
        ARCHIVE = prior.obtain_archive(CACHE / "pr137")
        run(command("prepare", "--archive", ARCHIVE, "--inputs-dir", INPUTS, "--download-inputs"))
        run(command("cpu-prefix", "--archive", ARCHIVE, "--role", "reference", "--backup-dir", BACKUP))
        run(command("cpu-prefix", "--archive", ARCHIVE, "--role", "candidate", "--backup-dir", BACKUP))
        print("Fixed data and both reduced-resolution CPU prefixes passed.")
        print("Full-resolution paired training has not started.")
        '''), cell("markdown", """
        ## 3. Train the matched pair

        A disposable four-minibatch GPU prefix per arm checks the planned
        full input setting. The measured arms then start independently from
        the same supplied checkpoint and run 200 epochs each. They retain
        batch 4, FP32, seed 46, native accumulation, clipping, EMA and the
        established optimizer and QFL schedules. This is fresh optimization
        from pretrained weights, not random initialization or recovery of
        historical optimizer state.

        The runner compares actual augmented image tensors and sample order.
        It requires exact label-tensor agreement for every unaffected image
        and preserves both amended-image label traces. Both accepted changes
        must actually reach training. The fixed final epoch is selected.
        The common supplied validation monitor does not select a checkpoint
        using the corrected offline recognition results.

        Completed compatible arms can be restored from verified backups.
        Incomplete work is retained rather than accepted as a completed arm.
        """), cell("code", '''
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Select one GPU runtime before starting the full-resolution experiment.")
        if not mounted.is_dir() or not BACKUP.is_dir():
            raise RuntimeError("Persistent backup is unavailable. Training has not started.")
        run(command("run-pair", "--archive", ARCHIVE, "--backup-dir", BACKUP))
        print("Both labels-only fixed-budget training arms and their completed backups passed verification.")
        '''), cell("markdown", """
        ## 4. Evaluate and download the evidence

        Evaluate both final EMA checkpoints using the same full-image
        inference and stored normalization statistics. One-to-one output is
        primary. Its score gate is strictly above 0.25 and post-clipping NMS
        uses IoU 0.50. Match boxes at IoU at least 0.50 against the common
        666-front reference. Point confidence is at least 0.50, and missed
        complete pairs stay in the 583-pair corner denominator.

        Read misses, duplicate extras and other extras together, alongside
        all gained/lost identities and corner results. Training corrects only
        two files, so a large improvement is not assumed. These repeatedly
        used images support a development comparison, not a new-capture test.

        The download includes checkpoints, saved predictions, input traces,
        provenance and verification records. Extract only the outer upload
        ZIP and return every enclosed manifest and wrapped part ZIP. Keep
        the parts unchanged. If the automatic download does not start, use
        Colab's Files panel to download the printed upload ZIP path.
        """), cell("code", '''
        run(command("evaluate", "--archive", ARCHIVE))
        run(command("verify-evaluation", "--archive", ARCHIVE))
        run(command("package", "--archive", ARCHIVE))
        run(command("verify-package", "--archive", ARCHIVE))
        RETURN = WORK / "baomai-training-labels-r113-upload.zip"
        if not RETURN.is_file():
            raise RuntimeError("Verified return archive is missing. Preserve the work folder.")
        print("Verified return:", RETURN)
        from google.colab import files
        files.download(str(RETURN))
        ''')]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "source_commit": source_commit,
        "driver_sha256": driver_sha, "source_files_sha256": hashes,
        "experiment": "training-labels-r113", "template": template,
        "full_experiment_executed": False, "accuracy_result_available": False,
        "training_required": True, "colab": {"name": "baomai_training_labels_r113.ipynb", "provenance": []}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", default="0" * 40)
    parser.add_argument("--template", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = ROOT / DRIVER
    driver_sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "0" * 64
    notebook = build(args.source_commit, driver_sha, template=args.template)
    if not args.template:
        for name, expected in notebook["metadata"]["source_files_sha256"].items():
            data = subprocess.check_output(["git", "show", args.source_commit + ":" + name], cwd=ROOT)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Immutable source differs from notebook dependency: " + name)
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    if len(code) != 4:
        raise ValueError("Expected four code cells")
    for i, c in enumerate(code, 1):
        compile("".join(c["source"]), f"<r113-cell-{i}>", "exec")
    target = args.output or ROOT / "notebooks/baomai_training_labels_r113.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1) + "\n")
    print(json.dumps({"path": str(target), "source_commit": args.source_commit,
                      "driver_sha256": driver_sha, "template": args.template,
                      "code_cells": len(code), "python_dependencies": len(notebook["metadata"]["source_files_sha256"])}))


if __name__ == "__main__":
    main()
