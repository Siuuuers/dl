#!/usr/bin/env python3
"""Build the source-pinned, fixed-seed confirmation of the TRAIN label pair."""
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
PROFILE = "r121-seed47"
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
    "/data/reviews/fronts-2026-12-03-r116/",
    "/data/reviews/training-fronts-2026-12-03-r113/",
    "/docs/thesis/evidence/training-labels-r113/protocol.json",
    "/docs/thesis/evidence/training-seed-r121/protocol.json",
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
        # Confirm the training-label comparison with seed 47

        **Select one GPU runtime, then Run all four code cells.**
        This fixed pair asks whether the two accepted training-label
        corrections retain their benefit under a second training seed.
        The previous completed pair used seed 46. The control uses the exact
        previously consumed labels; the candidate applies the same two-file
        correction to images 41 and 114. No new treatment is added.

        Both arms start from identical supplied epoch-173 weights and use
        the same 142 training images, current model, beta-two QFL and
        established 200-epoch recipe. Control and candidate contain 3999 and
        3998 fronts. The seed changes the training realization conditional
        on the same initializer. This is not random model initialization.
        Paired image order, augmented pixels and unaffected-image labels
        must agree. Only the two reviewed TRAIN files may differ.

        **Plan approximately 3.5–4 hours for the training pair on a comparable
        L4 GPU**, plus setup and evaluation. Each arm has 7200 batches,
        28400 image presentations and 463 optimizer updates. The recorded
        seed-46 L4 pair took about 3.65 hours; this is not a runtime guarantee.

        Final checkpoints are scored against the current R116 reference and
        the frozen R111 replication reference using the same predictions.
        Both contain 666 fronts and 583 complete corner pairs. The current
        R116 reference is primary for reporting; R111 preserves the original
        replication comparison. A favorable reference is never selected
        after seeing the result. No model is automatically promoted.

        All 20 development photographs and 106 TRAIN photographs are retained
        frames from one source video. Their order is preserved, but trimmed
        intervals and time jumps are unknown. These results describe training
        repeatability on reused development material, not unseen-video
        generalization or continuous-frame tracking.
        """), cell("markdown", """
        ## 1. Mount backup storage and verify the fixed source

        Google Drive stores verified completed-arm backups. Interrupted
        partial arms are preserved and are not silently resumed. Drive does
        not prevent Colab from ending a runtime. For a separate execution,
        choose a fresh `BAOMAI_TRAINING_SEED_R121_BASE` and backup folder.
        Source, work, cache and backup folders remain separate. The fresh
        names keep this seed-47 execution separate from the seed-46 return.
        """), cell("code", f'''
        from pathlib import Path
        import hashlib, json, os, re, subprocess, sys
        sys.dont_write_bytecode = True
        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        SOURCE_HASHES = {hashes!r}
        PROFILE = "{PROFILE}"
        TEMPLATE = {template!r}
        if (TEMPLATE or SOURCE_COMMIT == "0" * 40 or DRIVER_SHA256 == "0" * 64
                or not re.fullmatch(r"[0-9a-f]{{40}}", SOURCE_COMMIT)):
            raise RuntimeError("Unreleased authoring template. Open the final source-pinned seed-47 notebook.")

        from google.colab import drive
        drive.mount("/content/drive")
        mounted = Path("/content/drive/MyDrive")
        if not mounted.is_dir():
            raise RuntimeError("Google Drive did not mount. Training has not started.")
        BASE = Path(os.environ.get("BAOMAI_TRAINING_SEED_R121_BASE", "/content/baomai-training-seed-r121")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_TRAINING_SEED_R121_CACHE", "/content/baomai-training-seed-r121-cache")).resolve()
        INPUTS = CACHE / "assets"
        BACKUP = Path(os.environ.get("BAOMAI_TRAINING_SEED_R121_BACKUP", str(mounted / "baomai-training-seed-r121"))).resolve()
        locations = (SOURCE, WORK, CACHE, BACKUP)
        for i, left in enumerate(locations):
            for right in locations[i + 1:]:
                if left == right or left in right.parents or right in left.parents:
                    raise RuntimeError("Source, work, cache and backup must be separate and cannot nest.")
        for directory in (BASE, CACHE, BACKUP):
            directory.mkdir(parents=True, exist_ok=True)
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "47",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "YOLO_CONFIG_DIR": str(WORK / "runtime-config")}}
        def run(arguments, cwd=None):
            subprocess.run(list(map(str, arguments)), cwd=cwd, env=ENV, check=True)
        def git(*arguments):
            return subprocess.check_output(["git", *arguments], cwd=SOURCE, env=ENV, text=True).strip()
        if not (SOURCE / ".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh seed-47 base folder.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved. Choose a fresh seed-47 base folder.")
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
            return [sys.executable, "-B", SCRIPT, action, "--profile", PROFILE,
                    "--source-revision", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256,
                    "--root", SOURCE, "--work", WORK, *extra]
        run(command("source-check"))
        print("Verified immutable source:", SOURCE_COMMIT)
        print("Fixed experiment profile:", PROFILE)
        print("Work:", WORK)
        print("Completed-arm backup:", BACKUP)
        '''), cell("markdown", """
        ## 2. Prepare the fixed labels and check the training pipeline

        Keep the installed compatible Torch/Torchvision pair and install the
        pinned model/image packages. Download verified original images,
        the reviewed-label capsule and one shared supplied initializer.
        The frozen patch changes only two TRAIN label files. The native
        validation monitor remains identical between arms and references.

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
        batch 4, FP32, fixed seed 47, native accumulation, clipping, EMA and
        the established optimizer and QFL schedules. This is fresh
        optimization from pretrained weights, not continuation with the
        historical optimizer state.

        The runner compares actual augmented image tensors and sample order.
        It requires exact label-tensor agreement for every unaffected image
        and preserves both amended-image label traces. Both accepted changes
        must actually reach training. The final epoch is fixed in advance.
        The common supplied validation monitor does not select a checkpoint
        using either revised offline recognition reference.

        Existing epoch logs and complete consumed-batch traces are retained.
        No extra trajectory inference, loss, architecture, sampling rule or
        threshold search is added. Completed compatible arms can be restored
        from verified backups; incomplete work stays preserved.
        """), cell("code", '''
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Select one GPU runtime before starting the full-resolution experiment.")
        if not mounted.is_dir() or not BACKUP.is_dir():
            raise RuntimeError("Persistent backup is unavailable. Training has not started.")
        run(command("run-pair", "--archive", ARCHIVE, "--backup-dir", BACKUP))
        print("Both fixed-seed training arms and their completed backups passed verification.")
        '''), cell("markdown", """
        ## 4. Evaluate and download the evidence

        Evaluate both final EMA checkpoints using full-image inference and
        stored normalization statistics. One-to-one output is primary: score
        strictly above 0.25, post-clipping hard NMS at IoU above 0.50, and
        reference matching at IoU at least 0.50. Point confidence is at least
        0.50; missed or unusable complete pairs remain in the denominator.

        The same 40 image forwards supply both output heads and both frozen
        references. Report R116 as the current primary reference and R111 as
        the replication reference. Each has 666 fronts and 583 complete pairs.
        Scoring the second reference adds no model call.

        Read misses, duplicate extras, other extras and total extras together,
        alongside every gained/lost reference and the corner outcomes. Compare
        the seed-47 label effect with the archived seed-46 effect; retain null
        and mixed outcomes. Two paired realizations do not establish precise
        seed statistics, independent scenes or guaranteed improvement. There
        is no automatic best-seed selection or model promotion.

        The download includes checkpoints, saved predictions, input traces,
        both references, provenance and verification records. Extract only
        the outer upload ZIP and return every enclosed manifest and wrapped
        part ZIP unchanged. If automatic download does not start, download
        the printed upload ZIP from Colab's Files panel.
        """), cell("code", '''
        run(command("evaluate", "--archive", ARCHIVE))
        run(command("verify-evaluation", "--archive", ARCHIVE))
        run(command("package", "--archive", ARCHIVE))
        run(command("verify-package", "--archive", ARCHIVE))
        RETURN = WORK / "baomai-training-seed-r121-upload.zip"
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
        "experiment": "training-seed-r121", "profile": PROFILE, "seed": 47,
        "primary_reference": "r116", "replication_reference": "r111", "template": template,
        "full_experiment_executed": False, "accuracy_result_available": False,
        "training_required": True, "colab": {"name": "baomai_training_seed_r121.ipynb", "provenance": []}}}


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
        compile("".join(c["source"]), f"<r121-cell-{i}>", "exec")
    target = args.output or ROOT / "notebooks/baomai_training_seed_r121.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1) + "\n")
    print(json.dumps({"path": str(target), "source_commit": args.source_commit,
                      "driver_sha256": driver_sha, "profile": PROFILE, "template": args.template,
                      "code_cells": len(code), "python_dependencies": len(notebook["metadata"]["source_files_sha256"])}))


if __name__ == "__main__":
    main()
