#!/usr/bin/env python3
"""Build a four-cell fresh paired native-optimizer observation notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell
from build_one2one_background_r95_notebook import SPARSE as R95_SPARSE

ROOT = Path(__file__).resolve().parents[1]
DRIVER = "scripts/run_optimizer_observer_r98.py"
SPARSE = [*R95_SPARSE,
          "/docs/thesis/evidence/one2one-background-r95/published-native-cpu-guard.json",
          "/docs/thesis/evidence/optimizer-observer-r98/"]


def source_files(root, *, template=False):
    """Find the builder/driver's local Python imports without executing them."""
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
            raise ValueError("Missing regular source dependency: " + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([item.name for item in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                candidate = module.split(".")[0] + ".py"
                if (root / "scripts" / candidate).is_file():
                    pending.add(candidate)
    return {"scripts/" + name: hashlib.sha256((root / "scripts" / name).read_bytes()).hexdigest()
            for name in sorted(seen)}


def build(source_commit, driver_sha, template=False):
    if (not re.fullmatch(r"[0-9a-f]{40}", source_commit or "")
            or not re.fullmatch(r"[0-9a-f]{64}", driver_sha or "")):
        raise ValueError("Complete source and driver hashes are required")
    if not template and (source_commit == "0" * 40 or driver_sha == "0" * 64):
        raise ValueError("A final notebook requires a published source and driver pin")
    hashes = source_files(ROOT, template=template)
    if not template and hashes.get(DRIVER) != driver_sha:
        raise ValueError("Driver SHA does not match the local dependency closure")
    notice = ("**Unreleased authoring template.** The first cell stops before any download or run. "
              "Use the final source-pinned notebook when it is published.\n\n" if template else "")
    cells = [cell("markdown", """
        # Observe real optimizer updates in cassette recognition

        **Select one GPU runtime, then run the four code cells in order.**
        This is a fresh paired instrumentation experiment. The reference keeps
        QFL beta 2; the candidate uses exponent 1 only on actual background
        assignments in the one-to-one branch. Both branches' foreground terms
        and the candidate one-to-many branch keep the reference objective.

        Both arms start afresh from the same epoch173 initializer and use the
        same 142 training photographs, 3999 reviewed fronts, seed and native
        30-epoch recipe. The observer records real accumulated gradients,
        clipping, classifier-block AdamW state and parameter changes at the
        prespecified optimizer updates **5, 40 and 80**.

        Up to three targets per capture are selected from annotations before
        predictions. Their classifier Jacobian projections describe a local
        first-order effect of the actual update with features held fixed.
        They are not exact full-model logit changes. Native owner assignments
        and soft targets are recorded rather than assumed identical between arms.

        This does not resume or reconstruct the historical R95 trajectory and
        is not a new claim of improved recognition. New development results are
        available only after the fresh run returns and passes verification.
        No model is automatically promoted.
        """), cell("markdown", """
        ## 1. Mount backup storage and load the fixed source

        The notebook verifies one immutable commit, the driver and its local
        Python dependency closure before using the implementation. It preserves
        changed or incompatible existing files. For a separate run, set
        `BAOMAI_OPTIMIZER_OBSERVER_R98_BASE` to a fresh folder before this cell.
        Source, work, download cache and Drive backups must remain separate.

        Completed compatible arms can be restored only after verification.
        Partial training is preserved and is not treated as a resumable arm.
        Drive backup does not prevent Colab from dropping its runtime.
        """), cell("code", f'''
        from pathlib import Path
        import hashlib, json, os, re, subprocess, sys
        sys.dont_write_bytecode = True
        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        SOURCE_HASHES = {hashes!r}
        TEMPLATE = {template!r}
        if (TEMPLATE or not re.fullmatch(r"[0-9a-f]{{40}}", SOURCE_COMMIT)
                or SOURCE_COMMIT == "0" * 40 or DRIVER_SHA256 == "0" * 64):
            raise RuntimeError("Unreleased authoring template: open the final source-pinned R98 notebook.")

        from google.colab import drive
        drive.mount("/content/drive")
        mounted = Path("/content/drive/MyDrive")
        if not mounted.is_dir():
            raise RuntimeError("Google Drive did not mount. A persistent backup is required.")
        BASE = Path(os.environ.get("BAOMAI_OPTIMIZER_OBSERVER_R98_BASE",
                                   "/content/baomai-optimizer-observer-r98")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_OPTIMIZER_OBSERVER_R98_CACHE",
                                    "/content/baomai-optimizer-observer-r98-cache")).resolve()
        INPUTS = CACHE / "assets"
        BACKUP = (mounted / "baomai-optimizer-observer-r98").resolve()
        locations = (SOURCE, WORK, CACHE, BACKUP)
        for index, left in enumerate(locations):
            for right in locations[index + 1:]:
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
                raise RuntimeError("Existing source preserved. Choose a fresh R98 base folder.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved. Choose a fresh R98 base folder.")
        run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
        run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
        SCRIPT = SOURCE / "{DRIVER}"
        def verify_source():
            if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
                raise RuntimeError("The pinned source checkout changed. Existing files are preserved.")
            for name, expected in SOURCE_HASHES.items():
                path = SOURCE / name
                if (not path.is_file() or path.is_symlink()
                        or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
                    raise RuntimeError("Pinned Python dependency differs: " + name)
            if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != DRIVER_SHA256:
                raise RuntimeError("Pinned R98 driver differs.")
        def command(action, *extra):
            verify_source()
            return [sys.executable, "-B", SCRIPT, action, "--source", SOURCE_COMMIT,
                    "--script-sha", DRIVER_SHA256, "--root", SOURCE, "--work", WORK,
                    "--archive", ARCHIVE, "--inputs", INPUTS, *extra]
        verify_source()
        print("Verified immutable source:", SOURCE_COMMIT)
        print("Results:", WORK)
        print("Persistent backup:", BACKUP)
        '''), cell("markdown", """
        ## 2. Prepare the fixed data and check observer passivity

        Preserve the installed compatible Torch/Torchvision pair and install
        the pinned image-processing and native-model packages. Download the
        verified original inputs and initializer through the existing archive
        helpers. Staging must confirm identical images and labels in both arms,
        including the 13 empty training photographs. The immutable recorded R95
        loss-differentiation guard is verified with its original provenance;
        the CPU loader inventory is checked again. That earlier loss guard is
        reused evidence, not an additional new model run.

        The bounded CPU guard compares observer off/on in each arm at a
        reduced 320-pixel input setting. Each disposable run consumes six
        native training batches and performs five actual optimizer updates:
        24 training forwards and 20 updates across the four runs. The guard
        retains the planned 30-epoch schedule and checks the first accumulated
        update. Extra diagnostic derivative calls are counted separately.

        This is an implementation check at reduced resolution. It must confirm
        unchanged native training states and consumed tensors when observation
        is enabled; it produces no recognition-accuracy result. The full-size
        GPU resource check follows in the next cell.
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
        run(command("prepare"))
        run(command("cpu-guard"))
        print("Verified fixed input staging and bounded observer passivity.")
        print("CPU verification is complete; the fresh full-size paired run has not started.")
        '''), cell("markdown", """
        ## 3. Train the fresh pair and capture real updates

        A separate full-resolution six-batch resource check precedes the two
        fresh training arms. Each arm then starts again from epoch173 and runs
        the unchanged native FP32 AdamW recipe: seed 46, batch 4, input setting
        1280, 30 epochs, 1080 consumed batches, 80 real updates and 4260 image
        presentations. Every consumed image and target tensor is fingerprinted
        and compared between arms. Native accumulation, clipping, branch
        scheduling and EMA remain active.

        Capture updates 5, 40 and 80 at global zero-based batches 5, 430 and
        1070. The final nine batches 1071–1079 are consumed without another
        optimizer update; no end-of-training flush is added. Lightweight
        receipts cover every actual update, including accumulation windows.

        Saved states cover the one-to-one classifier block and the global
        clipping/optimizer metadata needed to interpret its realized change.
        These diagnostic states are not full resumable training checkpoints.
        Backup verification must include every observation file as well as the
        final native EMA checkpoint. Interrupted partial arms are preserved.
        """), cell("code", '''
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Select one GPU runtime before the fresh paired training run.")
        if not mounted.is_dir() or not BACKUP.is_dir():
            raise RuntimeError("Persistent Drive backup is unavailable; training has not started.")
        run(command("train-pair", "--backup", BACKUP))
        print("Fresh paired training, observation and completed-arm backup checks passed.")
        print("Prespecified captures: updates 5, 40 and 80. Final development evaluation follows.")
        '''), cell("markdown", """
        ## 4. Verify, evaluate and download the complete evidence

        Verify the real AdamW-state arithmetic and saved classifier Jacobian
        projections before interpreting them. Each projection describes the
        triggering batch with fixed features; it does not isolate all earlier
        foreground/background contributions or explain every historical miss.

        The fixed final native EMA checkpoints are evaluated on the same 20
        original development images. One shared forward records both native
        heads. The one-to-one recipe uses top300 selection, strict score above
        0.25 and postclip suppression above IoU 0.50. The one-to-many comparator
        retains native IoU 0.70 NMS and postclip IoU 0.70 then 0.50 suppression.
        Fresh matches use the R73 primary and R50 sensitivity references.

        Report missed fronts, duplicates and other extras separately, with
        gained/lost identities and secondary corner outcomes. Final outcomes
        are fresh development evidence, not a historical replay or a model
        promotion decision.

        Packaging verifies sources, inputs, receipts, all observation arrays,
        predictions and both final checkpoints. Download the single outer ZIP,
        extract it and return all its contents together. Keep the bounded
        evidence-part and modelpart ZIPs wrapped and in their original order.
        """), cell("code", '''
        run(command("evaluate"))
        run(command("package"))
        RETURN = WORK / "baomai-optimizer-observer-r98-upload.zip"
        if not RETURN.is_file():
            raise RuntimeError("Verified R98 upload ZIP is missing; preserve the work folder.")
        print("Verified return archive:", RETURN)
        print("Extract the outer ZIP and return every enclosed manifest and part ZIP together.")
        from google.colab import files
        files.download(str(RETURN))
        ''')]
    if template:
        cells[0] = cell("markdown", notice + "".join(cells[0]["source"]))
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "source_commit": source_commit,
        "driver_sha256": driver_sha, "source_files_sha256": hashes,
        "experiment": "optimizer-observer-r98", "prepared_not_executed": True,
        "training_required": True, "accuracy_result_available": False,
        "historical_training_replay": False, "capture_optimizer_updates": [5, 40, 80],
        "template": template,
        "colab": {"name": "baomai_optimizer_observer_r98.ipynb", "provenance": []}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", default="0" * 40)
    parser.add_argument("--template", action="store_true",
                        help="Build an unreleased, non-executable authoring template")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    driver_path = ROOT / DRIVER
    driver_sha = (hashlib.sha256(driver_path.read_bytes()).hexdigest()
                  if driver_path.is_file() else "0" * 64)
    notebook = build(args.source_commit, driver_sha, args.template)
    if not args.template:
        for name, expected in notebook["metadata"]["source_files_sha256"].items():
            data = subprocess.check_output(["git", "show", args.source_commit + ":" + name], cwd=ROOT)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Requested immutable source differs: " + name)
    code = [item for item in notebook["cells"] if item["cell_type"] == "code"]
    if len(code) != 4:
        raise ValueError("R98 notebook must have exactly four code cells")
    for index, item in enumerate(code, 1):
        compile("".join(item["source"]), f"<r98-cell-{index}>", "exec")
    target = args.output or ROOT / "notebooks/baomai_optimizer_observer_r98.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1) + "\n")
    print(json.dumps({"path": str(target), "source_commit": args.source_commit,
                      "driver_sha256": driver_sha, "template": args.template,
                      "code_cells": len(code), "python_dependencies": len(notebook["metadata"]["source_files_sha256"])}))


if __name__ == "__main__":
    main()
