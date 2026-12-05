#!/usr/bin/env python3
"""Build one immutable-source notebook for the fixed R127 rotation comparison.

Publish the runner, helpers, builder and protocol first. Then pass that complete
source commit to this builder and publish the generated notebook in a second
commit. No executable notebook is emitted for a placeholder or mismatched source.
"""

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True
from build_inference_ablation_r53_notebooks import cell
from build_training_seed_r121_notebook import SPARSE as PREVIOUS_SPARSE

ROOT = Path(__file__).resolve().parents[1]
DRIVER = "scripts/run_training_rotation_r127.py"
PROTOCOL = "docs/thesis/evidence/training-rotation-r127/protocol.json"
DESIGN = "docs/thesis/evidence/training-recovery-return-r125/rotation-ablation-design.json"
DESIGN_SHA256 = "60efb89f5e2a1e0589235324e8a4940a5c4423fdc2959f2b08eb4cf5d61a8704"
FROZEN_FILES = [PROTOCOL, DESIGN]
SPARSE = list(dict.fromkeys([*PREVIOUS_SPARSE, "/" + PROTOCOL, "/" + DESIGN]))
DELIVERY_MEMBERS = (
    "staging.json", "paired-training-trace.json", "evaluation/summary.json",
    "cpu-prefix-reference/receipt.json", "cpu-prefix-candidate/receipt.json",
    "trial-reference/receipt.json", "trial-candidate/receipt.json",
    "reference/receipt.json", "candidate/receipt.json",
)
FULL_RETURN_NAME = "baomai-training-rotation-r127-upload.zip"
DIAGNOSTICS_NAME = "baomai-training-rotation-r127-diagnostics.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def retain_result_delivery(work, backup):
    """Retain an already verified complete bundle and a small metadata-only ZIP.

    The caller runs the runner's verify-package first. This helper only checks,
    copies and binds bytes; it does not repeat model or evaluation verification.
    Existing conflicting files are never overwritten, and exclusive creation
    prevents replacing a destination that appears between checking and writing.
    """
    work, backup = Path(work).resolve(), Path(backup).resolve()
    if work == backup or work in backup.parents or backup in work.parents:
        raise ValueError("Work and backup must be separate and cannot nest")
    full_source = work / FULL_RETURN_NAME
    for path in [full_source, *(work / name for name in DELIVERY_MEMBERS)]:
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing regular completed-result file: " + str(path))
    full_hash, full_size = file_digest(full_source), full_source.stat().st_size
    members = {name: (work / name).read_bytes() for name in DELIVERY_MEMBERS}
    manifest = {
        "schema": "training-rotation-r127-diagnostics-delivery-v1",
        "experiment": "training-rotation-r127",
        "scope": "metadata_only; byte-bound delivery after the caller's verify-package",
        "members": {name: {"sha256": digest(data), "bytes": len(data)}
                    for name, data in sorted(members.items())},
        "complete_bundle": {"file": FULL_RETURN_NAME, "sha256": full_hash, "bytes": full_size,
                            "retention": "retained in the notebook's BACKUP/final-return folder; not inside this diagnostics ZIP"},
        "raw_arrays_and_weights_remain_in_complete_bundle": True,
        "excluded_from_diagnostics": ["raw_arrays", "images", "model_weights"],
        "independent_array_or_model_replay_requires_complete_bundle": True,
        "model_or_evaluation_replay_performed_by_delivery_helper": False,
    }
    members["diagnostics-manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(members.items()):
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, data, compresslevel=9)
    diagnostics = buffer.getvalue()
    diagnostics_hash = digest(diagnostics)
    destination = backup / "final-return"
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError("Conflicting final-return destination preserved: " + str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    full_target, small_target = destination / FULL_RETURN_NAME, destination / DIAGNOSTICS_NAME
    planned = [(full_target, full_hash, full_size),
               (small_target, diagnostics_hash, len(diagnostics))]
    # Check both destinations before writing either, so an ordinary conflict is
    # reported without producing a new companion file.
    for path, expected_hash, expected_size in planned:
        if path.exists() or path.is_symlink():
            if (not path.is_file() or path.is_symlink() or path.stat().st_size != expected_size
                    or file_digest(path) != expected_hash):
                raise ValueError("Conflicting existing result preserved: " + str(path))
    if not full_target.exists():
        with full_source.open("rb") as source, full_target.open("xb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
    if full_target.stat().st_size != full_size or file_digest(full_target) != full_hash:
        raise ValueError("Retained full bundle failed SHA-256 verification: " + str(full_target))
    if not small_target.exists():
        with small_target.open("xb") as target:
            target.write(diagnostics)
    if small_target.stat().st_size != len(diagnostics) or file_digest(small_target) != diagnostics_hash:
        raise ValueError("Retained diagnostics failed SHA-256 verification: " + str(small_target))
    return {"diagnostics_zip": str(small_target), "diagnostics_sha256": diagnostics_hash,
            "diagnostics_bytes": len(diagnostics), "complete_bundle_zip": str(full_target),
            "complete_bundle_sha256": full_hash, "complete_bundle_bytes": full_size,
            "metadata_members": list(DELIVERY_MEMBERS)}


def delivery_fixture():
    """Exercise delivery reuse and conflict rejection using synthetic bytes only."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="r127-delivery-fixture-") as folder:
        root = Path(folder)
        work, backup = root / "work", root / "backup"
        work.mkdir()
        for name in DELIVERY_MEMBERS:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"synthetic_delivery_fixture": name}) + "\n")
        with zipfile.ZipFile(work / FULL_RETURN_NAME, "w") as archive:
            archive.writestr("fixture-only.txt", "No actual model, arrays or training results.\n")
        first = retain_result_delivery(work, backup)
        paths = [Path(first[key]) for key in ("diagnostics_zip", "complete_bundle_zip")]
        originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
        if retain_result_delivery(work, backup) != first:
            raise AssertionError("Same-content delivery did not reuse the same result")
        if any((path.read_bytes(), path.stat().st_mtime_ns) != old for path, old in originals.items()):
            raise AssertionError("Same-content reuse rewrote an existing result")
        with zipfile.ZipFile(first["diagnostics_zip"]) as archive:
            if set(archive.namelist()) != set(DELIVERY_MEMBERS) | {"diagnostics-manifest.json"}:
                raise AssertionError("The compact ZIP included an unexpected member")
            manifest = json.loads(archive.read("diagnostics-manifest.json"))
            for name, item in manifest["members"].items():
                data = archive.read(name)
                if item != {"sha256": digest(data), "bytes": len(data)}:
                    raise AssertionError("A diagnostics member hash or size differs")
            if manifest["complete_bundle"]["sha256"] != first["complete_bundle_sha256"]:
                raise AssertionError("The compact manifest does not bind the complete bundle")
        rejected = []
        for name in ("evaluation/summary.json", FULL_RETURN_NAME):
            path, previous = work / name, (work / name).read_bytes()
            path.write_bytes(previous + b"changed-content-fixture\n")
            try:
                retain_result_delivery(work, backup)
            except ValueError as error:
                if "Conflicting existing result preserved" not in str(error):
                    raise
                rejected.append(name)
            else:
                raise AssertionError("Changed content overwrote a retained result: " + name)
            finally:
                path.write_bytes(previous)
            if any((p.read_bytes(), p.stat().st_mtime_ns) != old for p, old in originals.items()):
                raise AssertionError("Conflict rejection modified retained result bytes")
        return {"scope": "synthetic delivery only; no model, images, arrays or training",
                "same_content_reused_without_rewrite": True, "changed_content_rejected": rejected,
                "metadata_member_count": len(DELIVERY_MEMBERS), "zip_member_count": len(DELIVERY_MEMBERS) + 1,
                "member_hashes_verified": True, "complete_bundle_hash_bound": True,
                "diagnostics_bytes": first["diagnostics_bytes"]}


def source_files(root):
    """Include local Python imports recursively, including imports inside functions."""
    pending = {Path(__file__).name, Path(DRIVER).name,
               "audit_additional_front_pilot_r47_results.py"}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / "scripts" / name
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
    paths = [*("scripts/" + name for name in sorted(seen)), *FROZEN_FILES]
    for name in paths:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing regular source dependency: " + name)
    result = {name: digest((root / name).read_bytes()) for name in sorted(paths)}
    if result[DESIGN] != DESIGN_SHA256:
        raise ValueError("The immutable R125 rotation design changed")
    return result


def verify_commit(root, source_commit, hashes):
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit or "") or source_commit == "0" * 40:
        raise ValueError("A complete, non-placeholder published source commit is required")
    actual = subprocess.check_output(
        ["git", "rev-parse", source_commit + "^{commit}"], cwd=root, text=True
    ).strip()
    if actual != source_commit:
        raise ValueError("The source pin does not name the exact commit")
    for name, expected in hashes.items():
        original = subprocess.check_output(["git", "show", source_commit + ":" + name], cwd=root)
        if digest(original) != expected:
            raise ValueError("Immutable source differs from notebook dependency: " + name)


def build(source_commit, *, root=ROOT):
    hashes = source_files(root)
    verify_commit(root, source_commit, hashes)
    driver_sha = hashes[DRIVER]
    cells = [cell("markdown", """
        # Does removing added training rotation help?

        **Select one GPU runtime, then Run all four code cells.** This notebook
        performs one fixed comparison: random training rotation of ±5° versus
        0°. Both arms use the accepted corrected labels, the same supplied
        epoch-173 initializer, seed 47, current model, beta-two QFL, and the
        established 200-epoch recipe. Only the `degrees` setting changes.

        This does **not** straighten photos during use. The 0° arm keeps every
        real slant already present in the source photos. Images and transformed
        labels can differ between arms because rotation is the treatment; the
        runner checks source image order, original labels, and the realized
        non-rotation augmentation draws instead of demanding equal pixels.

        Each arm uses 142 training images, 3998 fronts, 7200 batches and 463
        optimizer updates. Plan for several hours and enough uninterrupted
        runtime to finish each arm. Completed arms are backed up to Drive and
        verified before reuse. **An interrupted partial arm must restart from
        the shared initializer; this notebook does not resume partial training.**

        The final fixed checkpoints are evaluated against R116 (primary) and
        R111 (replication) with the same 40 image forwards. Both references have
        666 fronts and 583 complete corner pairs. Report misses and total extras
        together, retain corner outcomes and tradeoffs, and do not automatically
        promote a model or try another seed. These reused development frames
        are not an unseen-video test.
        """), cell("markdown", """
        ## 1. Mount backup storage and verify the fixed source

        The default folders keep this experiment separate from earlier runs.
        Re-running this notebook reuses only verified, compatible completed
        work. If incomplete work is found, it is preserved and execution stops.
        Choose a fresh work location or explicitly relocate the partial arm
        before restarting it; no partial checkpoint is silently accepted.
        """), cell("code", f'''
        from pathlib import Path
        import hashlib, json, os, re, subprocess, sys
        sys.dont_write_bytecode = True
        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        SOURCE_HASHES = {hashes!r}
        if (not re.fullmatch(r"[0-9a-f]{{40}}", SOURCE_COMMIT)
                or SOURCE_COMMIT == "0" * 40):
            raise RuntimeError("Open the released source-pinned R127 notebook.")

        from google.colab import drive
        drive.mount("/content/drive")
        mounted = Path("/content/drive/MyDrive")
        if not mounted.is_dir():
            raise RuntimeError("Google Drive did not mount. Training has not started.")
        BASE = Path(os.environ.get("BAOMAI_TRAINING_ROTATION_R127_BASE", "/content/baomai-training-rotation-r127")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_TRAINING_ROTATION_R127_CACHE", "/content/baomai-training-rotation-r127-cache")).resolve()
        INPUTS = CACHE / "assets"
        BACKUP = Path(os.environ.get("BAOMAI_TRAINING_ROTATION_R127_BACKUP", str(mounted / "baomai-training-rotation-r127"))).resolve()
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
                raise RuntimeError("Existing source preserved. Choose a fresh R127 base folder.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Different or changed source preserved. Choose a fresh R127 base folder.")
        run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
        run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
        SCRIPT = SOURCE / "{DRIVER}"
        def verify_source():
            if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
                raise RuntimeError("Pinned source changed. Existing files are preserved.")
            for name, expected in SOURCE_HASHES.items():
                path = SOURCE / name
                if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Pinned dependency differs: " + name)
        def command(action, *extra):
            verify_source()
            return [sys.executable, "-B", SCRIPT, action,
                    "--source-revision", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256,
                    "--root", SOURCE, "--work", WORK, *extra]
        run(command("source-check"))
        print("Verified source:", SOURCE_COMMIT)
        print("Control: corrected labels + degrees=5; candidate: the same labels + degrees=0.")
        print("Work:", WORK)
        print("Verified completed-arm backups:", BACKUP)
        '''), cell("markdown", """
        ## 2. Prepare the data and check both training pipelines

        Keep the installed compatible Torch/Torchvision pair and install the
        fixed prospective R127 augmentation environment. This environment is
        recorded explicitly; it is not asserted to reproduce the unknown
        historical package set from the interrupted R121 run.

        Setup selects one OpenCV provider, `opencv-python-headless`, to avoid
        multiple wheels writing the same `cv2` module. The standard Ultralytics
        package and its checked source remain unchanged. Its dependency metadata
        names `opencv-python`, so that distribution-name requirement remains
        formally unmet by the headless substitute; this is not a clean
        `pip check` claim. The actual provider and binary are checked and
        recorded by the runner before training.

        Download and verify the source images, reviewed-label capsule and
        shared initializer. Apply the accepted two-file correction to **both**
        arms. The native validation monitor remains the common supplied set.

        Two disposable CPU minibatches per arm use reduced input size to check
        native construction, label loading, finite loss, real parameter updates
        and the new augmentation audit. These prefixes do not establish GPU
        parity, final accuracy, or checkpoint continuation.
        """), cell("code", '''
        from importlib.metadata import PackageNotFoundError, version
        verify_source()
        constraints = BASE / "torch-constraints.txt"
        constraints.write_text("".join(f"{name}=={version(name)}\\n" for name in ("torch", "torchvision")))
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", constraints,
             "ultralytics==8.4.182", "opencv-python==5.0.0.93", "opencv-python-headless==5.0.0.93",
             "numpy==2.4.6", "Pillow==13.0.0",
             "albumentations==2.0.8", "albucore==0.0.24"])
        CV2_PROVIDERS = ("opencv-python", "opencv-python-headless",
                         "opencv-contrib-python", "opencv-contrib-python-headless")
        run([sys.executable, "-m", "pip", "uninstall", "--quiet", "-y", *CV2_PROVIDERS])
        run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
             "opencv-python-headless==5.0.0.93"])
        installed_cv2 = {}
        for provider in CV2_PROVIDERS:
            try:
                installed_cv2[provider] = version(provider)
            except PackageNotFoundError:
                pass
        if installed_cv2 != {"opencv-python-headless": "5.0.0.93"}:
            raise RuntimeError("Expected one pinned headless cv2 provider: " + repr(installed_cv2))
        verify_source()
        sys.path.insert(0, str(SOURCE / "scripts"))
        import audit_additional_front_pilot_r47_results as prior
        ARCHIVE = prior.obtain_archive(CACHE / "pr137")
        run(command("prepare", "--archive", ARCHIVE, "--inputs-dir", INPUTS, "--download-inputs"))
        for role in ("reference", "candidate"):
            run(command("cpu-prefix", "--archive", ARCHIVE, "--role", role, "--backup-dir", BACKUP))
        print("Prepared identical corrected source labels and verified both reduced-size CPU prefixes.")
        print("The actual GPU prefixes and full experiment have not run yet.")
        '''), cell("markdown", """
        ## 3. Run the fixed rotation comparison

        First run four disposable full-resolution GPU minibatches per arm.
        Their native augmentation traces must pass before the measured arms
        start afresh from the same initializer. These are input/optimization
        prefixes, not a test of interrupted training or an accuracy result.

        Train the ±5° control, back up its verified completed result, then train
        the 0° candidate. Both keep batch 4, FP32, seed 47, 200 epochs, native
        accumulation, clipping, EMA, the optimizer and QFL schedules. The final
        epoch is fixed in advance. The augmentation audit records the realized
        rotation treatment and compares all covered non-rotation choices.

        A mismatch or incomplete run stops the experiment. Completed arms are
        reused only when their source, data, settings and runtime receipts are
        compatible. Restoring a completed artifact does not continue its
        optimizer; partial training is never resumed by this notebook.
        """), cell("code", '''
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Select one GPU runtime before the full-resolution experiment.")
        if not mounted.is_dir() or not BACKUP.is_dir():
            raise RuntimeError("Persistent backup is unavailable. Training has not started.")
        run(command("run-pair", "--archive", ARCHIVE, "--backup-dir", BACKUP))
        print("Both fixed-budget rotation arms and completed-arm backups passed verification.")
        '''), cell("markdown", """
        ## 4. Evaluate once and download the evidence

        Evaluate the two fixed final EMA checkpoints with original-image
        inference. The same 40 forwards supply both heads and both reference
        sets. Report R116 first and retain R111 as the frozen replication;
        there is no new threshold or favorable-reference search.

        The one-to-one head is primary: confidence strictly above 0.25,
        post-clipping hard NMS above IoU 0.50, and matching at IoU at least
        0.50. Endpoint confidence is at least 0.50. Missed and unusable pairs
        remain in the denominator of all 583 complete reference pairs.

        Read misses, duplicate extras, other extras, total extras, gained/lost
        identities and corner results together. If neither primary component
        rises and at least one falls, the arm dominates on this development
        comparison. Mixed outcomes remain tradeoffs; the notebook does not
        choose an exchange rate or automatically change the project model.

        Packaging and backup are automatic. The complete verified bundle,
        including checkpoints and raw arrays, stays in your Drive backup's
        `final-return` folder. The default download is one small diagnostics
        ZIP containing summaries, staging information and six run receipts;
        its manifest binds their hashes to the complete bundle's hash and size.
        It contains no raw arrays, images or model weights. Keep this small ZIP
        intact for review; no manual array encoding or chunk handling is needed.
        The notebook prints both paths. A full model/array replay would require
        the retained complete bundle; the small file supports metadata review.
        The same-video material supports this bounded comparison, not
        independent-scene or future camera-orientation generalization.
        """), cell("code", '''
        run(command("evaluate", "--archive", ARCHIVE))
        run(command("verify-evaluation", "--archive", ARCHIVE))
        run(command("package", "--archive", ARCHIVE))
        run(command("verify-package", "--archive", ARCHIVE))
        verify_source()
        from build_training_rotation_r127_notebook import retain_result_delivery
        print("Saving the complete bundle to Drive and preparing the small diagnostics ZIP...", flush=True)
        delivery = retain_result_delivery(WORK, BACKUP)
        print("Small diagnostics ZIP (default download):", delivery["diagnostics_zip"])
        print("Diagnostics bytes / SHA-256:", delivery["diagnostics_bytes"], delivery["diagnostics_sha256"])
        print("Complete verified bundle retained in Drive:", delivery["complete_bundle_zip"])
        print("Complete bundle bytes / SHA-256:", delivery["complete_bundle_bytes"], delivery["complete_bundle_sha256"])
        from google.colab import files
        files.download(delivery["diagnostics_zip"])
        ''')]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "source_commit": source_commit,
        "driver_sha256": driver_sha, "source_files_sha256": hashes,
        "experiment": "training-rotation-r127", "seed": 47,
        "arms": {"reference": {"degrees": 5.0, "labels": "corrected3998"},
                 "candidate": {"degrees": 0.0, "labels": "corrected3998"}},
        "primary_reference": "r116", "replication_reference": "r111",
        "template": False, "partial_arm_resume_supported": False,
        "completed_arm_backup_supported": True, "gpu_prefix_executed": False,
        "default_download": "metadata_only_diagnostics_zip",
        "complete_bundle_retained_in_backup": True,
        "full_experiment_executed": False, "accuracy_result_available": False,
        "training_required": True,
        "colab": {"name": "baomai_training_rotation_r127.ipynb", "provenance": []}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", help="Required to generate or check the runnable notebook")
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks/baomai_training_rotation_r127.ipynb")
    parser.add_argument("--check", action="store_true", help="Rebuild and compare exact notebook bytes without writing")
    parser.add_argument("--delivery-fixture", action="store_true", help="Check synthetic delivery reuse/conflicts; emit no notebook")
    args = parser.parse_args()
    if args.delivery_fixture:
        if args.source_commit or args.check:
            parser.error("--delivery-fixture does not generate or check a notebook")
        print(json.dumps(delivery_fixture(), indent=2, sort_keys=True))
        return
    if not args.source_commit:
        parser.error("--source-commit is required to generate or check the runnable notebook")
    notebook = build(args.source_commit)
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    if len(code) != 4:
        raise ValueError("Expected four code cells")
    for index, c in enumerate(code, 1):
        compile("".join(c["source"]), f"<r127-cell-{index}>", "exec")
    data = (json.dumps(notebook, indent=1) + "\n").encode("utf-8")
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != data:
            raise ValueError("Generated notebook differs: " + str(args.output))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    print(json.dumps({"path": str(args.output), "source_commit": args.source_commit,
                      "driver_sha256": notebook["metadata"]["driver_sha256"],
                      "status": "verified" if args.check else "generated",
                      "code_cells": len(code), "source_dependencies": len(notebook["metadata"]["source_files_sha256"])}))


if __name__ == "__main__":
    main()
