#!/usr/bin/env python3
"""Build the five-cell R144 notebook from an immutable, published source commit.

This builder does not train or generate recognition evidence. It authenticates
the complete local runtime-source closure against the requested Git commit,
compiles every generated code cell, and writes a new notebook without outputs.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import textwrap
import zlib


ROOT = Path(__file__).resolve().parents[1]
STUDY = "docs/thesis/evidence/detector-holdout-r144"
ENTRY_POINTS = ("scripts/prepare_detector_holdout_r144.py",
                "scripts/export_detector_holdout_r144.py",
                "scripts/census_detector_holdout_r144.py",
                "scripts/audit_detector_holdout_training_r144.py")
EXTRA_FILES = (f"{STUDY}/protocol.json", f"{STUDY}/inputs.zip", f"{STUDY}/input-capsule.json",
               "models/cassette_lower_yolo26s_pose.yaml")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source_files(root=ROOT):
    """Keep explicit runtime data pins and follow all local Python imports."""
    from train_detector_holdout_r144 import source_hashes
    root = Path(root)
    result = dict(source_hashes(root))
    pending = set(ENTRY_POINTS) | {"scripts/" + Path(__file__).name}
    pending.update(name for name in result if name.endswith(".py"))
    seen = set()
    while pending:
        relative = pending.pop()
        if relative in seen:
            continue
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing regular source dependency: " + relative)
        raw = path.read_bytes()
        digest = sha(raw)
        if relative in result and result[relative] != digest:
            raise ValueError("Pinned dependency differs: " + relative)
        result[relative] = digest
        seen.add(relative)
        for node in ast.walk(ast.parse(raw, filename=relative)):
            modules = ([item.name for item in node.names] if isinstance(node, ast.Import) else
                       [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                filename = module.split(".")[0] + ".py"
                candidates = (path.parent / filename, root / "scripts" / filename,
                              root / "scripts/r139_continuation" / filename)
                for candidate in candidates:
                    if candidate.is_file() and candidate.is_relative_to(root):
                        pending.add(candidate.relative_to(root).as_posix())
    for relative in EXTRA_FILES:
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing runtime data dependency: " + relative)
        result[relative] = sha(path.read_bytes())
    return dict(sorted(result.items()))


SETUP = r'''
#@title 1. Mount Drive and verify the published source
RUN_FULL_TRAINING = True #@param {type:"boolean"}
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
import base64, hashlib, json, os, shutil, signal, subprocess, sys, time, traceback, uuid, zipfile, zlib
from google.colab import drive, files

SOURCE_COMMIT = "@SOURCE_COMMIT@"
SOURCE_HASHES = json.loads(zlib.decompress(base64.b64decode("@SOURCE_HASHES@")))
CENSUS_VERIFIED = False
drive.mount("/content/drive")
SESSION = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
BASE = Path("/content/baomai-detector-holdout-r144") / SOURCE_COMMIT[:12]
PERSIST = Path("/content/drive/MyDrive/baomai-detector-holdout-r144") / SOURCE_COMMIT[:12]
SOURCE, INPUTS, WORK = BASE / "source", BASE / "inputs", BASE / "work"
BACKUP, DELIVERY, LOGS = PERSIST / "recovery", PERSIST / "deliveries", PERSIST / "logs" / SESSION
for directory in (BASE, BACKUP, DELIVERY, LOGS):
    directory.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
os.environ.update(PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                  YOLO_CONFIG_DIR=str(BASE / "yolo-settings"), MPLCONFIGDIR=str(BASE / "matplotlib"),
                  CUBLAS_WORKSPACE_CONFIG=":4096:8")

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def preserve(path):
    path = Path(path)
    if path.exists():
        saved = path.with_name(path.name + ".preserved-" + uuid.uuid4().hex)
        path.rename(saved)
        print("Preserved incomplete local files:", saved.name, flush=True)
        return saved

def immutable(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == raw,
                "Existing different evidence preserved: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(raw)

def tail(path, limit=3000):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(max(0, Path(path).stat().st_size - limit))
            return stream.read().decode("utf-8", errors="replace").replace("\r", "\n")
    except OSError:
        return ""

def run(arguments, label, cwd=None, stdin=None):
    arguments = [str(value) for value in arguments]
    log = LOGS / (label + "-" + uuid.uuid4().hex[:6] + ".log")
    print(label + " started; log: " + log.name, flush=True)
    started = time.monotonic()
    with log.open("x") as stream:
        stream.write(json.dumps({"command": arguments}) + "\n")
        stream.flush()
        process = subprocess.Popen(arguments, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                   start_new_session=True)
        if stdin is not None:
            process.stdin.write(stdin.encode())
            process.stdin.close()
        try:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    lines = [line for line in tail(log, 1500).splitlines() if line.strip()]
                    detail = lines[-1][-180:] if lines else "working"
                    print(f"{label}: {int(time.monotonic()-started)} s — {detail}", flush=True)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    if code:
        print(tail(log), flush=True)
        raise RuntimeError(label + " failed; its files and full log are preserved")
    print(label + " completed", flush=True)
    return log

def verify_source():
    head = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain", "--untracked-files=all"], text=True)
    require(head == SOURCE_COMMIT and not status.strip(), "Published source changed; existing checkout preserved")
    for relative, expected in SOURCE_HASHES.items():
        path = SOURCE / relative
        require(path.is_file() and not path.is_symlink() and digest(path) == expected,
                "Source checksum differs: " + relative)

def delivery_files(include_model=False):
    selected = {}
    if WORK.exists():
        for path in WORK.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(WORK)
            # Source photographs, staged labels and recovery tensors stay in their
            # existing storage; the review ZIP contains measurements and provenance.
            if relative.parts[0] in {"dataset", "heldout", "initializer", "architecture", "recovery"}:
                continue
            if any(".preserved-" in part for part in relative.parts):
                continue
            if path.suffix.lower() in {".json", ".jsonl", ".csv", ".yaml", ".log", ".gz"}:
                selected["work/" + relative.as_posix()] = path
    for path in LOGS.rglob("*"):
        if path.is_file() and not path.is_symlink():
            selected["logs/" + path.relative_to(LOGS).as_posix()] = path
    if include_model:
        for name in ("train", "cpu-pilot", "gpu-pilot", "proof-0-baseline", "proof-0-fork1", "proof-0-fork3"):
            relative = f"runs/{name}/fit/weights/last.pt"
            model = WORK / relative
            require(model.is_file(), "Bound completed-run checkpoint missing: " + name)
            selected["work/" + relative] = model
    return selected

def package_delivery(include_model=False, reason="requested delivery"):
    selected = delivery_files(include_model)
    result_path = WORK / "census.json.gz"
    measured = CENSUS_VERIFIED and result_path.is_file()
    readme = ("# R144 detector-heldout proposal study\n\n"
        + ("A completed heldout proposal census is included.\n" if measured else
           "No verified completed heldout proposal census is claimed in this delivery. Such a result requires actual CPU/GPU gates, a completed fixed 200-pass run, and the authenticated heldout export and census.\n")
        + "This notebook and its software checks are not recognition results. "
          "The study trains one clean generic-initialized detector on F113 and describes isolated proposals on C30. "
          "It fits no helper, searches no threshold and scores no DEV photographs. "
          "The same-video dependence remains; this is not independent-recording validation or a causal exposure experiment.\n\n"
          "Completed training and gate artifacts are restored from Drive. Heldout export and census reuse local files "
          "while available and may be recomputed after VM loss; previous Drive deliveries remain preserved. "
          "Thirty heldout forwards means per completed export, not a lifetime execution count.\n\n"
        + "The final detector and its bound pilot/proof native checkpoint bytes are included only in the full archive. "
          "Recoverable FP32 optimization states remain separately in Drive and require the same-runtime proof. "
          "A native last.pt file is not an exact optimization-resume state.\n\n"
        + "Reason: " + reason + "\nSource commit: " + SOURCE_COMMIT + "\n")
    extras = {"README.md": readme.encode(),
              "source.json": (json.dumps({"source_commit": SOURCE_COMMIT, "files_sha256": SOURCE_HASHES},
                                          sort_keys=True, indent=2) + "\n").encode()}
    inventory = {name: {"bytes": path.stat().st_size, "sha256": digest(path)} for name, path in selected.items()}
    inventory.update({name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()} for name, raw in extras.items()})
    kind = "full-model-evidence" if include_model else "diagnostics"
    destination = DELIVERY / ("r144-" + kind + "-" + SESSION + "-" + uuid.uuid4().hex[:6] + ".zip")
    pending = destination.with_name(destination.name + ".pending")
    with zipfile.ZipFile(pending, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(selected.items()):
            archive.write(path, name)
        for name, raw in extras.items():
            archive.writestr(name, raw)
        archive.writestr("inventory.json", json.dumps(inventory, sort_keys=True, indent=2) + "\n")
    with zipfile.ZipFile(pending) as archive:
        require(set(archive.namelist()) == set(inventory) | {"inventory.json"}, "Delivery inventory differs")
        for name, entry in inventory.items():
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"],
                        "Delivery checksum differs: " + name)
    pending.rename(destination)
    print("Saved", destination.name, f"({destination.stat().st_size/2**20:.1f} MiB)", flush=True)
    return destination

@contextmanager
def evidence_guard(stage):
    try:
        yield
    except BaseException:
        error = traceback.format_exc()
        immutable(LOGS / (stage + "-failure-" + uuid.uuid4().hex[:6] + ".json"),
                  (json.dumps({"stage": stage, "traceback": error}) + "\n").encode())
        try:
            diagnostic = package_delivery(reason="Failure during " + stage)
            files.download(str(diagnostic))
        except BaseException as delivery_error:
            print("Diagnostic packaging could not finish:", type(delivery_error).__name__,
                  "Existing logs remain in", LOGS, flush=True)
        raise

with evidence_guard("source"):
    if SOURCE.exists():
        probe = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "--verify", "HEAD"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if probe.returncode:
            preserve(SOURCE)
    if not SOURCE.exists():
        run(["git", "init", SOURCE], "git-init")
        run(["git", "-C", SOURCE, "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], "git-remote")
        run(["git", "-C", SOURCE, "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], "git-fetch")
        run(["git", "-C", SOURCE, "sparse-checkout", "init", "--no-cone"], "git-sparse-init")
        patterns = ["/scripts/"] + ["/" + path for path in SOURCE_HASHES if not path.startswith("scripts/")]
        run(["git", "-C", SOURCE, "sparse-checkout", "set", "--no-cone", "--stdin"],
            "git-sparse-set", stdin="\n".join(sorted(set(patterns))) + "\n")
        run(["git", "-C", SOURCE, "checkout", "--detach", SOURCE_COMMIT], "git-checkout")
    verify_source()
    immutable(PERSIST / "source.json", (json.dumps({"commit": SOURCE_COMMIT, "sha256": SOURCE_HASHES},
                                                   sort_keys=True, indent=2) + "\n").encode())
    print("Verified", len(SOURCE_HASHES), "source/data files at", SOURCE_COMMIT[:12], flush=True)
    print("Persistent evidence:", PERSIST, flush=True)
'''


PREPARE = r'''
#@title 2. Preserve Colab Torch, install pinned packages and prepare F/C inputs
with evidence_guard("environment-and-inputs"):
    from importlib.metadata import version, requires, PackageNotFoundError
    from packaging.requirements import Requirement
    verify_source()
    framework = {name: version(name) for name in ("torch", "torchvision")}
    constraints = BASE / "torch-constraints.txt"
    immutable(constraints, "".join(f"{name}=={value}\n" for name, value in framework.items()).encode())
    cv_providers = ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless")
    run([sys.executable, "-m", "pip", "uninstall", "-y", *cv_providers], "remove-overlapping-cv2")
    run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "ultralytics==8.4.182"], "install-model-package")
    # Resolve the package's ordinary dependencies while making the already
    # declared headless cv2 substitution explicit and keeping Torch unchanged.
    dependencies = []
    for raw in requires("ultralytics") or []:
        requirement = Requirement(raw)
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = requirement.name.lower().replace("_", "-")
        if name not in {*cv_providers, "torch", "torchvision"}:
            dependencies.append(str(requirement))
    pins = {"ultralytics": "8.4.182", "albumentations": "2.0.8", "albucore": "0.0.24",
            "numpy": "2.4.6", "Pillow": "13.0.0", "opencv-python-headless": "5.0.0.93",
            "polars": "1.38.1"}
    run([sys.executable, "-m", "pip", "install", "--quiet", "--constraint", constraints,
         "--upgrade-strategy", "only-if-needed", *dependencies,
         *[name + "==" + value for name, value in pins.items() if name != "ultralytics"]], "install-pinned-runtime")
    require({name: version(name) for name in framework} == framework, "Colab Torch/Torchvision changed")
    require(all(version(name) == expected for name, expected in pins.items()), "Pinned package version differs")
    installed_cv = {}
    for name in cv_providers:
        try:
            installed_cv[name] = version(name)
        except PackageNotFoundError:
            pass
    require(installed_cv == {"opencv-python-headless": pins["opencv-python-headless"]}, "Exactly one pinned headless cv2 provider is required")
    immutable(LOGS / "bootstrap-runtime.json", (json.dumps({"framework": framework, "pins": pins}, sort_keys=True) + "\n").encode())
    print("Preserved Colab framework:", framework, flush=True)
    run([sys.executable, "-c", "import io, polars as pl; assert pl.__version__ == '1.38.1'; "
         "assert pl.read_csv(io.StringIO('epoch,loss\\n1,0.5\\n')).shape == (1,2)"], "verify-native-checkpoint-CSV-dependency")
    run([sys.executable, "-B", SOURCE / "scripts/prepare_detector_holdout_r144.py",
         "--capsule", SOURCE / "docs/thesis/evidence/detector-holdout-r144/inputs.zip", "--output", INPUTS], "prepare-authenticated-inputs")
    def independent_audit(name=None):
        output = WORK / "notebook-audits" / ((name or "stage") + "-" + SESSION + "-" + uuid.uuid4().hex[:6] + ".json")
        arguments = [sys.executable, "-B", SOURCE / "scripts/audit_detector_holdout_training_r144.py",
                     "--root", SOURCE, "--work", WORK, "--output", output]
        arguments += ["--stage-only"] if name is None else ["--run-name", name]
        run(arguments, "independent-audit-" + (name or "stage"))
    def command(action, *extra):
        verify_source()
        if action in {"cpu-pilot", "gpu-pilot", "proof-run", "resume-proof", "train"}:
            independent_audit()
        return [sys.executable, "-B", SOURCE / "scripts/train_detector_holdout_r144.py", action,
                "--root", SOURCE, "--work", WORK, *extra]
    if WORK.exists() and not (WORK / "staging.json").is_file():
        preserve(WORK)
    if not WORK.exists():
        run(command("prepare", "--input-manifest", INPUTS / "train-manifest.json",
                    "--previous-split", INPUTS / "previous-split.json",
                    "--generic-checkpoint", INPUTS / "yolo26s-pose.pt",
                    "--native-staging", INPUTS / "native-staging.json"), "stage-F-only-training")
    else:
        run(command("verify-stage"), "verify-existing-staging")
    run(command("source-check"), "verify-native-source-and-budget")
    independent_audit()
    print("Prepared F113 with ten empty photos; C30 remains outside detector training.", flush=True)
'''


GATES = r'''
#@title 3. Run or restore the CPU/GPU pilots and exact continuation proof
with evidence_guard("software-gates"):
    verify_source()
    sys.path.insert(0, str(SOURCE / "scripts"))
    import train_detector_holdout_r144 as training
    import detector_holdout_state_r144 as recovery

    def verified_training_run(name):
        receipt = training.verify_run(SOURCE, WORK, name)
        independent_audit(name)
        return receipt

    def current_gpu_runtime():
        # Runtime identity must come from a clean process, just like training.
        # The interactive Colab kernel may have cached pre-install native modules.
        output = LOGS / ("gpu-runtime-" + uuid.uuid4().hex[:6] + ".json")
        code = ("import json,sys; from pathlib import Path; "
                + "sys.path.insert(0," + repr(str(SOURCE / "scripts")) + "); "
                + "import train_detector_holdout_r144 as t; "
                + "Path(" + repr(str(output)) + ").write_text(json.dumps(t.get_runtime('0'),sort_keys=True))")
        run([sys.executable, "-B", "-c", code], "verify-current-GPU-runtime")
        return json.loads(output.read_bytes())

    def bundle_folder(name):
        return BACKUP / "gates" / name

    def verify_bundle(folder):
        folder = Path(folder)
        marker = json.loads((folder / "ready.json").read_bytes())
        require(marker["schema"] == "r144-notebook-gate-bundle-v1"
                and marker["source_commit"] == SOURCE_COMMIT
                and marker["staging_sha256"] == digest(WORK / "staging.json"), "Gate bundle identity differs")
        for relative, expected in marker["files"].items():
            path = folder / "files" / relative
            require(Path(relative).as_posix() == relative and not Path(relative).is_absolute()
                    and ".." not in Path(relative).parts and path.is_file() and not path.is_symlink()
                    and digest(path) == expected, "Gate bundle artifact differs: " + relative)
        return marker

    def save_bundle(name, relatives):
        folder = bundle_folder(name)
        manifest = {relative: digest(WORK / relative) for relative in sorted(set(relatives))}
        if (folder / "ready.json").is_file():
            require(verify_bundle(folder)["files"] == manifest, "Existing completed gate evidence differs")
            return
        temporary = folder.with_name(folder.name + ".pending-" + uuid.uuid4().hex)
        temporary.mkdir(parents=True)
        for relative in manifest:
            immutable(temporary / "files" / relative, (WORK / relative).read_bytes())
        marker = {"schema": "r144-notebook-gate-bundle-v1", "source_commit": SOURCE_COMMIT,
                  "staging_sha256": digest(WORK / "staging.json"), "files": manifest}
        immutable(temporary / "ready.json", (json.dumps(marker, sort_keys=True) + "\n").encode())
        verify_bundle(temporary)
        if folder.exists():
            preserve(folder)
        temporary.rename(folder)

    def restore_bundle(name):
        folder = bundle_folder(name)
        marker = verify_bundle(folder)
        for relative in marker["files"]:
            immutable(WORK / relative, (folder / "files" / relative).read_bytes())

    def run_artifacts(name):
        receipt = verified_training_run(name)
        root = Path("runs") / name
        return [str(root / "receipt.json"), *[str(root / relative) for relative in receipt["artifacts"]]]

    def restore_completed_gate_evidence(receipt):
        # A finished run needs its historical gate evidence for review, not a
        # new current-GPU proof. Authenticate all archived bindings before any
        # local conflict is preserved or an artifact is restored.
        gates = receipt["gates"]
        require(set(gates) == {"cpu-pilot", "gpu-pilot", "exact-resume-proof"},
                "Completed run's gate inventory differs")
        markers = {name: verify_bundle(bundle_folder(name)) for name in ("cpu-pilot", "gpu-pilot", "proof-0")}
        for name in ("cpu-pilot", "gpu-pilot"):
            require(markers[name]["files"].get(f"runs/{name}/receipt.json") == gates[name],
                    "Archived pilot is not the one bound to the completed run: " + name)
        proof_relative = "proof-0/verified.json"
        require(markers["proof-0"]["files"].get(proof_relative) == gates["exact-resume-proof"],
                "Archived proof is not the one bound to the completed run")
        proof = json.loads((bundle_folder("proof-0") / "files" / proof_relative).read_bytes())
        proof_names = ("proof-0-baseline", "proof-0-fork1", "proof-0-fork3")
        expected_receipts = {f"runs/{name}/receipt.json" for name in proof_names}
        require(proof["status"] == "passed" and proof["runtime"] == receipt["runtime"]
                and proof["source_sha256"] == receipt["source_sha256"]
                and proof["staging_sha256"] == receipt["staging_sha256"]
                and set(proof["evidence_sha256"]) == expected_receipts,
                "Archived proof's completed-run bindings differ")
        require(all(markers["proof-0"]["files"].get(name) == expected
                    for name, expected in proof["evidence_sha256"].items()),
                "Archived proof receipt hash differs")
        bundle_runs = {"cpu-pilot": ("cpu-pilot",), "gpu-pilot": ("gpu-pilot",), "proof-0": proof_names}
        for bundle_name, names in bundle_runs.items():
            marker = markers[bundle_name]
            expected_files = {proof_relative} if bundle_name == "proof-0" else set()
            for name in names:
                relative = f"runs/{name}/receipt.json"
                archived = json.loads((bundle_folder(bundle_name) / "files" / relative).read_bytes())
                expected_files.add(relative)
                expected_files.update(f"runs/{name}/{path}" for path in archived["artifacts"])
                require(all(marker["files"].get(f"runs/{name}/{path}") == expected
                            for path, expected in archived["artifacts"].items()),
                        "Archived run artifacts differ from their bound receipt: " + name)
            require(set(marker["files"]) == expected_files, "Archived gate bundle inventory differs")
        for bundle_name, names in bundle_runs.items():
            marker = markers[bundle_name]
            roots = [f"runs/{name}" for name in names] + (["proof-0"] if bundle_name == "proof-0" else [])
            for relative_root in roots:
                local = WORK / relative_root
                members = {name: checksum for name, checksum in marker["files"].items()
                           if name.startswith(relative_root + "/")}
                if local.exists() and not all((WORK / name).is_file() and not (WORK / name).is_symlink()
                                              and digest(WORK / name) == expected for name, expected in members.items()):
                    preserve(local)
            restore_bundle(bundle_name)
        expected_pilot_gates = {name: gates[name] for name in ("cpu-pilot", "gpu-pilot")}
        for name in ("cpu-pilot", "gpu-pilot", *proof_names):
            restored = verified_training_run(name)
            if name == "cpu-pilot":
                require(restored["mode"] == name and restored["status"] == "pilot-complete",
                        "Restored CPU pilot completion differs")
            else:
                require(restored["runtime"] == receipt["runtime"], "Historical gate/runtime binding differs")
                require(restored["gates"] == ({"cpu-pilot": gates["cpu-pilot"]} if name == "gpu-pilot"
                                              else expected_pilot_gates), "Historical gate ancestry differs")
        print("Restored and verified the completed run's pilot and proof evidence.", flush=True)

    def completed_training():
        out = WORK / "runs/train"
        if (out / "receipt.json").is_file():
            receipt = verified_training_run("train")
            require(receipt["mode"] == "train" and receipt["status"] == "complete", "Existing train receipt is not a completed measured run")
            recovery.persist_completed(BACKUP / "train", out)
            return True
        if (BACKUP / "train/completed").exists():
            marker = recovery.verify_completed(BACKUP / "train/completed")
            require(marker["source_sha256"] == training.source_hashes(SOURCE)
                    and marker["staging_sha256"] == digest(WORK / "staging.json"), "Completed run source/staging differs")
            if out.exists():
                preserve(out)
            recovery.restore_completed(BACKUP / "train", out)
            verified_training_run("train")
            print("Restored verified completed 200-pass artifacts from Drive.", flush=True)
            return True
        return False

    def ensure_pilot(name):
        out = WORK / "runs" / name
        if not (out / "receipt.json").is_file():
            if (bundle_folder(name) / "ready.json").is_file():
                verify_bundle(bundle_folder(name))
                if out.exists():
                    preserve(out)
                restore_bundle(name)
            else:
                if out.exists():
                    preserve(out)
                run(command(name, "--backup-dir", BACKUP / name), name)
        receipt = verified_training_run(name)
        require(receipt["mode"] == name and receipt["status"] == "pilot-complete", "Pilot boundary differs")
        save_bundle(name, run_artifacts(name))

    TRAINING_ALREADY_COMPLETE = completed_training()
    if TRAINING_ALREADY_COMPLETE:
        restore_completed_gate_evidence(verified_training_run("train"))
        print("Full training already verified; pilot and proof models will not be rerun.", flush=True)
    else:
        run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Select a Colab GPU runtime, then Run all.'"], "check-GPU-runtime")
        ensure_pilot("cpu-pilot")
        ensure_pilot("gpu-pilot")
        proof = WORK / "proof-0"
        proof_names = ("proof-0-baseline", "proof-0-fork1", "proof-0-fork3")
        if not (proof / "verified.json").is_file():
            if (bundle_folder("proof-0") / "ready.json").is_file():
                verify_bundle(bundle_folder("proof-0"))
                if proof.exists():
                    preserve(proof)
                for name in proof_names:
                    if (WORK / "runs" / name).exists():
                        preserve(WORK / "runs" / name)
                restore_bundle("proof-0")
            else:
                if proof.exists():
                    preserve(proof)
                for name in proof_names:
                    if (WORK / "runs" / name).exists():
                        preserve(WORK / "runs" / name)
                run(command("resume-proof", "--device", "0", "--backup-dir", BACKUP / "proof-attempts" / SESSION), "independent-process-resume-proof")
        proof_files = ["proof-0/verified.json"]
        for name in proof_names:
            proof_files.extend(run_artifacts(name))
        # Re-check the actual current GPU/runtime and every referenced proof
        # receipt. A prior proof from different hardware or packages is rejected.
        CURRENT_RUNTIME = current_gpu_runtime()
        training.prior_gates(SOURCE, WORK, "train", CURRENT_RUNTIME)
        save_bundle("proof-0", proof_files)
        print("CPU pilot, GPU pilot and same-runtime exact continuation proof verified.", flush=True)
'''


TRAIN_AND_CENSUS = r'''
#@title 4. Complete fixed training, then export and describe the 30 heldout photographs
with evidence_guard("training-and-heldout-census"):
    verify_source()
    if RUN_FULL_TRAINING:
        if not completed_training():
            plan = training.verify_stage(SOURCE, WORK)
            runtime = current_gpu_runtime()
            identity = {"schema": "detector-holdout-r144-execution-identity-v1", "mode": "train",
                "source_sha256": plan["source_files_sha256"], "staging_sha256": digest(WORK / "staging.json"),
                "role_manifest_sha256": digest(WORK / "inputs/audit.json"),
                "source_manifest_sha256": training.data.SOURCE_MANIFEST_SHA256,
                "runtime": runtime, "recipe": training.settings_for("train", "0"),
                "initializer_source": plan["initializer"],
                "gates": training.prior_gates(SOURCE, WORK, "train", runtime)}
            candidate = recovery.select_checkpoint(BACKUP / "train", maximum_epoch=199)
            extra = []
            if candidate is not None:
                marker = recovery.verify_checkpoint(candidate, identity)
                print("Continuing the verified same-runtime boundary after pass", marker["epoch"], flush=True)
                extra = ["--resume-from", candidate]
            else:
                ready = list((BACKUP / "train").glob("epoch-*/ready.json"))
                require(not ready, "Only an unusable completed/boundary state remains; preserved for review rather than silently restarting")
                print("Starting the measured detector from the original generic initializer.", flush=True)
            out = WORK / "runs/train"
            if out.exists():
                preserve(out)
            run(command("train", "--backup-dir", BACKUP / "train", *extra), "fixed-200-pass-training")
        run(command("verify-run", "--run-name", "train"), "verify-fixed-final-run")
        independent_audit("train")
        export = WORK / "heldout-export"
        if (export / "receipt.json").is_file():
            receipt = json.loads((export / "receipt.json").read_bytes())
            require(receipt["status"] == "complete" and receipt["mode"] == "heldout"
                    and receipt["training_receipt_sha256"] == digest(WORK / "runs/train/receipt.json")
                    and receipt["role_manifest_sha256"] == digest(WORK / "inputs/audit.json")
                    and receipt["actual_forward_calls"] == receipt["completed_images"] == 30,
                    "Existing export is incomplete or bound to a different run; its files are preserved")
            for name, expected in receipt["output_sha256"].items():
                require(digest(export / name) == expected, "Existing export bytes differ: " + name)
            print("Reusing the verified completed heldout export.", flush=True)
        else:
            if export.exists():
                preserve(export)
            run([sys.executable, "-B", SOURCE / "scripts/export_detector_holdout_r144.py", "--mode", "heldout",
                 "--roles", WORK / "inputs/audit.json", "--training-receipt", WORK / "runs/train/receipt.json",
                 "--images", INPUTS / "images", "--output", export], "CPU-heldout-export-30")
        census_path = WORK / "census.json.gz"
        if not census_path.exists():
            run([sys.executable, "-B", SOURCE / "scripts/census_detector_holdout_r144.py",
                 "--roles", WORK / "inputs/audit.json", "--export", export / "proposals.json.gz",
                 "--train-data", INPUTS, "--output", census_path], "pure-heldout-proposal-census")
        else:
            import census_detector_holdout_r144 as census_module
            from types import SimpleNamespace
            # This is pure replay of fixed arrays, not a new forward or search.
            verified = census_module.authenticated_census(SimpleNamespace(
                roles=WORK / "inputs/audit.json", export=export / "proposals.json.gz", receipt=None,
                train_data=INPUTS, output=WORK / ("unused-verification-" + uuid.uuid4().hex + ".json")))
            import gzip
            saved = json.loads(gzip.decompress(census_path.read_bytes()))
            for key in ("created_at_utc",):
                verified.pop(key, None)
                saved.pop(key, None)
            require(saved == verified, "Existing census differs from authenticated replay")
            print("Reverified the completed fixed census without detector forwards.", flush=True)
        import gzip
        result = json.loads(gzip.decompress(census_path.read_bytes()))
        require(result["status"] == "completed" and result["source_scope_authenticated"] is True,
                "Heldout census has not completed its source checks")
        CENSUS_VERIFIED = True
        summary = result["summary"]
        print("Heldout primary FN / total FP:", summary["baseline_primary"]["fn"], "/", summary["baseline_primary"]["fp"], flush=True)
        print("Useful proposals / distinct references / photographs:", summary["positive_proposals"], "/",
              summary["distinct_recoverable_references"], "/", summary["positive_photographs"], flush=True)
        print("Census gate:", result["support_gate"]["status"], "— no helper is fitted or promoted.", flush=True)
    else:
        print("Full training disabled. Software-gate evidence is retained; no heldout census is claimed.", flush=True)
'''


DELIVER = r'''
#@title 5. Save the full evidence in Drive and download the smaller diagnostic ZIP
with evidence_guard("delivery"):
    verify_source()
    complete = (WORK / "runs/train/receipt.json").is_file()
    if complete:
        verified_training_run("train")
        full = package_delivery(include_model=True, reason="Verified completed fixed-200-pass detector")
        print("Full model and evidence remain in Drive:", full, flush=True)
    diagnostic = package_delivery(reason="R144 software and proposal-study evidence")
    print("Share the diagnostic ZIP and, when completed, the full archive from Drive for review.", flush=True)
    files.download(str(diagnostic))
'''


def cell(kind, source, identity):
    value = {"cell_type": kind, "id": identity, "metadata": {"id": identity},
             "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
        value["metadata"]["cellView"] = "form"
    return value


def build(source_commit, root=ROOT):
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit or "") or source_commit == "0" * 40:
        raise ValueError("A complete immutable published source commit is required")
    root = Path(root)
    hashes = source_files(root)
    for relative, expected in hashes.items():
        raw = subprocess.check_output(["git", "show", source_commit + ":" + relative], cwd=root)
        if sha(raw) != expected:
            raise ValueError("Immutable source differs from local dependency: " + relative)
    packed = base64.b64encode(zlib.compress(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode(), 9)).decode()
    setup = SETUP.replace("@SOURCE_COMMIT@", source_commit).replace("@SOURCE_HASHES@", packed)
    cells = [
        cell("markdown", """
        # R144 · Detector-heldout proposal study

        **Choose a GPU runtime, then Run all five cells.** Drive stores recoverable
        states and evidence. `RUN_FULL_TRAINING` defaults to **True**; untick it to
        stop after the software gates. Each section is collapsed for a small screen.

        One detector starts from the verified original generic initializer and
        receives 200 passes over 113 TRAIN photographs, including ten empty photos.
        Only after completion does the CPU export both heads for the other thirty
        TRAIN photographs. A pure replay describes isolated recovery opportunities.

        **This notebook is a prospective experiment, not a recognition result.**
        Actual CPU/GPU pilots and a same-runtime continuation proof must pass.
        There is no helper fit, threshold search, DEV scoring or model promotion.
        The source video is shared, so photograph exclusion does not establish
        independent-recording generalization or a causal detector-exposure effect.

        After a disconnect, reconnect a compatible GPU runtime and Run all again.
        Completed training and gate artifacts are verified and reused. Heldout
        export and census reuse local files while they survive; after VM loss they
        may be recomputed, with prior Drive deliveries preserved. Thirty forwards
        means per completed heldout export, not a lifetime execution count.
        Partial measured training uses only authenticated exact FP32 boundaries;
        changed source, data, packages or
        hardware are rejected. A native `last.pt` alone is not an exact resume state.
        Previous incomplete files are preserved. Failure diagnostics are saved in
        Drive even when a later cell cannot run.
        """, "r144-overview"),
        cell("code", setup, "r144-source"),
        cell("code", PREPARE, "r144-inputs"),
        cell("code", GATES, "r144-gates"),
        cell("code", TRAIN_AND_CENSUS, "r144-run"),
        cell("code", DELIVER, "r144-delivery"),
        cell("markdown", """
        ## What to return

        Keep the full model/evidence archive in Drive and share the smaller
        diagnostic ZIP for review. A completed census reports **FN and total FP**
        together, then useful proposals, distinct references and photographs.
        Corner measurements remain secondary. Its minimum-support gate does not
        establish statistical adequacy or automatically start cross-fitting.
        """, "r144-return"),
    ]
    for index, value in enumerate(cells):
        if value["cell_type"] == "code":
            compile("".join(value["source"]), f"<r144-cell-{index}>", "exec")
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"name": "baomai_detector_holdout_r144.ipynb", "provenance": [], "toc_visible": False},
        "source_commit": source_commit, "source_files_sha256": hashes,
        "experiment": "detector-holdout-r144", "full_training_default": True,
        "recognition_result": False, "development_scoring": False,
    }, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    notebook = build(args.source_commit)
    raw = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"path": str(args.output.resolve()), "source_commit": args.source_commit,
        "code_cells": 5, "verified_source_files": len(notebook["metadata"]["source_files_sha256"]),
        "bytes": len(raw), "sha256": sha(raw), "recognition_result": False}, sort_keys=True))


if __name__ == "__main__":
    main()
