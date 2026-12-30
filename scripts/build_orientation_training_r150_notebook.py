#!/usr/bin/env python3
"""Build an immutable-source, six-cell R150 Colab notebook; no model is run."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import textwrap
import zlib

import build_detector_holdout_r144_notebook as historical_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def source_files():
    from orientation_training_r150 import source_hashes
    return source_hashes()


# Reuse only the established process/logging/source-download helpers, with new
# study directories. Historical delivery, training and recovery cells are not reused.
SETUP = historical_bootstrap.SETUP[:historical_bootstrap.SETUP.index("def delivery_files")]
SETUP = SETUP.replace("baomai-detector-holdout-r144", "baomai-orientation-training-r150").replace("CENSUS_VERIFIED", "EVALUATION_VERIFIED")
SETUP += r'''
def delivery_files(include_models=False):
    selected = {}
    if WORK.exists():
        for path in WORK.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(WORK)
            if relative.parts[0] in {"dataset", "variants", "heldout", "initializer", "inputs", "recovery"}:
                continue
            if "recovery" in relative.parts or any(".preserved-" in p for p in relative.parts):
                continue
            if path.suffix.lower() in {".json", ".jsonl", ".csv", ".yaml", ".gz", ".npz"}:
                selected["work/" + relative.as_posix()] = path
        # Bind authenticated source roles for private downstream verification.
        for name in ("audit.json", "train-manifest.json"):
            path = WORK / "inputs" / name
            if path.is_file():
                selected["work/inputs/" + name] = path
    for path in LOGS.rglob("*"):
        if path.is_file() and not path.is_symlink():
            selected["logs/" + path.relative_to(LOGS).as_posix()] = path
    if include_models:
        for role in ("reference", "candidate"):
            relative = f"runs/{role}/fit/weights/last.pt"
            path = WORK / relative
            require(path.is_file(), "Completed final model is missing: " + role)
            selected["work/" + relative] = path
    return selected

def package_delivery(include_models=False, reason="requested delivery"):
    selected = delivery_files(include_models)
    readme = ("# R150 paired orientation warm-start screen\n\n"
        + ("The completed original-view C30 comparison is included.\n" if EVALUATION_VERIFIED else
           "No completed recognition comparison is claimed. Software evidence and failure logs may be included.\n")
        + "Each arm starts from the same authenticated R144 final native EMA, with a fresh optimizer and fresh head-loss schedule. "
          "Each measured arm receives 35 complete F113 passes: 3,955 presentations, 1,995 batches, 76 updates. "
          "The candidate uses a fixed balanced finite -20/0/+20 degree schedule; the reference uses the zero canvas. "
          "Both keep original image scale on 1472-square canvases and the same observed photometric/flip draws. "
          "The targets are transformed rectangle enclosures with sampled visual qualification, not universal semantic certification.\n\n"
          "The two final models each receive 30 original-view C30 forwards after both arms complete. Both numeric decoders are saved. "
          "C30 is reused developmental evidence from related source footage. No DEV scoring, threshold search, extra output group, "
          "or automatic model adoption occurs. Five-pixel corner bins are diagnostic only.\n\n"
          "Recoverable FP32 optimization states and authenticated completed-run archives remain separately in Drive. "
          "The final native half-EMA last.pt is an inference export, not an exact optimizer-resume file. "
          "Full-resolution GPU pilots and same-runtime independent-process proofs must pass before measured training.\n\n"
        + "Reason: " + reason + "\nSource commit: " + SOURCE_COMMIT + "\n")
    extras = {"README.md": readme.encode(),
              "source.json": (json.dumps({"source_commit": SOURCE_COMMIT, "files_sha256": SOURCE_HASHES}, sort_keys=True, indent=2) + "\n").encode()}
    inventory = {name: {"bytes": p.stat().st_size, "sha256": digest(p)} for name, p in selected.items()}
    inventory.update({name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()} for name, raw in extras.items()})
    kind = "models-and-diagnostics" if include_models else "diagnostics"
    destination = DELIVERY / ("r150-" + kind + "-" + SESSION + "-" + uuid.uuid4().hex[:6] + ".zip")
    pending = destination.with_name(destination.name + ".pending")
    with zipfile.ZipFile(pending, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(selected.items()):
            archive.write(path, name)
        for name, raw in extras.items():
            archive.writestr(name, raw)
        archive.writestr("inventory.json", json.dumps(inventory, sort_keys=True, indent=2) + "\n")
    with zipfile.ZipFile(pending) as archive:
        require(set(archive.namelist()) == set(inventory) | {"inventory.json"}, "Delivery inventory differs")
        for name, value in inventory.items():
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == value["sha256"], "Delivery checksum differs: " + name)
    pending.rename(destination)
    print("Saved", destination.name, f"({destination.stat().st_size/2**20:.1f} MiB)", flush=True)
    return destination

@contextmanager
def evidence_guard(stage):
    try:
        yield
    except BaseException:
        immutable(LOGS / (stage + "-failure-" + uuid.uuid4().hex[:6] + ".json"),
                  (json.dumps({"stage": stage, "traceback": traceback.format_exc()}) + "\n").encode())
        try:
            files.download(str(package_delivery(reason="Failure during " + stage)))
        except BaseException as error:
            print("Diagnostic packaging did not finish:", type(error).__name__, "; logs remain in", LOGS, flush=True)
        raise
'''
SETUP += historical_bootstrap.SETUP[historical_bootstrap.SETUP.index('with evidence_guard("source"):'):]


# The pinned installation checks are shared verbatim; R150 input/checkpoint
# staging is separate and does not invoke the old R144 trainer.
PREPARE = historical_bootstrap.PREPARE[:historical_bootstrap.PREPARE.index('    def independent_audit')]
PREPARE = PREPARE.replace('#@title 2. Preserve Colab Torch, install pinned packages and prepare F/C inputs',
                          '#@title 2. Install the pinned runtime and stage the qualified finite views')
PREPARE += r'''
    INITIALIZER = Path("/content/drive/MyDrive/baomai-detector-holdout-r144/6c516f8d670c/recovery/train/completed/fit/weights/last.pt")
    EXPECTED_INITIALIZER = "0cfddbd2ea6b75388875894ca74c28163521929c0fe773ed1a94d95f41ca74df"
    require(INITIALIZER.is_file() and INITIALIZER.stat().st_size == 106701518 and digest(INITIALIZER) == EXPECTED_INITIALIZER,
            "The authenticated R144 checkpoint is absent at its expected Drive path. Set INITIALIZER to the exact returned R144 last.pt and rerun this cell; no alternate initializer is substituted.")
    def command(action, *extra):
        verify_source()
        return [sys.executable, "-B", SOURCE / "scripts/orientation_training_r150.py", action, "--work", WORK, *extra]
    if WORK.exists() and not (WORK / "staging.json").is_file():
        preserve(WORK)
    if not WORK.exists():
        run(command("prepare", "--inputs", INPUTS, "--checkpoint", INITIALIZER), "stage-qualified-F-finite-views")
    else:
        run(command("verify-stage"), "verify-existing-finite-views")
    print("Prepared 113 F sources and 339 private finite views; each pass consumes 113 sources. C30 remains outside training.", flush=True)
'''


GATES = r'''
#@title 3. Verify paired software pilots and exact continuation on this runtime
with evidence_guard("software-gates"):
    verify_source()
    sys.path.insert(0, str(SOURCE / "scripts"))
    import orientation_training_r150 as training
    import orientation_state_r150 as recovery
    ROLES = ("reference", "candidate")

    def current_gpu_runtime():
        path = LOGS / ("gpu-runtime-" + uuid.uuid4().hex[:6] + ".json")
        code = ("import json,sys;from pathlib import Path;sys.path.insert(0," + repr(str(SOURCE / "scripts"))
                + ");import orientation_training_r150 as t;Path(" + repr(str(path))
                + ").write_text(json.dumps(t.get_runtime('0'),sort_keys=True))")
        run([sys.executable, "-B", "-c", code], "verify-A100-or-L4-runtime")
        return json.loads(path.read_bytes())

    def verify_bundle(folder):
        folder = Path(folder)
        marker = json.loads((folder / "ready.json").read_bytes())
        require(marker["schema"] == "r150-notebook-bundle-v1" and marker["source_commit"] == SOURCE_COMMIT
                and marker["staging_sha256"] == digest(WORK / "staging.json"), "Stored bundle identity differs")
        for relative, expected in marker["files"].items():
            path = folder / "files" / relative
            require(Path(relative).as_posix() == relative and not Path(relative).is_absolute()
                    and ".." not in Path(relative).parts and path.is_file() and not path.is_symlink()
                    and digest(path) == expected, "Stored bundle artifact differs: " + relative)
        return marker

    def save_bundle(name, relatives):
        folder = BACKUP / "bundles" / name
        manifest = {relative: digest(WORK / relative) for relative in sorted(set(relatives))}
        if (folder / "ready.json").is_file():
            require(verify_bundle(folder)["files"] == manifest, "Existing complete evidence differs")
            return
        temporary = folder.with_name(folder.name + ".pending-" + uuid.uuid4().hex)
        temporary.mkdir(parents=True)
        for relative in manifest:
            immutable(temporary / "files" / relative, (WORK / relative).read_bytes())
        marker = {"schema": "r150-notebook-bundle-v1", "source_commit": SOURCE_COMMIT,
                  "staging_sha256": digest(WORK / "staging.json"), "files": manifest}
        immutable(temporary / "ready.json", (json.dumps(marker, sort_keys=True) + "\n").encode())
        verify_bundle(temporary)
        if folder.exists():
            preserve(folder)
        temporary.rename(folder)

    def restore_bundle(name):
        folder = BACKUP / "bundles" / name
        marker = verify_bundle(folder)
        # Preserve only incompatible top-level run/export roots before restoring.
        roots = {str(Path(relative).parts[0] + "/" + Path(relative).parts[1])
                 if Path(relative).parts[0] in {"runs", "exports"} else Path(relative).parts[0]
                 for relative in marker["files"]}
        for root in roots:
            members = {r: h for r, h in marker["files"].items() if r == root or r.startswith(root + "/")}
            local = WORK / root
            if local.exists() and not all((WORK / r).is_file() and not (WORK / r).is_symlink() and digest(WORK / r) == h
                                          for r, h in members.items()):
                preserve(local)
        for relative in marker["files"]:
            immutable(WORK / relative, (folder / "files" / relative).read_bytes())

    def run_artifacts(name):
        receipt = training.verify_run(WORK, name)
        return [f"runs/{name}/receipt.json", *[f"runs/{name}/{rel}" for rel in receipt["artifacts"]]]

    def completed(role):
        out = WORK / "runs" / role
        archive = BACKUP / role / "completed"
        if not (out / "receipt.json").is_file() and archive.exists():
            marker = recovery.verify_completed(archive)
            require(marker["source_sha256"] == training.source_hashes() and marker["staging_sha256"] == digest(WORK / "staging.json"),
                    "Completed model is bound to another source or staging plan")
            if out.exists():
                preserve(out)
            recovery.restore_completed(BACKUP / role, out)
        if (out / "receipt.json").is_file():
            training.verify_run(WORK, role)
            recovery.persist_completed(BACKUP / role, out)
            return True
        return False

    def ensure_pilot(role, mode):
        name = training.run_name(role, mode)
        out = WORK / "runs" / name
        if not (out / "receipt.json").is_file():
            if (BACKUP / "bundles" / name / "ready.json").is_file():
                restore_bundle(name)
            else:
                if out.exists():
                    preserve(out)
                run(command(mode, "--role", role, "--backup-dir", BACKUP / "pilot-attempts" / SESSION / name), name)
        receipt = training.verify_run(WORK, name)
        save_bundle(name, run_artifacts(name))
        print(name, "actual seconds:", round(receipt["wall_seconds"], 1), flush=True)

    def ensure_proof(role):
        name = "proof-0-" + role
        path = WORK / name / "verified.json"
        names = [name + "-" + part for part in ("baseline", "fork1", "fork3")]
        if not path.is_file():
            if (BACKUP / "bundles" / name / "ready.json").is_file():
                restore_bundle(name)
            else:
                for root in [WORK / name, *[WORK / "runs" / n for n in names]]:
                    if root.exists():
                        preserve(root)
                run(command("resume-proof", "--role", role, "--device", "0", "--backup-dir", BACKUP / "proof-attempts" / SESSION / role), name)
        proof = json.loads(path.read_bytes())
        require(proof["status"] == "passed" and proof["role"] == role and proof["source_sha256"] == training.source_hashes()
                and proof["staging_sha256"] == digest(WORK / "staging.json"), "Proof identity differs")
        evidence = [name + "/verified.json"]
        for n in names:
            evidence.extend(run_artifacts(n))
            require(proof["evidence_sha256"].get(f"runs/{n}/receipt.json") == digest(WORK / "runs" / n / "receipt.json"),
                    "Proof bound receipt differs")
        save_bundle(name, evidence)

    COMPLETED = {role: completed(role) for role in ROLES}
    for role in ROLES:
        if COMPLETED[role]:
            receipt = training.verify_run(WORK, role)
            for mode in ("cpu-pilot", "gpu-pilot"):
                name = training.run_name(role, mode)
                marker = verify_bundle(BACKUP / "bundles" / name)
                require(marker["files"].get(f"runs/{name}/receipt.json") == receipt["gates"][mode], "Historical pilot binding differs")
                restore_bundle(name)
            name = "proof-0-" + role
            marker = verify_bundle(BACKUP / "bundles" / name)
            require(marker["files"].get(name + "/verified.json") == receipt["gates"]["exact-resume-proof"], "Historical proof binding differs")
            restore_bundle(name)
    if not all(COMPLETED.values()):
        CURRENT_RUNTIME = current_gpu_runtime()
        for role in ROLES:
            if COMPLETED[role]:
                require(training.verify_run(WORK, role)["runtime"] == CURRENT_RUNTIME, "Incomplete pair must continue on the same runtime as its completed arm")
        for mode in ("cpu-pilot", "gpu-pilot"):
            for role in ROLES:
                ensure_pilot(role, mode)
            training.verify_pair(WORK, mode)
        for role in ROLES:
            ensure_proof(role)
            training.prior_gates(WORK, role, "train", CURRENT_RUNTIME)
        pilot_seconds = {role: training.verify_run(WORK, training.run_name(role, "gpu-pilot"))["wall_seconds"] for role in ROLES}
        coarse_seconds = 35 * sum(pilot_seconds.values())
        print("Coarse fresh measured-pair estimate from actual GPU pilot wall times:", round(coarse_seconds / 3600, 2), "hours.", flush=True)
        print("This is 35 times the sum of the two one-pass pilots, not a total-runtime promise. It excludes other stages and interruptions; later pass timing can differ.", flush=True)
    else:
        for mode in ("cpu-pilot", "gpu-pilot"):
            training.verify_pair(WORK, mode)
        for role in ROLES:
            ensure_proof(role)
            training.prior_gates(WORK, role, "train", training.verify_run(WORK, role)["runtime"])
        print("Both measured arms are complete; historical gate evidence restored without model reruns.", flush=True)
    print("A fresh notebook run uses 84 full-resolution pass equivalents: 70 measured and 14 GPU software gates, plus two CPU320 pilots.", flush=True)
'''


TRAIN = r'''
#@title 4. Complete the two fixed 35-pass runs with a durable save every pass
with evidence_guard("paired-training"):
    verify_source()
    if RUN_FULL_TRAINING:
        for role in ROLES:
            if completed(role):
                print("Reused completed", role, flush=True)
                continue
            runtime = current_gpu_runtime()
            gates = training.prior_gates(WORK, role, "train", runtime)
            identity = {"schema": "orientation-training-r150-execution-identity-v1", "mode": "train", "role": role,
                        "source_sha256": training.source_hashes(), "staging_sha256": digest(WORK / "staging.json"),
                        "role_manifest_sha256": training.ROLE_SHA, "runtime": runtime,
                        "recipe": training.settings_for("train", "0"), "initializer_sha256": training.CHECKPOINT_SHA, "gates": gates}
            boundary = recovery.select_checkpoint(BACKUP / role, maximum_epoch=34)
            extra = []
            if boundary is not None:
                marker = recovery.verify_checkpoint(boundary, identity)
                extra = ["--resume-from", boundary]
                print("Continuing", role, "after verified pass", marker["epoch"], flush=True)
            else:
                require(not list((BACKUP / role).glob("epoch-*/ready.json")),
                        "Only an unusable final or incompatible boundary remains; preserved for review. No silent restart occurs.")
                print("Starting", role, "from the authenticated R144 model with a fresh optimizer and head-loss schedule.", flush=True)
            if (WORK / "runs" / role).exists():
                preserve(WORK / "runs" / role)
            run(command("train", "--role", role, "--backup-dir", BACKUP / role, *extra), "measured-35-passes-" + role)
            require(completed(role), "Measured completion is missing")
        pair = training.verify_pair(WORK)
        immutable(WORK / "pair.json", (json.dumps(pair, sort_keys=True, indent=2) + "\n").encode())
        print("Verified measured pairing:", pair["batches_compared"], "batches per arm, 76 updates per arm.", flush=True)
    else:
        print("Measured training is disabled; no recognition result is claimed.", flush=True)
'''


EVALUATE = r'''
#@title 5. Evaluate both final models once on original C30 inputs and replay the fixed scorer
with evidence_guard("original-C30-evaluation"):
    if RUN_FULL_TRAINING:
        training.verify_pair(WORK)
        from export_orientation_training_r150 import verify_export
        for role in ROLES:
            name = "export-" + role
            folder = WORK / "exports" / role
            if folder.exists():
                existing = json.loads((folder / "receipt.json").read_bytes()) if (folder / "receipt.json").is_file() else None
                if existing is not None and existing.get("status") == "complete":
                    verify_export(WORK, role)
                else:
                    if existing is not None:
                        require(existing.get("schema") == "r150-head-export-receipt-v1" and existing.get("status") == "failed"
                                and existing.get("role") == role
                                and existing.get("training_receipt_sha256") == digest(WORK / "runs" / role / "receipt.json"),
                                "Unexpected partial export identity; preserved for review")
                    attempt = "failed-export-" + role + "-" + SESSION + "-" + uuid.uuid4().hex[:6]
                    members = [p.relative_to(WORK).as_posix() for p in folder.iterdir() if p.is_file() and not p.is_symlink()]
                    if members:
                        save_bundle(attempt, members)
                    complete_rows = sum(bool(line.strip()) for line in (folder / "progress.jsonl").read_text().splitlines()) if (folder / "progress.jsonl").is_file() else 0
                    note = {"role": role, "preserved_bundle": attempt, "reported_actual_forwards": None if existing is None else existing["actual_forward_calls"],
                            "completed_forward_rows_lower_bound": complete_rows,
                            "interpretation": "A retry can add up to30 forwards;30 is per completed export, not lifetime attempted work"}
                    immutable(LOGS / (attempt + ".json"), (json.dumps(note, sort_keys=True) + "\n").encode())
                    print("Preserved incomplete export:", note, flush=True)
                    preserve(folder)
            if not (folder / "receipt.json").is_file() and (BACKUP / "bundles" / name / "ready.json").is_file():
                restore_bundle(name)
            if not (folder / "receipt.json").is_file():
                if folder.exists():
                    preserve(folder)
                run([sys.executable, "-B", SOURCE / "scripts/export_orientation_training_r150.py", "export", "--work", WORK, "--role", role],
                    "CPU-original-C30-30-forwards-" + role)
            receipt, _ = verify_export(WORK, role)
            save_bundle(name, [f"exports/{role}/receipt.json", *[f"exports/{role}/{rel}" for rel in receipt["output_sha256"]]])
        run([sys.executable, "-B", SOURCE / "scripts/export_orientation_training_r150.py", "score", "--work", WORK], "pure-fixed-C30-comparison")
        result = json.loads((WORK / "evaluation/results.json").read_bytes())
        require(result["status"] == "complete", "Evaluation incomplete")
        EVALUATION_VERIFIED = True
        for role in ROLES:
            values = result["controls"][role]["one2one"]["metrics"]
            print(role, "primary misses / total extras:", values["fn"], "/", values["fp"], flush=True)
        print("Joint criterion vs contemporary control:", result["joint_improvement"]["met_on_reused_C30"], flush=True)
        print("Joint criterion vs historical R144 79/49:", result["historical_R144_comparison"]["candidate_joint_improvement_over_historical"], flush=True)
        print("C30 is reused developmental evidence. No model is automatically adopted.", flush=True)
'''


DELIVER = r'''
#@title 6. Save the completed models and download the diagnostic evidence
with evidence_guard("delivery"):
    verify_source()
    if EVALUATION_VERIFIED:
        training.verify_pair(WORK)
        full = package_delivery(include_models=True, reason="Verified paired 35-pass training and original-view C30 comparison")
        print("Completed model/evidence archive remains in Drive:", full, flush=True)
    diagnostic = package_delivery(reason="R150 experiment evidence")
    stored = sum(p.stat().st_size for p in BACKUP.rglob("*") if p.is_file() and not p.is_symlink())
    print("Actual recovery/bundle storage:", round(stored / 2**30, 2), "GiB", flush=True)
    print("Share the diagnostic ZIP for review; retain the full models and exact recovery states in Drive.", flush=True)
    files.download(str(diagnostic))
'''


def cell(kind, source, identity):
    value = {"cell_type": kind, "id": identity, "metadata": {"id": identity},
             "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
        value["metadata"]["cellView"] = "form"
    return value


def build(source_commit):
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit or "") or source_commit == "0" * 40:
        raise ValueError("A complete immutable published source commit is required")
    hashes = source_files()
    for relative, expected in hashes.items():
        raw = subprocess.check_output(["git", "show", source_commit + ":" + relative], cwd=ROOT)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Immutable source differs from local dependency: " + relative)
    packed = base64.b64encode(zlib.compress(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode(), 9)).decode()
    setup = SETUP.replace("@SOURCE_COMMIT@", source_commit).replace("@SOURCE_HASHES@", packed)
    cells = [cell("markdown", """
        # R150 · A paired orientation warm-start screen

        **Choose A100 GPU when available, or L4, then Run all six cells.** Batch 2 is
        fixed. Actual runtime and memory pilots must pass; there is no automatic
        batch reduction. Drive holds a verified save after every measured pass.
        Allow several GB for exact optimizer/gradient/EMA states and proof evidence.
        Pilot time and actual storage are reported during execution.

        Two models start from the same authenticated R144 checkpoint with fresh
        optimizers and a restarted head-loss schedule. Both receive 35 complete
        passes over the same 113 fitting photographs. The reference uses a centered
        original-scale zero view on a 1472-square canvas. The candidate cycles through
        the same predeclared finite −20°,0°,+20° views. Known corners transform;
        unknown corners remain unknown. Rectangle-enclosure labels have sampled
        visual qualification, with its limits retained.

        Both arms complete before the fixed original-view C30 comparison. The
        primary outcomes are missed fronts and total extras together. Corners,
        including five-pixel bins, remain secondary diagnostics. This is an
        exploratory screen on reused related-footage data, not an adopted model
        or independent-recording generalization result.

        A fresh run includes 70 measured full-resolution passes plus 14 GPU software
        gate passes and two CPU320 pilots. No per-pass recognition tuning occurs.
        Untick RUN_FULL_TRAINING in cell 1 to stop after software gates. After a
        disconnect, reconnect the same GPU/runtime and Run all again. Completed
        arms, gate receipts and C30 exports are authenticated and reused. Partial
        training resumes only from the verified full FP32 epoch-boundary state;
        a native last.pt alone is not exact optimization continuation. Changed
        source, packages or hardware fail closed and preserve existing evidence.
        """, "r150-overview")]
    for title, source in (("source", setup), ("inputs", PREPARE), ("gates", GATES),
                          ("training", TRAIN), ("evaluation", EVALUATE), ("delivery", DELIVER)):
        compile(textwrap.dedent(source).strip(), "<r150-" + title + ">", "exec")
        cells.append(cell("code", source, "r150-" + title))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "accelerator": "GPU",
            "colab": {"name": "baomai_orientation_training_r150.ipynb", "provenance": [], "toc_visible": False},
            "source_commit": source_commit, "source_files_sha256": hashes,
            "experiment": "orientation-training-r150", "full_training_default": True, "recognition_result": False,
            "reused_developmental_C30": True, "DEV_scoring": False}, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_commit)
    raw = (json.dumps(result, ensure_ascii=False, indent=1) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"path": str(args.output.resolve()), "source_commit": args.source_commit,
                      "code_cells": 6, "source_files": len(result["metadata"]["source_files_sha256"]),
                      "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "recognition_result": False}))


if __name__ == "__main__":
    main()
