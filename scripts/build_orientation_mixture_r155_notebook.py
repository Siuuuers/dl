#!/usr/bin/env python3
"""Build the separate six-cell R155 notebook without running a model.

A draft has an immediate execution guard and no claimed runtime commit. A
release build requires the release owner's published immutable source commit,
verifies every local dependency against it, and compiles all six code cells.
"""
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

import build_orientation_training_r150_notebook as inherited


ROOT = Path(__file__).resolve().parents[1]


def source_files():
    from orientation_mixture_r155 import source_hashes
    return source_hashes()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Inherited notebook fragment changed; inspect before adaptation")
    return source.replace(old, new, 1)


def mixture_identity(source):
    return (source.replace("orientation_training_r150", "orientation_mixture_r155")
            .replace("orientation-training-r150", "orientation-mixture-r155")
            .replace("r150-", "r155-").replace("R150", "R155"))


# Reuse the authenticated process, persistence and failure-preservation flow.
# Only study identity, explicit treatments, reference staging and declared
# outcome reporting change. R150 source files and recovery formats stay frozen.
SETUP = mixture_identity(inherited.SETUP)
SETUP = replace_once(SETUP,
    '{"dataset", "variants", "heldout", "initializer", "inputs", "recovery"}',
    '{"dataset", "variants", "heldout", "initializer", "inputs", "recovery", "evaluation-reference"}')
SETUP = replace_once(SETUP, '    for path in LOGS.rglob("*"):', '''    # These private manifests bind the separate reference; label copies stay in
    # the independently sealed input capsule and local reference directory.
    for name in ("manifest.json", "annotation-delta.json", "receipt.json"):
        path = WORK / "evaluation-reference" / name
        if path.is_file() and not path.is_symlink():
            selected["work/evaluation-reference/" + name] = path
    for path in LOGS.rglob("*"):''')
SETUP = replace_once(SETUP, '# R155 paired orientation warm-start screen', '# R155 full-versus-reduced orientation mixture')
SETUP = replace_once(SETUP,
    '"The candidate uses a fixed balanced finite -20/0/+20 degree schedule; the reference uses the zero canvas. "',
    '"The fresh reference uses [-20,0,+20,-20,0,+20]; the fresh candidate uses [-20,0,0,0,0,+20]. "')
SETUP = replace_once(SETUP,
    '"Both keep original image scale on 1472-square canvases and the same observed photometric/flip draws. "',
    '"Both keep original scale on 1472-square canvases, paired nuisance draws, and exact final image/label equality on shared schedule slots. "')
SETUP = replace_once(SETUP,
    '"The two final models each receive 30 original-view C30 forwards after both arms complete. Both numeric decoders are saved. "',
    '"The final models each receive 30 original-view CPU FP32 forwards after both arms complete. Both full numeric decoders are saved. "\n'
    '          "Scoring uses the separately authenticated R154 C30/911 reference; original source staging remains C30/910. "')


PREPARE = mixture_identity(inherited.PREPARE.split('    INITIALIZER = ', 1)[0])
PREPARE = PREPARE.replace('Install the pinned runtime and stage the qualified finite views',
                          'Stage original sources, finite views and the sealed evaluation reference')
PREPARE += r'''
    def authenticated_drive_file(filename, expected_sha, expected_bytes=None):
        require(Path(filename).name == filename, "Input discovery requires one generic filename")
        matches = []
        for path in sorted(Path("/content/drive/MyDrive").rglob(filename)):
            if not path.is_file() or path.is_symlink():
                continue
            if expected_bytes is not None and path.stat().st_size != expected_bytes:
                continue
            if digest(path) == expected_sha:
                matches.append(path)
        require(bool(matches), "Missing authenticated " + filename + ". Place the supplied input in MyDrive and rerun this cell.")
        # Several copies with identical authenticated bytes are interchangeable.
        print("Found authenticated", filename, "copies:", len(matches), flush=True)
        return matches[0]

    INITIALIZER = authenticated_drive_file("last.pt",
        "0cfddbd2ea6b75388875894ca74c28163521929c0fe773ed1a94d95f41ca74df", 106701518)
    reference = json.loads((SOURCE / "docs/thesis/evidence/orientation-mixture-r155/protocol.json").read_bytes())["evaluation"]["reference"]
    REFERENCE_CAPSULE = authenticated_drive_file(reference["archive_filename"], reference["archive_sha256"], reference.get("archive_bytes"))
    def command(action, *extra):
        verify_source()
        return [sys.executable, "-B", SOURCE / "scripts/orientation_mixture_r155.py", action, "--work", WORK, *extra]
    if WORK.exists() and not (WORK / "staging.json").is_file():
        preserve(WORK)
    if not WORK.exists():
        run(command("prepare", "--inputs", INPUTS, "--checkpoint", INITIALIZER), "stage-qualified-F-finite-views")
    else:
        run(command("verify-stage"), "verify-existing-finite-views")
    run([sys.executable, "-B", SOURCE / "scripts/export_orientation_mixture_r155.py", "prepare-reference",
         "--work", WORK, "--reference-capsule", REFERENCE_CAPSULE], "authenticate-separate-C911-reference")
    print("Prepared F113 and 339 finite views. Original source C910 remains unchanged; separate scoring reference C911 is authenticated.", flush=True)
'''


GATES = mixture_identity(inherited.GATES)
for name in ("verify_completed", "persist_completed", "restore_completed"):
    GATES = GATES.replace("recovery." + name, "training." + name)
GATES = replace_once(GATES,
    '    print("A fresh notebook run uses 84 full-resolution pass equivalents: 70 measured and 14 GPU software gates, plus two CPU320 pilots.", flush=True)',
    '    print("A fresh full/reduced pair uses 84 full-resolution pass equivalents: 70 measured and 14 new GPU gates, plus two CPU320 pilots. No zero-only arm is added.", flush=True)')

TRAIN = mixture_identity(inherited.TRAIN)
TRAIN = replace_once(TRAIN,
    '        print("Verified measured pairing:", pair["batches_compared"], "batches per arm, 76 updates per arm.", flush=True)',
    '        print("Verified measured pairing:", pair["batches_compared"], "batches per arm, 76 updates per arm; shared-slot final pixels and labels are checked.", flush=True)')

EVALUATE = mixture_identity(inherited.EVALUATE)
EVALUATE = EVALUATE.replace('Evaluate both final models once on original C30 inputs and replay the fixed scorer',
                            'Evaluate the final pair at fixed .25 on the sealed R154 C30/911 reference')
EVALUATE = replace_once(EVALUATE,
    '        from export_orientation_mixture_r155 import verify_export',
    '        from export_orientation_mixture_r155 import verify_export, verify_reference\n        verify_reference(WORK)')
EVALUATE = replace_once(EVALUATE,
    '        print("Joint criterion vs historical R144 79/49:", result["historical_R144_comparison"]["candidate_joint_improvement_over_historical"], flush=True)',
    '        print("Separate other29 improvement with dominant-miss preservation:", result["prospective_subgroup_preservation"]["met"], flush=True)\n'
    '        print("Other29 no worse than saved R150 zero arm on this same C911 reference:", result["historical_saved_R150_comparisons"]["candidate_other29_no_worse_than_saved_zero"], flush=True)\n'
    '        print("Scoring reference:", result["evaluation_reference"]["version"], "fronts:", result["fronts"], flush=True)')

DELIVER = mixture_identity(inherited.DELIVER)


def cell(kind, source, identity):
    return inherited.cell(kind, source, identity)


def build(source_commit=None, *, draft=False):
    if draft:
        if source_commit is not None:
            raise ValueError("A disabled draft must not claim a runtime commit")
    elif not re.fullmatch(r"[0-9a-f]{40}", source_commit or "") or source_commit == "0" * 40:
        raise ValueError("The release owner's complete published immutable source commit is required")
    hashes = source_files()
    if not draft:
        from orientation_mixture_r155 import protocol
        protocol()
        for relative, expected in hashes.items():
            raw = subprocess.check_output(["git", "show", source_commit + ":" + relative], cwd=ROOT)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Immutable source differs from local dependency: " + relative)
    packed = base64.b64encode(zlib.compress(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode(), 9)).decode()
    setup = SETUP.replace("@SOURCE_COMMIT@", source_commit or "PENDING_PUBLISHED_SOURCE").replace("@SOURCE_HASHES@", packed)
    if draft:
        setup = ('raise RuntimeError("Preparation draft: execution is disabled until the release owner supplies a published R155 runtime commit and rebuilds this notebook.")\n' + setup)
    note = "**Preparation draft: execution is disabled and the published runtime pin is pending.**\n\n" if draft else ""
    overview = note + textwrap.dedent("""
        # R155 · Full versus reduced orientation mixture

        Choose A100 when available, or L4, and run all six code cells. Batch 2,
        the 1472-square canvas and 35 complete fitting passes per arm are fixed.
        Actual CPU and GPU gates and independent-process continuation proofs
        must pass for both new arms. No additional zero-only arm is run.

        Both models start from the same authenticated R144 final checkpoint
        with fresh optimizer, criterion schedule and EMA. The full-mixture
        reference has six slots `[-20,0,+20,-20,0,+20]`; the reduced candidate
        has `[-20,0,0,0,0,+20]`. They use the same F113 sources and source-phase
        schedule. Final image tensors and labels must agree at all 2,637 shared
        slots. Each measured arm consumes 3,955 presentations and 1,995 batches
        with 76 updates. These are repeated views of existing photographs.

        Cell 2 finds the authenticated initializer and the supplied generic
        `cassette-evaluation-reference-r154.zip` in MyDrive. Their hashes decide
        identity; no private Drive file ID is embedded. Original source staging
        retains C30/910. Evaluation explicitly uses the separate sealed R154
        reference with 911 fronts, 1,659 known endpoints and 772 complete pairs.
        Both final arms finish before the 60 original-view CPU FP32 exports.

        The primary criterion compares paired misses and total extras at the
        fixed .25 cutoff. A separate prospective flag requires other-29 joint
        improvement and no increase in dominant-photo misses. Saved R150 zero
        and full arms are historical same-reference comparators. Alternate-head
        results, endpoint availability, paired continuous errors and 5/10-pixel
        bins are descriptive. Five pixels is not an application tolerance.

        A fresh run includes 70 measured full-resolution passes, 14 GPU gate
        pass equivalents and two CPU320 pilots. Failed attempts and retries add
        work and remain preserved. Full numeric decoders, export failures and
        final model artifacts are retained. Exact FP32 epoch states persist in
        Drive; a native last.pt is an inference export, not optimizer recovery.

        After a disconnect, reconnect the same runtime and run all again.
        Compatible completed work is authenticated and reused. Partial runs
        resume only from verified epoch boundaries. Changed source or runtime
        fails closed. Untick RUN_FULL_TRAINING to stop after software gates.
        C30 is reused related-footage development evidence. No threshold,
        geometry, extra arm, output group or model is automatically selected.
        """)
    cells = [cell("markdown", textwrap.dedent(overview), "r155-overview")]
    for title, source in (("source", setup), ("inputs", PREPARE), ("gates", GATES),
                          ("training", TRAIN), ("evaluation", EVALUATE), ("delivery", DELIVER)):
        compile(textwrap.dedent(source).strip(), "<r155-" + title + ">", "exec")
        cells.append(cell("code", source, "r155-" + title))
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"name": "baomai_orientation_mixture_r155.ipynb", "provenance": [], "toc_visible": False},
        "source_commit": source_commit, "source_files_sha256": hashes,
        "runtime_pin_status": "pending_publication" if draft else "immutable_source_verified_release_owner_publication",
        "draft": draft, "execution_disabled": draft,
        "experiment": "orientation-mixture-r155", "full_training_default": True,
        "recognition_result": False, "reused_developmental_C30": True, "DEV_scoring": False},
        "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit")
    parser.add_argument("--draft", action="store_true", help="Write a visibly disabled preparation draft with no runtime pin")
    parser.add_argument("--replace-draft", action="store_true", help="Replace only an unexecuted generated R155 draft")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_commit, draft=args.draft)
    raw = (json.dumps(result, ensure_ascii=False, indent=1) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        previous = json.loads(args.output.read_bytes())
        if not (args.replace_draft and previous.get("metadata", {}).get("experiment") == "orientation-mixture-r155"
                and previous["metadata"].get("draft") is True
                and all(not value.get("outputs") and value.get("execution_count") is None
                        for value in previous["cells"] if value["cell_type"] == "code")):
            raise ValueError("Existing notebook preserved; only an explicit unexecuted-draft replacement is allowed")
        args.output.write_bytes(raw)
    else:
        with args.output.open("xb") as stream:
            stream.write(raw)
    print(json.dumps({"path": str(args.output.resolve()), "source_commit": args.source_commit,
                      "draft": args.draft, "execution_disabled": args.draft, "code_cells": 6,
                      "source_files": len(result["metadata"]["source_files_sha256"]),
                      "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "recognition_result": False}))


if __name__ == "__main__":
    main()
