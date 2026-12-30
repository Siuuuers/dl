#!/usr/bin/env python3
"""Export both fixed R150 arms on original C30 inputs, then score saved arrays.

Exports read no reference label contents and use exactly 30 forwards per arm.
Scoring is pure array replay. All per-image outputs remain private.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from audit_score_assignment_r65 import NATIVE_FILES, state_hash
from export_head_selector_r142 import original_pool
from pose_checkpoint import check_loaded_pose_model
from run_current_heads_r75 import EXTRA_NATIVE, mapped_records
from run_one2one_background_r94 import fixed_suppression, native_stage

ROOT = Path(__file__).resolve().parents[1]
ROLE_AUDIT_SHA = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
SOURCE_MANIFEST_SHA = "a9a7785b193381e0a1809bdb6d66b7ace7d810a96a993fd7b7ecab3a8ce90cd3"
HEADS = ("one2many", "one2one")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path) == expected,
         "Input identity differs: " + path.name)
    return path


def save(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if str(path).endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    with Path(path).open("xb") as stream:
        stream.write(data)


def input_contract(args):
    import orientation_training_r150 as training
    pair = training.verify_pair(args.work)
    plan = training.verify_stage(args.work)
    run = training.verify_run(args.work, args.role)
    args.roles = args.work / "inputs/audit.json"
    args.training_receipt = args.work / "runs" / args.role / "receipt.json"
    args.images = args.work / "heldout/images"
    roles = json.loads(checked(args.roles, ROLE_AUDIT_SHA).read_bytes())
    weights = checked(args.training_receipt.parent / "fit/weights/last.pt", run["artifacts"]["fit/weights/last.pt"])
    entries = plan["heldout_records"]
    need(len(entries) == 30 and sum(r["front_count"] for r in entries) == 910, "Original C30 census differs")
    for row in entries:
        checked(args.images / row["image_file"], row["image_sha256"])
    return roles, run, weights, entries


def runtime(torch, cv2, ultralytics):
    versions = {n: importlib.metadata.version(n) for n in (
        "torch", "torchvision", "ultralytics", "numpy", "Pillow", "opencv-python-headless")}
    need(versions["ultralytics"] == "8.4.182", "Pinned native model implementation required")
    native = {**NATIVE_FILES, **EXTRA_NATIVE}
    for path, expected in native.items():
        checked(Path(ultralytics.__file__).parent / path, expected)
    return {"python": platform.python_version(), "packages": versions,
            "device": "cpu", "cv2_version": cv2.__version__, "native_files_sha256": native,
            "precision": "FP32", "unfused": True}


def execute(args):
    roles, training, weights, entries = input_contract(args)
    need(not args.output.exists(), "Existing export preserved; use a fresh output directory")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.parent / "inference-settings"))
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    environment = runtime(torch, cv2, ultralytics)
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    bindings = {"role_manifest_sha256": sha(args.roles),
        "source_manifest_sha256": SOURCE_MANIFEST_SHA,
        "training_receipt_sha256": sha(args.training_receipt), "model_sha256": sha(weights)}
    save(args.output / "plan.json", {"schema": "r150-head-export-plan-v1", **bindings,
        "mode": "heldout", "role": args.role, "image_ids": [r["id"] for r in entries], "labels_read": False,
        "runtime": environment, "created_at_utc": datetime.now(timezone.utc).isoformat()})
    model, hook, before = None, None, None
    calls, traces, frames = [], [], {}
    failure = None
    try:
        wrapper = YOLO(str(weights))
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().to("cpu").eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1
             and list(head.kpt_shape) == [2, 3], "Fixed two-corner architecture differs")
        need(any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()), "Expected an unfused model")
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        before = state_hash(model)
        hook = model.register_forward_pre_hook(lambda module, values: calls.append(list(values[0].shape)))
        letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
        with (args.output / "progress.jsonl").open("x") as progress, torch.inference_mode():
            for entry in entries:
                raster = cv2.imread(str(checked(args.images / entry["image_file"], entry["image_sha256"])))
                need(raster is not None and raster.shape == (720, 1280, 3) and raster.dtype == np.uint8,
                     "Original input pixels differ")
                processed = letterbox(image=raster)
                tensor = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
                need(list(tensor.shape) == [1, 3, 736, 1280], "Native input shape differs")
                head.end2end = False
                primary, raw = model(tensor)
                need(set(raw) == set(HEADS), "Model forward lacks both trained branches")
                frame, branch_traces, full_decoders = {}, {}, {}
                for branch in HEADS:
                    head.end2end = branch == "one2one"
                    decoded = head._inference(raw[branch])
                    need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32
                         and bool(torch.isfinite(decoded).all()), "Native decode contract differs")
                    full_decoders[branch] = decoded.numpy().copy()
                    if branch == "one2many":
                        need(torch.equal(primary, decoded), "Native alternate decode differs")
                        stage = decoded.numpy().copy()
                        pool = torch.arange(19320, dtype=torch.long)
                    else:
                        native_top = head.postprocess(decoded.permute(0, 2, 1))
                        _, _, indices = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                        pool = indices[0]
                        reconstructed = torch.cat([decoded[0, :4, pool].T, decoded[0, 4, pool, None],
                            torch.zeros((300, 1)), decoded[0, 5:, pool].T], dim=1)
                        need(tuple(native_top.shape) == (1, 300, 12) and torch.equal(native_top[0], reconstructed),
                             "Primary top300 anchor reconstruction differs")
                        stage = native_top.numpy().copy()
                        frame.update(original_pool(stage, pool.tolist()))
                    rows, selected, low_count = native_stage(stage, branch)
                    native = mapped_records(rows.numpy())
                    anchor_ids = pool[selected].tolist()
                    final, suppression = fixed_suppression(native, branch)
                    final_ids = [anchor_ids[i] for i in suppression["retained_native_prediction_indices"]]
                    frame[branch] = {"native_predictions": native, "native_anchor_ids": anchor_ids,
                        "predictions": final, "final_anchor_ids": final_ids, "suppression": suppression}
                    branch_traces[branch] = {"decoded_sha256": hashlib.sha256(decoded.numpy().tobytes()).hexdigest(),
                        "decoded_shape": list(decoded.shape), "native_low_floor_outputs": low_count,
                        "native_outputs_above_025": len(native), "final_outputs": len(final),
                        "native_anchor_ids": anchor_ids, "final_anchor_ids": final_ids}
                with (args.output / ("full-decoder-" + entry["id"] + ".npz")).open("xb") as stream:
                    np.savez_compressed(stream, **full_decoders)
                head.end2end = False
                frames[entry["id"]] = frame
                trace = {"image_id": entry["id"], "input_tensor_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
                         "forward_number": len(calls), "heads": branch_traces}
                traces.append(trace)
                progress.write(json.dumps(trace, sort_keys=True, allow_nan=False) + "\n")
                progress.flush()
                print(json.dumps({"completed_images": len(frames), "requested_images": len(entries)}), flush=True)
        need(calls == [[1, 3, 736, 1280]] * len(entries), "Forward accounting differs")
        need(all(not m.training for m in model.modules())
             and all(not p.requires_grad and p.grad is None for p in model.parameters()),
             "Inference is no longer frozen")
        need(state_hash(model) == before, "Model state changed during export")
    except BaseException as error:
        failure = error
    finally:
        if hook is not None:
            hook.remove()
        after = state_hash(model) if model is not None and before is not None else None
        bindings["model_state_sha256"] = before
        save(args.output / "traces.json", traces)
        save(args.output / "proposals.json.gz", {"schema": "r150-heldout-proposals-v1", **bindings,
            "mode": "heldout", "role": args.role, "reference_labels_used": False, "images": frames})
        save(args.output / "receipt.json", {"schema": "r150-head-export-receipt-v1", **bindings,
            "status": "complete" if failure is None else "failed", "mode": "heldout", "role": args.role,
            "failure": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
            "labels_read": False, "actual_forward_calls": len(calls), "completed_images": len(frames),
            "requested_images": len(entries), "optimizer_updates": 0,
            "model_state_unchanged": before is not None and before == after,
            "model_state_after_sha256": after, "final_35_pass_paired_training_validated": True,
            "both_full_numeric_decoders_saved": True,
            "runtime": environment, "elapsed_seconds": time.perf_counter() - started,
            "output_sha256": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}})
    if failure is not None:
        raise failure


def verify_export(work, role, plan=None, training=None):
    import orientation_training_r150 as t
    work = Path(work)
    plan = plan or t.verify_stage(work)
    training = training or t.verify_run(work, role)
    folder = work / "exports" / role
    receipt = json.loads((folder / "receipt.json").read_bytes())
    expected = {"role_manifest_sha256": ROLE_AUDIT_SHA,
                "source_manifest_sha256": SOURCE_MANIFEST_SHA,
                "training_receipt_sha256": sha(work / "runs" / role / "receipt.json"),
                "model_sha256": training["artifacts"]["fit/weights/last.pt"]}
    need(receipt["schema"] == "r150-head-export-receipt-v1" and receipt["status"] == "complete"
         and receipt["role"] == role and receipt["mode"] == "heldout" and receipt["failure"] is None
         and receipt["actual_forward_calls"] == receipt["completed_images"] == receipt["requested_images"] == 30
         and receipt["optimizer_updates"] == 0 and receipt["labels_read"] is False
         and receipt["final_35_pass_paired_training_validated"] is True
         and receipt["both_full_numeric_decoders_saved"] is True
         and receipt["model_state_unchanged"] is True
         and receipt["model_state_sha256"] == receipt["model_state_after_sha256"], "Export contract differs")
    need(all(receipt[k] == v for k, v in expected.items()), "Export bindings differ")
    for name, expected_sha in receipt["output_sha256"].items():
        need(Path(name).name == name, "Unsafe export artifact name")
        checked(folder / name, expected_sha)
    exported = json.loads(gzip.decompress((folder / "proposals.json.gz").read_bytes()))
    need(exported["schema"] == "r150-heldout-proposals-v1" and exported["role"] == role
         and exported["reference_labels_used"] is False
         and all(exported[k] == receipt[k] for k in (*expected, "model_state_sha256")), "Proposal bindings differ")
    ids = [r["id"] for r in plan["heldout_records"]]
    need(set(exported["images"]) == set(ids) and len(exported["images"]) == 30, "Export membership differs")
    traces = json.loads((folder / "traces.json").read_bytes())
    need([r["image_id"] for r in traces] == ids
         and [r["forward_number"] for r in traces] == list(range(1, 31)), "Export forward ledger differs")
    for trace in traces:
        path = folder / ("full-decoder-" + trace["image_id"] + ".npz")
        need(path.name in receipt["output_sha256"], "Full decoder archive not authenticated")
        with np.load(path, allow_pickle=False) as arrays:
            need(set(arrays.files) == set(HEADS), "Full decoder branch inventory differs")
            for head in HEADS:
                array = arrays[head]
                need(array.shape == (1, 11, 19320) and array.dtype == np.float32 and np.isfinite(array).all()
                     and hashlib.sha256(array.tobytes()).hexdigest() == trace["heads"][head]["decoded_sha256"],
                     "Full numeric decoder differs from measured forward")
    return receipt, exported["images"]


def score(work):
    """Pure saved-array comparison; no checkpoint loading or prediction selection."""
    import orientation_training_r150 as training
    from analyze_holdout_return_r145 import compare, change_summary, score_summary
    from census_detector_holdout_r144 import _head, _snapshot
    from evaluate_pose import parse_pose_labels
    work = Path(work).resolve()
    pair = training.verify_pair(work)
    plan = training.verify_stage(work)
    protocol = training.protocol()
    dominant_sha = protocol["evaluation"]["dominant_image_sha256"]
    dominant = [r["id"] for r in plan["heldout_records"] if r["image_sha256"] == dominant_sha]
    need(len(dominant) == 1, "The predeclared R145 subgroup does not identify exactly one C source")
    exports = {role: verify_export(work, role, plan) for role in training.ROLES}
    need(exports["reference"][0]["runtime"] == exports["candidate"][0]["runtime"], "Paired CPU inference runtimes differ")
    historical = json.loads((ROOT / training.HISTORICAL).read_bytes())
    old_primary = historical["controls"]["primary"]["metrics"]
    need((old_primary["fn"], old_primary["fp"]) == (79, 49)
         and historical["authentication"]["bindings"]["model_sha256"] == training.CHECKPOINT_SHA
         and historical["authentication"]["bindings"]["role_manifest"] == ROLE_AUDIT_SHA,
         "Historical same-C30 R144 aggregate provenance differs")
    snapshots = {role: {head: [] for head in HEADS} for role in training.ROLES}
    per_image, changes = [], {head: [] for head in HEADS}
    for record in plan["heldout_records"]:
        image = record["id"]
        source = checked(work / "heldout" / record["label_relative_path"], record["label_sha256"])
        gold = parse_pose_labels(source.read_text(), 1280, 720, image)
        need(len(gold) == record["front_count"], "Original C label inventory differs")
        individual = {"image_id": image, "subgroup": "dominant" if image == dominant[0] else "other29", "snapshots": {}, "changes": {}}
        for role in training.ROLES:
            individual["snapshots"][role] = {}
            for head in HEADS:
                predictions, identities = _head(exports[role][1][image], head, 1280, 720)
                value = _snapshot(image, gold, predictions, [role + "/" + x for x in identities], 1280, 720)
                snapshots[role][head].append(value)
                individual["snapshots"][role][head] = value
        for head in HEADS:
            change = compare(individual["snapshots"]["reference"][head], individual["snapshots"]["candidate"][head])
            changes[head].append(change)
            individual["changes"][head] = {k: v for k, v in change.items() if k not in ("reassignments", "same_owner_references")}
        per_image.append(individual)
    summaries = {role: {head: score_summary(values) for head, values in heads.items()} for role, heads in snapshots.items()}
    before, after = (summaries[role]["one2one"]["metrics"] for role in training.ROLES)
    qualifies = after["fn"] <= before["fn"] and after["fp"] <= before["fp"] and (after["fn"] < before["fn"] or after["fp"] < before["fp"])
    beats_historical = after["fn"] <= 79 and after["fp"] <= 49 and (after["fn"] < 79 or after["fp"] < 49)
    subgroups = {name: {"photographs": sum(row["subgroup"] == name for row in per_image),
                       "arms": {role: {head: score_summary([row["snapshots"][role][head] for row in per_image if row["subgroup"] == name])
                                        for head in HEADS} for role in training.ROLES}}
                 for name in ("dominant", "other29")}
    public = {"schema": "orientation-training-r150-evaluation-v1", "status": "complete",
              "source_sha256": training.source_hashes(), "protocol_sha256": sha(ROOT / training.PROTOCOL),
              "training_pair": pair, "export_receipts_sha256": {role: sha(work / "exports" / role / "receipt.json") for role in training.ROLES},
              "photographs": 30, "fronts": 910, "evaluation": "Reused developmental original-view C30; no independent-recording evidence",
              "primary_head": "one2one", "controls": summaries, "predeclared_subgroups": subgroups,
              "changes": {head: {k: v for k, v in change_summary(values).items()
                                  if k not in ("matched_references_with_different_owner", "matched_references_with_same_owner")}
                          for head, values in changes.items()},
              "prediction_ownership_interpretation": "Gained/lost ground-truth reference identities are compared; prediction-owner equality across different checkpoints is not interpreted",
              "joint_improvement": {"criterion": "Primary misses and total extras: neither increases and at least one decreases",
                                    "met_on_reused_C30": qualifies, "delta_misses": after["fn"] - before["fn"],
                                    "delta_total_extras": after["fp"] - before["fp"], "automatic_model_promotion": False},
              "historical_R144_comparison": {"source_path": training.HISTORICAL, "source_sha256": sha(ROOT / training.HISTORICAL),
                  "same_C30_primary_misses": 79, "same_C30_primary_total_extras": 49,
                  "candidate_joint_improvement_over_historical": beats_historical,
                  "candidate_delta_misses": after["fn"] - 79, "candidate_delta_total_extras": after["fp"] - 49,
                  "contemporary_reference_delta_misses": before["fn"] - 79, "contemporary_reference_delta_total_extras": before["fp"] - 49,
                  "scope": "Authenticated historical aggregate comparator only; no historical rerun or per-identity baseline join"},
              "corner_interpretation": "Availability and continuous pixel errors are secondary; 5px and 10px are descriptive bins, not operational requirements",
              "detector_forwards_per_completed_pair_export": 60, "new_detector_forwards_for_this_scoring": 0,
              "full_numeric_decoders_preserved": True, "threshold_or_per_image_angle_search": False,
              "no_DEV_scoring": True}
    folder = work / "evaluation"
    folder.mkdir(exist_ok=True)
    outputs = {"results.json": public, "private-results.json.gz": {"schema": "orientation-training-r150-private-evaluation-v1", "public": public, "per_image": per_image}}
    for name, value in outputs.items():
        path = folder / name
        if path.exists():
            raw = path.read_bytes()
            need(json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw) == value, "Existing evaluation differs from replay")
        else:
            save(path, value)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "verify-export", "score"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--role", choices=("reference", "candidate"), default="reference")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.output = args.work / "exports" / args.role
    args.output.parent.mkdir(exist_ok=True)
    if args.command == "export":
        execute(args)
    elif args.command == "verify-export":
        verify_export(args.work, args.role)
    else:
        score(args.work)
    print(json.dumps({"command": args.command, "status": "complete"}), flush=True)


if __name__ == "__main__":
    main()

