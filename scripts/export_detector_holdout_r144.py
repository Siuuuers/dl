#!/usr/bin/env python3
"""Export fixed native heads after R144 training; no reference labels are read."""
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
    from train_detector_holdout_r144 import expected_budget, settings_for, source_hashes, verify_progress, verify_trace
    roles = json.loads(checked(args.roles, ROLE_AUDIT_SHA).read_text())
    need(roles["source_manifest_sha256"] == SOURCE_MANIFEST_SHA,
         "Global TRAIN source differs")
    training = json.loads(args.training_receipt.read_text())
    run_dir = args.training_receipt.resolve().parent
    need(run_dir.parent.name == "runs", "Training receipt must belong to its verified work tree")
    staging_path = run_dir.parent.parent / "staging.json"
    plan = json.loads(staging_path.read_text())
    sources = source_hashes(ROOT)
    need(training["source_sha256"] == plan["source_files_sha256"] == sources
         and training["staging_sha256"] == sha(staging_path)
         and plan["inputs_sha256"]["audit.json"] == sha(args.roles),
         "Training implementation or staged photograph roles differ")
    need(training["recipe"] == settings_for(training["mode"], training["runtime"]["device"]),
         "Training recipe differs")
    verify_progress(training, expected_budget(training["recipe"]))
    verify_trace(run_dir / "consumed-batches.jsonl", plan, training)
    for relative, expected in training["artifacts"].items():
        checked(run_dir / relative, expected)
    expected_mode = "train" if args.mode == "heldout" else "cpu-pilot"
    epoch = 200 if args.mode == "heldout" else 1
    budget = (5800, 22600, 373) if args.mode == "heldout" else (29, 113, 10)
    need(training["schema"] == "detector-holdout-r144-training-v1"
         and training["mode"] == expected_mode
         and training["status"] == ("complete" if args.mode == "heldout" else "pilot-complete")
         and training["epochs"] == list(range(1, epoch + 1))
         and tuple(training[k] for k in ("batches", "images", "steps")) == budget,
         "Required fixed training/pilot is incomplete or differs")
    need(training["role_manifest_sha256"] == sha(args.roles)
         and training["source_manifest_sha256"] == SOURCE_MANIFEST_SHA,
         "Detector training was bound to different photograph roles")
    need(training["C_detector_exposure"] == training["DEV_detector_exposure"] == 0
         and training["fixed_output"]["epoch"] == epoch,
         "Training exposure or final checkpoint rule differs")
    need(training["model_forward_calls"]["ema_validation_model"] == 0,
         "Unexpected validation model forwards")
    weights = args.training_receipt.parent / "fit/weights/last.pt"
    checked(weights, training["artifacts"]["fit/weights/last.pt"])
    ids = roles["split"]["heldout"] if args.mode == "heldout" else roles["split"]["detector_fit"][:1]
    entries = [r for r in roles["records"] if r["id"] in ids]
    need(len(entries) == (30 if args.mode == "heldout" else 1), "Export photo membership differs")
    for row in entries:
        checked(args.images / row["image_file"], row["image_sha256"])
    return roles, training, weights, entries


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
    save(args.output / "plan.json", {"schema": "r144-head-export-plan-v1", **bindings,
        "mode": args.mode, "image_ids": [r["id"] for r in entries], "labels_read": False,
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
                frame, branch_traces = {}, {}
                for branch in HEADS:
                    head.end2end = branch == "one2one"
                    decoded = head._inference(raw[branch])
                    need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32
                         and bool(torch.isfinite(decoded).all()), "Native decode contract differs")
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
        save(args.output / "proposals.json.gz", {"schema": "r144-heldout-proposals-v1", **bindings,
            "mode": args.mode, "reference_labels_used": False, "images": frames})
        save(args.output / "receipt.json", {"schema": "r144-head-export-receipt-v1", **bindings,
            "status": "complete" if failure is None else "failed", "mode": args.mode,
            "failure": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
            "labels_read": False, "actual_forward_calls": len(calls), "completed_images": len(frames),
            "requested_images": len(entries), "optimizer_updates": 0,
            "model_state_unchanged": before is not None and before == after,
            "model_state_after_sha256": after, "final_200_pass_training_validated": args.mode == "heldout",
            "runtime": environment, "elapsed_seconds": time.perf_counter() - started,
            "output_sha256": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}})
    if failure is not None:
        raise failure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("smoke", "heldout"), required=True)
    p.add_argument("--roles", type=Path, required=True)
    p.add_argument("--training-receipt", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    execute(p.parse_args())


if __name__ == "__main__":
    main()
