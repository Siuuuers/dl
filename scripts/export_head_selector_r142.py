#!/usr/bin/env python3
"""Export frozen R139 dual-head records for a TRAIN-only proposal selector.

Parity is one predeclared original photograph, with both native heads. The
separate TRAIN export receives no development arrays and reads no label TXT.
Every execution uses a fresh output directory. No optimizer or training call is
made. Native stage selection and postclip suppression are unchanged.
"""
from __future__ import annotations
import argparse
import ast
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
from zipfile import ZIP_DEFLATED, ZipFile

sys.dont_write_bytecode = True
import numpy as np
from audit_score_assignment_r65 import NATIVE_FILES, state_hash
from pose_checkpoint import check_loaded_pose_model
from head_selector_r142 import FEATURE_NAMES, feature_matrix_and_support
from run_current_heads_r75 import EXTRA_NATIVE, mapped_records
from run_one2one_background_r94 import fixed_suppression, native_stage

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA = "b38ac3a99f63f8669776e00689ad5a4c24e6378b4e0bf09d0de5d67d53b5277d"
MODEL_STATE_SHA = "a3e040a25eae17797fcd32ec28b5d53129853b856876d685b49a7cc8d25f5720"
STAGING_SHA = "501bfff9171b4a4fcce34fdc274b8a0388e82841034a2bdf2650cb0cf753da19"
PARITY_ARRAYS_SHA = "302b97d3bfcd5a5ee24c36affa63798db6be0480d0f6694b6e890a5fa32efb8a"
PARITY_TRACES_SHA = "0199c7d24ddbbbc54a4285d11a167bdd60014c22dafdd9fb71cfab968e0e8914"
PARITY_IMAGE = "new_000007"
HEADS = ("one2many", "one2one")
BOUNDS = {"decoded_coordinate_atol_px": .05, "decoded_probability_atol": 1e-4,
          "feature_atol_dimensionless": .01}
COORDINATE_ROWS = [0, 1, 2, 3, 5, 6, 8, 9]
PROBABILITY_ROWS = [4, 7, 10]
EXPECTED_PACKAGES = {"torch": "2.14.1+cpu", "torchvision": "0.29.1+cpu",
    "ultralytics": "8.4.182", "numpy": "2.4.6", "Pillow": "13.0.0",
    "opencv-python-headless": "5.0.0.93", "psutil": "5.9.5"}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and sha(path) == expected, "Input identity differs: " + path.name)
    return path


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def fresh_json(path, value):
    data = encoded(value)
    if str(path).endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    with Path(path).open("xb") as stream:
        stream.write(data)


def source_hashes():
    pending, found = {Path(__file__).name}, {}
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = ROOT / "scripts" / name
        found[name] = sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                candidate = module.split(".")[0] + ".py"
                if (ROOT / "scripts" / candidate).is_file():
                    pending.add(candidate)
    return {"scripts/" + name: value for name, value in sorted(found.items())}


def runtime_record(torch, cv2, ultralytics):
    packages = {name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES}
    need(packages == EXPECTED_PACKAGES, "Pinned CPU inference packages differ")
    try:
        standard_cv = importlib.metadata.version("opencv-python")
    except importlib.metadata.PackageNotFoundError:
        standard_cv = None
    need(standard_cv is None, "Expected one cv2 provider, not overlapping OpenCV distributions")
    native = {**NATIVE_FILES, **EXTRA_NATIVE}
    package_root = Path(ultralytics.__file__).parent
    for relative, expected in native.items():
        checked(package_root / relative, expected)
    return {"python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(), "packages": packages, "device": "cpu",
        "torch_cuda_build": torch.version.cuda, "cv2_version": cv2.__version__,
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "native_files_sha256": native, "historical_GPU_runtime_reproduced": False}


def prepare(args):
    checked(args.weights, WEIGHT_SHA)
    checked(args.protocol, args.protocol_sha256)
    manifest = json.loads(checked(args.manifest, args.manifest_sha256).read_text())
    need(manifest["schema"] == "r142-source-inputs-v1" and manifest["staging_sha256"] == STAGING_SHA,
         "Authenticated R139 source manifest differs")
    entries = manifest["images"]
    need(len(entries) == manifest["image_count"] and len({r["id"] for r in entries}) == len(entries),
         "Input inventory repeats an identity")
    if args.mode == "parity":
        need(len(entries) == 1 and entries[0]["id"] == PARITY_IMAGE and entries[0]["split"] == "val",
             "Parity input is not the predeclared photograph")
        need(args.parity_arrays is not None and args.parity_traces is not None,
             "Parity requires saved native arrays and traces")
        checked(args.parity_arrays, PARITY_ARRAYS_SHA)
        traces = json.loads(checked(args.parity_traces, PARITY_TRACES_SHA).read_text())
        traces = {r["head"]: r for r in traces if r["role"] == "candidate" and r["image_id"] == PARITY_IMAGE}
        need(set(traces) == set(HEADS), "Fixed parity trace heads differ")
    else:
        need(len(entries) == 143 and all(r["split"] == "train" for r in entries)
             and sum(r["id"] == "frame_0127" for r in entries) == 1,
             "TRAIN export requires the complete 143-image union")
        need(args.parity_arrays is None and args.parity_traces is None,
             "TRAIN export does not consume DEV arrays or traces")
        traces = None
    entries = sorted(entries, key=lambda r: r["id"])
    for entry in entries:
        filename = entry["image_file"]
        need(filename == Path(filename).name and Path(filename).stem == entry["id"]
             and Path(filename).suffix.lower() in (".png", ".jpg", ".jpeg"), "Unexpected image filename")
        checked(args.images / filename, entry["image_sha256"])
    return entries, traces


def prior_parity(args, runtime, sources):
    if args.mode == "parity":
        need(args.parity_receipt is None, "Parity cannot consume a prior parity receipt")
        return None
    need(args.parity_receipt is not None, "TRAIN export requires the passed fixed parity receipt")
    receipt = json.loads(args.parity_receipt.read_text())
    need(receipt["status"] == "parity_completed" and receipt["actual_forward_calls"] == 1
         and receipt["completed_images"] == 1 and receipt["model_state_unchanged"]
         and receipt["failure"] is None, "Prior parity execution failed or was incomplete")
    folder = args.parity_receipt.parent
    for name in ("plan.json", "parity.json"):
        checked(folder / name, receipt["output_sha256"][name])
    plan = json.loads((folder / "plan.json").read_text())
    result = json.loads((folder / "parity.json").read_text())
    need(plan["mode"] == "parity" and plan["model_sha256"] == WEIGHT_SHA
         and plan["protocol_sha256"] == args.protocol_sha256 and plan["source_sha256"] == sources
         and plan["runtime"] == runtime and receipt["runtime"] == runtime,
         "Prior parity model, protocol, source or runtime changed")
    need(result["passed"] and result["image"] == PARITY_IMAGE and result["bounds"] == BOUNDS
         and set(result["heads"]) == set(HEADS), "Prior fixed numerical gate did not pass")
    return {"receipt_sha256": sha(args.parity_receipt), "parity_sha256": sha(folder / "parity.json"),
            "model_state_sha256": receipt["model_state_before_sha256"]}


def original_pool(stage, anchors):
    records = mapped_records(stage[0])
    valid = [i for i, row in enumerate(records)
             if row["bbox_xyxy"][2] > row["bbox_xyxy"][0] and row["bbox_xyxy"][3] > row["bbox_xyxy"][1]]
    excluded = [i for i in range(len(records)) if i not in set(valid)]
    return {"primary_pool_predictions": [records[i] for i in valid],
            "primary_pool_anchor_ids": [int(anchors[i]) for i in valid],
            "primary_pool_invalid_anchor_ids": [int(anchors[i]) for i in excluded]}


def saved_records(saved, prefix, branch):
    rows = saved[prefix + "/preclip_rows"]
    native = mapped_records(rows)
    final, suppression = fixed_suppression(native, branch)
    anchors = saved[prefix + "/selected_anchor_ids"].tolist()
    return {"native_predictions": native, "native_anchor_ids": anchors, "predictions": final,
            "final_anchor_ids": [anchors[i] for i in suppression["retained_native_prediction_indices"]],
            "suppression": suppression}


def parity_check(current, records, saved, input_sha, traces):
    result = {"image": PARITY_IMAGE, "bounds": BOUNDS, "heads": {},
              "recognition_labels_used": False, "recognition_gain_measured": False}
    for branch in HEADS:
        prefix = "candidate/" + branch + "/" + PARITY_IMAGE
        a, b = current[prefix + "/decoded"], saved[prefix + "/decoded"]
        trace = traces[branch]
        need(b.shape == (1, 11, 19320) and b.dtype == np.float32 and np.isfinite(b).all(),
             "Saved decoded contract differs")
        need(hashlib.sha256(b.tobytes()).hexdigest() == trace["full_decoded_sha256"],
             "Saved full decoded trace differs")
        old = saved_records(saved, prefix, branch)
        pa, pb = current[prefix + "/pool_anchor_ids"], saved[prefix + "/pool_anchor_ids"]
        value = {"input_tensor_hash_exact": input_sha == trace["input_tensor_sha256"],
            "coordinate_max_absolute_error_px": float(np.abs(a[:, COORDINATE_ROWS] - b[:, COORDINATE_ROWS]).max()),
            "probability_max_absolute_error": float(np.abs(a[:, PROBABILITY_ROWS] - b[:, PROBABILITY_ROWS]).max()),
            "decoded_bit_exact": bool(np.array_equal(a, b)),
            "all_anchor_score_025_admission_mask_exact": bool(np.array_equal(a[:, 4] > .25, b[:, 4] > .25)),
            "native_anchor_order_exact": records[branch]["native_anchor_ids"] == old["native_anchor_ids"],
            "final_anchor_order_exact": records[branch]["final_anchor_ids"] == old["final_anchor_ids"],
            "pool_membership_exact": set(pa.tolist()) == set(pb.tolist()),
            "pool_order_exact": bool(np.array_equal(pa, pb)),
            "pool_common_count": len(set(pa.tolist()) & set(pb.tolist()))}
        value["passed"] = (value["input_tensor_hash_exact"] and value["all_anchor_score_025_admission_mask_exact"]
            and value["native_anchor_order_exact"] and value["final_anchor_order_exact"]
            and value["coordinate_max_absolute_error_px"] <= BOUNDS["decoded_coordinate_atol_px"]
            and value["probability_max_absolute_error"] <= BOUNDS["decoded_probability_atol"])
        result["heads"][branch] = value
    old_primary = saved_records(saved, "candidate/one2one/" + PARITY_IMAGE, "one2one")
    old_alternate = saved_records(saved, "candidate/one2many/" + PARITY_IMAGE, "one2many")
    old_pool = original_pool(saved["candidate/one2one/" + PARITY_IMAGE + "/stage_input"],
                             saved["candidate/one2one/" + PARITY_IMAGE + "/pool_anchor_ids"])
    current_features, current_support = feature_matrix_and_support(records["one2many"]["predictions"],
        records["primary_pool_predictions"], records["one2one"]["predictions"])
    old_features, old_support = feature_matrix_and_support(old_alternate["predictions"],
        old_pool["primary_pool_predictions"], old_primary["predictions"])
    current_support_ids = [records["primary_pool_anchor_ids"][i] if i is not None else None for i in current_support]
    old_support_ids = [old_pool["primary_pool_anchor_ids"][i] if i is not None else None for i in old_support]
    same_rows = records["one2many"]["final_anchor_ids"] == old_alternate["final_anchor_ids"]
    feature_error = (np.abs(current_features - old_features).max(axis=0).tolist()
                     if same_rows and len(current_features) else [0.0] * len(FEATURE_NAMES)
                     if same_rows else None)
    feature_gate = {"names": list(FEATURE_NAMES), "alternate_rows_exact": same_rows,
        "alternate_anchor_ids": records["one2many"]["final_anchor_ids"],
        "current_support_anchor_ids": current_support_ids, "native_support_anchor_ids": old_support_ids,
        "support_anchor_ids_exact": same_rows and current_support_ids == old_support_ids,
        "maximum_absolute_error_by_feature": feature_error,
        "passed": same_rows and current_support_ids == old_support_ids and feature_error is not None
                  and max(feature_error, default=0.0) <= BOUNDS["feature_atol_dimensionless"]}
    result["features"] = feature_gate
    result["passed"] = all(v["passed"] for v in result["heads"].values()) and feature_gate["passed"]
    return result


def execute(args):
    started = time.perf_counter()
    entries, parity_traces = prepare(args)
    need(not args.output.exists(), "Existing output preserved; choose a fresh directory")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.parent / "ultralytics-settings"))
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    runtime = runtime_record(torch, cv2, ultralytics)
    sources = source_hashes()
    binding = prior_parity(args, runtime, sources)
    plan = {"schema": "r142-frozen-head-export-plan-v1", "mode": args.mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "model_sha256": WEIGHT_SHA,
        "expected_model_state_sha256": MODEL_STATE_SHA,
        "manifest_sha256": args.manifest_sha256, "protocol_sha256": args.protocol_sha256,
        "source_sha256": sources, "runtime": runtime, "required_prior_parity": binding,
        "requested_images": len(entries), "images": [{"id": r["id"], "file": r["image_file"], "sha256": r["image_sha256"]} for r in entries],
        "source_split": "train" if args.mode == "train" else "val", "labels_read": False,
        "detector_training": False, "optimizer_updates": 0, "input_shape": [1, 3, 736, 1280],
        "dtype": "float32", "unfused": True, "heads": list(HEADS), "score_strictly_greater_than": .25,
        "one2many_native_score_floor": .001, "one2many_native_nms_iou": .70,
        "postprocessing": "unchanged run_one2one_background_r94.native_stage and fixed_suppression",
        "support_pool": "valid original-clipped one2one native top300; no score cutoff or suppression",
        "parity": {"image": PARITY_IMAGE, "bounds": BOUNDS, "arrays_sha256": PARITY_ARRAYS_SHA,
                   "traces_sha256": PARITY_TRACES_SHA} if args.mode == "parity" else None}
    args.output.mkdir(parents=True)
    fresh_json(args.output / "plan.json", plan)
    calls, traces, images = [], [], {}
    model, before, hook, saved, archive = None, None, None, None, None
    model_loads, failure = 0, None
    try:
        wrapper = YOLO(str(args.weights))
        model_loads = 1
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().to("cpu").eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1
             and list(head.kpt_shape) == [2, 3], "Checkpoint head contract differs")
        need(all(v is not None for branch in (head.one2many, head.one2one) for v in branch.values()),
             "Checkpoint lacks either trained head")
        need(any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules()), "Expected unfused model")
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        before = state_hash(model)
        need(before == MODEL_STATE_SHA, "Loaded tensor state differs from the native R139 evaluation")
        if binding is not None:
            need(before == binding["model_state_sha256"], "Model state differs from the passed parity gate")
        hook = model.register_forward_pre_hook(lambda module, values: calls.append(list(values[0].shape)))
        letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
        if args.mode == "parity":
            saved = np.load(args.parity_arrays, allow_pickle=False)
            archive = ZipFile(args.output / "native-stage-arrays.npz", "x", compression=ZIP_DEFLATED)
        with (args.output / "progress.jsonl").open("x") as progress, torch.inference_mode():
            for entry in entries:
                image_started = time.perf_counter()
                raster = cv2.imread(str(checked(args.images / entry["image_file"], entry["image_sha256"])))
                need(raster is not None and raster.shape == (720, 1280, 3) and raster.dtype == np.uint8,
                     "Original raster contract differs")
                processed = letterbox(image=raster)
                tensor = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
                need(list(tensor.shape) == [1, 3, 736, 1280], "Input shape differs")
                input_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                head.end2end = False
                primary, raw = model(tensor)
                need(set(raw) == set(HEADS), "Shared model forward lacks either trained head")
                arrays, output, head_traces = {}, {}, {}
                for branch in HEADS:
                    head.end2end = branch == "one2one"
                    decoded = head._inference(raw[branch])
                    need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32
                         and bool(torch.isfinite(decoded).all()), "Decoded shape, dtype or finiteness differs")
                    if branch == "one2many":
                        need(torch.equal(primary, decoded), "Default native head decode differs")
                        stage = decoded.numpy().copy()
                        pool = torch.arange(19320, dtype=torch.long)
                    else:
                        stage_tensor = head.postprocess(decoded.permute(0, 2, 1))
                        _, _, top_ids = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                        pool = top_ids[0]
                        reconstructed = torch.cat([decoded[0, :4, pool].T, decoded[0, 4, pool, None],
                            torch.zeros((300, 1)), decoded[0, 5:, pool].T], dim=1)
                        need(tuple(stage_tensor.shape) == (1, 300, 12) and torch.equal(stage_tensor[0], reconstructed),
                             "Native primary top300 row/anchor reconstruction differs")
                        stage = stage_tensor.numpy().copy()
                        output.update(original_pool(stage, pool.tolist()))
                    rows, selected, low_count = native_stage(stage, branch)
                    native = mapped_records(rows.numpy())
                    ids = pool[selected].tolist()
                    final, suppression = fixed_suppression(native, branch)
                    output[branch] = {"native_predictions": native, "native_anchor_ids": ids,
                        "predictions": final, "final_anchor_ids": [ids[i] for i in suppression["retained_native_prediction_indices"]],
                        "suppression": suppression}
                    prefix = "candidate/" + branch + "/" + entry["id"]
                    arrays.update({prefix + "/decoded": decoded.numpy().copy(), prefix + "/stage_input": stage,
                        prefix + "/pool_anchor_ids": pool.numpy().copy(),
                        prefix + "/selected_anchor_ids": np.asarray(ids, dtype=np.int64),
                        prefix + "/preclip_rows": rows.numpy().copy()})
                    head_traces[branch] = {"full_decoded_sha256": hashlib.sha256(decoded.numpy().tobytes()).hexdigest(),
                        "native_outputs_above_025": len(native), "native_low_floor_outputs": low_count,
                        "final_outputs": len(final), "native_output_cap_reached": low_count == 300,
                        "native_anchor_ids": ids, "final_anchor_ids": output[branch]["final_anchor_ids"]}
                head.end2end = False
                images[entry["id"]] = output
                trace = {"image_id": entry["id"], "image_sha256": entry["image_sha256"],
                    "input_tensor_sha256": input_sha, "model_forward_number": len(calls),
                    "heads": head_traces, "elapsed_seconds": time.perf_counter() - image_started}
                traces.append(trace)
                progress.write(json.dumps(trace, sort_keys=True, allow_nan=False) + "\n"); progress.flush()
                print(json.dumps({"completed_images": len(traces), "requested_images": len(entries),
                                  "actual_forward_calls": len(calls), "image": entry["id"]}), flush=True)
                if saved is not None:
                    for key, array in arrays.items():
                        with archive.open(key + ".npy", "w") as stream:
                            np.lib.format.write_array(stream, array, allow_pickle=False)
                    parity = parity_check(arrays, output, saved, input_sha, parity_traces)
                    fresh_json(args.output / "parity.json", parity)
                    need(parity["passed"], "Fixed CPU/native parity failed; do not change tolerances")
        need(calls == [[1, 3, 736, 1280]] * len(entries), "Forward accounting differs")
        need(all(not module.training for module in model.modules())
             and all(not p.requires_grad and p.grad is None for p in model.parameters()), "Frozen inference state changed")
        need(state_hash(model) == before, "Model tensor state changed during inference")
        need(runtime_record(torch, cv2, ultralytics) == runtime, "Runtime changed during export")
        need(source_hashes() == sources, "Source changed during export")
    except BaseException as error:
        failure = error
    finally:
        if hook is not None: hook.remove()
        if saved is not None: saved.close()
        if archive is not None: archive.close()
        fresh_json(args.output / "traces.json", traces)
        fresh_json(args.output / "proposals.json.gz", {"schema": "r142-label-free-dual-head-proposals-v1",
            "mode": args.mode, "reference_labels_used": False, "images": images})
        after = state_hash(model) if model is not None and before is not None else None
        receipt = {"schema": "r142-frozen-head-export-receipt-v1",
            "status": "failed" if failure is not None else "parity_completed" if args.mode == "parity" else "complete",
            "mode": args.mode, "complete_TRAIN_export": args.mode == "train" and len(traces) == 143 and failure is None,
            "requested_images": len(entries), "completed_images": len(traces), "actual_forward_calls": len(calls),
            "model_loads": model_loads, "warmup_forwards": 0, "detector_backwards": 0, "optimizer_updates": 0,
            "labels_read": False, "model_state_before_sha256": before, "model_state_after_sha256": after,
            "model_state_unchanged": before is not None and before == after, "runtime": runtime,
            "elapsed_seconds": time.perf_counter() - started,
            "failure": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
            "output_sha256": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
        fresh_json(args.output / "receipt.json", receipt)
        print(json.dumps({"status": receipt["status"], "actual_forward_calls": len(calls),
                          "completed_images": len(traces), "model_state_unchanged": receipt["model_state_unchanged"]}), flush=True)
    if failure is not None:
        raise failure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("parity", "train"), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--parity-arrays", type=Path)
    p.add_argument("--parity-traces", type=Path)
    p.add_argument("--parity-receipt", type=Path)
    args = p.parse_args()
    need(args.threads > 0, "CPU thread count must be positive")
    execute(args)


if __name__ == "__main__":
    main()
