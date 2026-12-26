#!/usr/bin/env python3
"""Export frozen R127 one-to-one proposals on TRAIN, or check one DEV input.

The detector receives no labels, training calls or optimizer updates. Every run
requires a new output directory. A bounded run is explicitly a partial smoke
export and cannot be mistaken for the complete 142-image TRAIN export.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

sys.dont_write_bytecode = True

import numpy as np

from analyze_weak_size_r129 import primary
from audit_score_assignment_r65 import NATIVE_FILES, state_hash
from pose_checkpoint import check_loaded_pose_model
from run_current_heads_r75 import EXTRA_NATIVE


ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA = "d229d6fc8fca7e2686d7783132e46481f300628087a67230b171d5592e81ed01"
STAGING_SHA = "cf426fddc85e7f37763602f60b04f08beeda69efa39663cb4fd89ccb129547d5"
PROTOCOL_SHA = "a491b140f66695fde45aa6e82557b1a6b0a8338f0d3781aaabdc7b51e1ff1033"
PARITY_ARRAYS_SHA = "a5794523bb2d4b34314b2c5bd2f2b236a0f9c1702fee39c2a7e68872f322cf0d"
PARITY_TRACES_SHA = "ea1d519c5af3572c5ec6171eecfc11d4fefea76efc2a424f2743626f6a34c41c"
PARITY_IMAGE = "new_000007"
BOUNDS = {"decoded_coordinate_atol_px": 0.05, "decoded_probability_atol": 1e-4}
COORDINATE_ROWS = [0, 1, 2, 3, 5, 6, 8, 9]
PROBABILITY_ROWS = [4, 7, 10]


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def checked(path, expected):
    need(path.is_file() and sha(path) == expected, "Input identity differs: " + path.name)
    return path


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def fresh_json(path, value):
    data = encoded(value)
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    with path.open("xb") as stream:
        stream.write(data)


def source_hashes():
    """Record the actual repository import closure, without executing a scan."""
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
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "numpy", "Pillow",
                 "opencv-python", "opencv-python-headless", "psutil"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    need(packages["torch"].split("+")[0] == "2.14.1", "Expected declared Torch 2.14.1 runtime")
    need(packages["torchvision"].split("+")[0] == "0.29.1", "Expected declared TorchVision 0.29.1 runtime")
    need(ultralytics.__version__ == "8.4.182", "Expected native Ultralytics 8.4.182")
    need("5.0.0.93" in (packages["opencv-python"], packages["opencv-python-headless"]),
         "Expected declared OpenCV 5.0.0.93 provider")
    native = {**NATIVE_FILES, **EXTRA_NATIVE}
    package_root = Path(ultralytics.__file__).parent
    for relative, expected in native.items():
        checked(package_root / relative, expected)
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "packages": packages, "device": "cpu",
            "torch_cuda_build": torch.version.cuda, "cv2_version": cv2.__version__,
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "native_files_sha256": native,
            "historical_GPU_runtime_reproduced": False}


def prepare(args):
    checked(ROOT / "docs/thesis/evidence/proposal-verifier-r133/protocol.json", PROTOCOL_SHA)
    checked(args.weights, WEIGHT_SHA)
    staging = json.loads(checked(args.staging, STAGING_SHA).read_text())
    all_entries = staging["roles"]["candidate"]
    train = sorted((r for r in all_entries if r["split"] == "train"), key=lambda r: r["id"])
    val = sorted((r for r in all_entries if r["split"] == "val"), key=lambda r: r["id"])
    need(len(train) == 142 and len(val) == 20, "Frozen source membership differs")
    need(len({r["id"] for r in all_entries}) == 162, "Repeated image identity in staging")
    if args.mode == "parity":
        need(args.limit is None, "Parity mode is exactly one fixed photograph")
        need(args.parity_arrays is not None and args.parity_traces is not None,
             "Parity requires both saved arrays and input traces")
        checked(args.parity_arrays, PARITY_ARRAYS_SHA)
        traces = json.loads(checked(args.parity_traces, PARITY_TRACES_SHA).read_text())
        trace = next(t for t in traces if t["role"] == "candidate" and t["head"] == "one2one"
                     and t["image_id"] == PARITY_IMAGE)
        entries = [r for r in val if r["id"] == PARITY_IMAGE]
        need(len(entries) == 1, "Fixed parity input is absent")
    else:
        need(args.parity_arrays is None and args.parity_traces is None,
             "TRAIN export does not consume DEV predictions")
        need(args.limit is None or 1 <= args.limit <= 142, "TRAIN smoke limit must be between 1 and 142")
        entries, trace = train[:args.limit] if args.limit else train, None
    for entry in entries:
        filename = Path(entry["image"]).name
        need(Path(filename).stem == entry["id"] and Path(filename).suffix.lower() in (".png", ".jpg", ".jpeg"),
             "Unexpected source image filename")
        checked(args.images / filename, entry["image_sha256"])
    return entries, trace


def parity_check(current, saved, image, input_sha, trace):
    prefix = "candidate/one2one/" + image
    a, b = current[prefix + "/decoded"], saved[prefix + "/decoded"]
    need(b.shape == (1, 11, 19320) and b.dtype == np.float32 and np.isfinite(b).all(),
         "Saved decoded contract differs")
    need(hashlib.sha256(b.tobytes()).hexdigest() == trace["full_decoded_sha256"],
         "Saved decoded trace identity differs")
    coordinate_error = float(np.abs(a[:, COORDINATE_ROWS] - b[:, COORDINATE_ROWS]).max())
    probability_error = float(np.abs(a[:, PROBABILITY_ROWS] - b[:, PROBABILITY_ROWS]).max())
    pa, pb = current[prefix + "/pool_anchor_ids"], saved[prefix + "/pool_anchor_ids"]
    floors = {}
    for name, floor in (("baseline", .25), ("lower", .10)):
        ca, cb = primary(current, image, floor), primary(saved, image, floor)
        floors[name] = {"all_anchor_admission_mask_exact": bool(np.array_equal(a[:, 4] > floor, b[:, 4] > floor)),
                        "native_anchor_order_exact": ca["native_anchor_ids"] == cb["native_anchor_ids"],
                        "final_anchor_order_exact": ca["final_anchor_ids"] == cb["final_anchor_ids"]}
    result = {"image": image, "bounds": BOUNDS,
              "input_tensor_hash_exact": input_sha == trace["input_tensor_sha256"],
              "coordinate_max_absolute_error_px": coordinate_error,
              "probability_max_absolute_error": probability_error,
              "decoded_bit_exact": bool(np.array_equal(a, b)),
              "top300_common_count": len(set(pa.tolist()) & set(pb.tolist())),
              "top300_order_exact": bool(np.array_equal(pa, pb)), "floors": floors,
              "recognition_labels_used": False, "recognition_gain_measured": False}
    result["passed"] = (result["input_tensor_hash_exact"]
                        and coordinate_error <= BOUNDS["decoded_coordinate_atol_px"]
                        and probability_error <= BOUNDS["decoded_probability_atol"]
                        and all(all(v.values()) for v in floors.values()))
    return result


def prior_parity(args, runtime, sources):
    """A complete TRAIN export requires the unchanged one-image numeric gate."""
    if args.mode == "parity":
        need(args.parity_receipt is None, "Parity mode does not consume a prior parity receipt")
        return None
    need(args.parity_receipt is not None, "Run fixed one-image parity first and supply --parity-receipt")
    receipt = json.loads(args.parity_receipt.read_text())
    need(receipt["status"] == "parity_completed" and receipt["mode"] == "parity"
         and receipt["actual_forward_calls"] == receipt["completed_images"] == 1
         and receipt["model_state_unchanged"] and receipt["failure"] is None,
         "Prior parity execution did not pass")
    folder = args.parity_receipt.parent
    for filename in ("plan.json", "parity.json"):
        checked(folder / filename, receipt["output_sha256"][filename])
    plan = json.loads((folder / "plan.json").read_text())
    parity = json.loads((folder / "parity.json").read_text())
    need(plan["mode"] == "parity" and plan["requested_images"] == 1
         and plan["images"][0]["id"] == PARITY_IMAGE and plan["model_sha256"] == WEIGHT_SHA
         and plan["staging_sha256"] == STAGING_SHA and plan["protocol_sha256"] == PROTOCOL_SHA
         and plan["source_sha256"] == sources
         and plan["runtime"] == runtime and receipt["runtime"] == runtime,
         "Prior parity source, checkpoint, input or runtime differs")
    need(parity["passed"] and parity["image"] == PARITY_IMAGE and parity["bounds"] == BOUNDS
         and parity["input_tensor_hash_exact"]
         and parity["coordinate_max_absolute_error_px"] <= BOUNDS["decoded_coordinate_atol_px"]
         and parity["probability_max_absolute_error"] <= BOUNDS["decoded_probability_atol"]
         and all(all(value.values()) for value in parity["floors"].values()),
         "Prior numerical parity bounds or admission decisions differ")
    return {"receipt_sha256": sha(args.parity_receipt), "parity_sha256": sha(folder / "parity.json"),
            "model_state_sha256": receipt["model_state_before_sha256"]}


def execute(args):
    started = time.perf_counter()
    entries, parity_trace = prepare(args)
    need(not args.output.exists(), "Existing output preserved; choose a new directory")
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
    parity_binding = prior_parity(args, runtime, sources)
    complete_train = args.mode == "train" and len(entries) == 142
    plan = {"schema": "r133-frozen-proposal-export-plan-v1", "mode": args.mode,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_sha256": WEIGHT_SHA, "staging_sha256": STAGING_SHA, "protocol_sha256": PROTOCOL_SHA,
            "source_sha256": sources, "runtime": runtime,
            "required_prior_parity": parity_binding,
            "requested_images": len(entries), "full_TRAIN_cohort_images": 142,
            "complete_TRAIN_export_requested": complete_train,
            "images": [{"id": r["id"], "file": Path(r["image"]).name, "sha256": r["image_sha256"]} for r in entries],
            "source_split": "train" if args.mode == "train" else "val",
            "labels_read": False, "detector_training": False, "optimizer_updates": 0,
            "input_shape": [1, 3, 736, 1280], "dtype": "float32", "unfused": True,
            "head": "one2one", "native_topk": 300, "score_floors": {"baseline": .25, "lower": .10},
            "postprocessing": "unchanged analyze_weak_size_r129.primary",
            "parity": {"image": PARITY_IMAGE, "bounds": BOUNDS,
                       "arrays_sha256": PARITY_ARRAYS_SHA, "traces_sha256": PARITY_TRACES_SHA}
                       if args.mode == "parity" else None}
    args.output.mkdir(parents=True)
    fresh_json(args.output / "plan.json", plan)
    calls, traces, per_condition = [], [], {"baseline": {"images": {}}, "lower": {"images": {}}}
    model, before, handle, saved = None, None, None, None
    model_loads = 0
    failure = None
    parity = None
    try:
        wrapper = YOLO(str(args.weights))
        model_loads = 1
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().to("cpu").eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1
             and list(head.kpt_shape) == [2, 3], "Checkpoint head contract differs")
        need(all(value is not None for branch in (head.one2many, head.one2one) for value in branch.values()),
             "Checkpoint lacks one of its trained heads")
        need(any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules()),
             "Expected unfused model with BatchNorm modules")
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        before = state_hash(model)
        if parity_binding is not None:
            need(before == parity_binding["model_state_sha256"], "Loaded model state differs from passed parity")
        handle = model.register_forward_pre_hook(lambda module, values: calls.append(list(values[0].shape)))
        letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
        if args.mode == "parity":
            saved = np.load(args.parity_arrays, allow_pickle=False)
        with ZipFile(args.output / "native-stage-arrays.npz", "x", compression=ZIP_DEFLATED) as archive, \
                (args.output / "progress.jsonl").open("x") as progress, torch.inference_mode():
            for entry in entries:
                image_started = time.perf_counter()
                image_path = checked(args.images / Path(entry["image"]).name, entry["image_sha256"])
                raster = cv2.imread(str(image_path))
                need(raster is not None and raster.shape == (720, 1280, 3) and raster.dtype == np.uint8,
                     "Original raster contract differs: " + entry["id"])
                processed = letterbox(image=raster)
                tensor = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
                need(list(tensor.shape) == [1, 3, 736, 1280], "Native input shape differs")
                input_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                head.end2end = False
                _, raw = model(tensor)
                need(set(raw) == {"one2many", "one2one"}, "Full forward lacks the native raw heads")
                head.end2end = True
                decoded = head._inference(raw["one2one"])
                need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32
                     and bool(torch.isfinite(decoded).all()), "Decoded tensor contract differs")
                stage = head.postprocess(decoded.permute(0, 2, 1))
                _, _, top_ids = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                pool = top_ids[0]
                reconstructed = torch.cat([decoded[0, :4, pool].T, decoded[0, 4, pool, None],
                                           torch.zeros((300, 1)), decoded[0, 5:, pool].T], dim=1)
                need(tuple(stage.shape) == (1, 300, 12) and torch.equal(stage[0], reconstructed),
                     "Native top-300 row/anchor reconstruction differs")
                head.end2end = False
                prefix = "candidate/one2one/" + entry["id"]
                arrays = {prefix + "/decoded": decoded.numpy().copy(),
                          prefix + "/stage_input": stage.numpy().copy(),
                          prefix + "/pool_anchor_ids": pool.numpy().copy()}
                for key, array in arrays.items():
                    with archive.open(key + ".npy", "w") as stream:
                        np.lib.format.write_array(stream, array, allow_pickle=False)
                for name, floor in (("baseline", .25), ("lower", .10)):
                    per_condition[name]["images"][entry["id"]] = primary(arrays, entry["id"], floor)
                trace = {"image_id": entry["id"], "image_sha256": entry["image_sha256"],
                         "input_tensor_sha256": input_sha,
                         "full_decoded_sha256": hashlib.sha256(arrays[prefix + "/decoded"].tobytes()).hexdigest(),
                         "array_prefix": prefix, "model_forward_number": len(calls),
                         "elapsed_seconds": time.perf_counter() - image_started}
                traces.append(trace)
                progress.write(json.dumps(trace, sort_keys=True, allow_nan=False) + "\n")
                progress.flush()
                print(json.dumps({"completed_images": len(traces), "requested_images": len(entries),
                                  "actual_forward_calls": len(calls), "image": entry["id"]}), flush=True)
                if saved is not None:
                    parity = parity_check(arrays, saved, entry["id"], input_sha, parity_trace)
                    fresh_json(args.output / "parity.json", parity)
                    need(parity["passed"], "Fixed CPU/GPU numerical contract failed; no tolerance change is made")
        need(calls == [[1, 3, 736, 1280]] * len(entries), "Actual model-forward accounting differs")
        need(all(not module.training for module in model.modules())
             and all(not p.requires_grad and p.grad is None for p in model.parameters()),
             "Frozen inference state changed")
        need(state_hash(model) == before, "Model tensor state changed during inference")
        need(runtime_record(torch, cv2, ultralytics) == runtime, "Runtime settings changed during export")
        need(source_hashes() == sources, "Repository source changed during export")
    except BaseException as error:
        failure = error
    finally:
        if handle is not None:
            handle.remove()
        if saved is not None:
            saved.close()
        fresh_json(args.output / "traces.json", traces)
        fresh_json(args.output / "proposals.json.gz", {"schema": "r133-label-free-proposals-v1",
                   "mode": args.mode, "reference_labels_used": False, **per_condition})
        after = state_hash(model) if model is not None and before is not None else None
        status = ("failed" if failure is not None else "parity_completed" if args.mode == "parity"
                  else "complete" if complete_train else "partial_smoke_completed")
        receipt = {"schema": "r133-frozen-proposal-export-receipt-v1", "status": status,
                   "mode": args.mode, "complete_TRAIN_export": complete_train and failure is None,
                   "requested_images": len(entries), "completed_images": len(traces),
                   "actual_forward_calls": len(calls), "model_loads": model_loads,
                   "warmup_forwards": 0, "detector_backwards": 0, "optimizer_updates": 0,
                   "labels_read": False, "model_state_before_sha256": before,
                   "model_state_after_sha256": after, "model_state_unchanged": before is not None and before == after,
                   "runtime": runtime, "elapsed_seconds": time.perf_counter() - started,
                   "failure": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
                   "output_sha256": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
        fresh_json(args.output / "receipt.json", receipt)
        print(json.dumps({"status": status, "actual_forward_calls": len(calls),
                          "completed_images": len(traces), "model_state_unchanged": receipt["model_state_unchanged"]}), flush=True)
    if failure is not None:
        raise failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "parity"), default="train")
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Directory of exact source images for the selected split")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory; existing work is never replaced")
    parser.add_argument("--limit", type=int, help="TRAIN smoke only; fewer than142images is explicitly partial")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--parity-arrays", type=Path)
    parser.add_argument("--parity-traces", type=Path)
    parser.add_argument("--parity-receipt", type=Path,
                        help="Passed receipt from this exact exporter/runtime; required for TRAIN")
    args = parser.parse_args()
    need(args.threads > 0, "CPU thread count must be positive")
    execute(args)


if __name__ == "__main__":
    main()
