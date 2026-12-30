#!/usr/bin/env python3
"""Execute the sealed R146 frozen-model views after retained-output parity.

Model bytes, images, dense arrays and source identities are private inputs and
outputs. This runner does not parse pose-label files, fit a policy, or select a
view from its recognition outcome. Existing files are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = "0cfddbd2ea6b75388875894ca74c28163521929c0fe773ed1a94d95f41ca74df"
STATE_SHA = "208fbbe4e6f4ff5ad954efaceb4586e7de207a188b446fca4554b973acf9ab91"
ROLE_SHA = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
ARCHIVE_SHA = "ed7e06f295f906d8af3936e9d9d039e1c35295643c63a1a4e0ead4589e6d8ea7"
CENSUS_SHA = "23a9860eaa5dcadad1967a95a0fac8e59a570b5e0aef613b6b6fdc9414cc8a69"
SOURCE_COMMIT = "6c516f8d670c0a94d3bbb103df895c6bdfe50e10"
HEADS = ("one2many", "one2one")
ANGLES = (-20, -10, 0, 10, 20)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path, value):
    data = encoded(value)
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    with path.open("xb") as stream:
        stream.write(data)
    path.chmod(0o600)


def checked(path, expected):
    need(path.is_file() and not path.is_symlink() and sha(path) == expected,
         "Authenticated file differs: " + path.name)
    return path


def source_contract(args):
    need(not args.output.exists(), "Existing execution evidence preserved; use a fresh output directory")
    need(not args.output.resolve().is_relative_to(ROOT), "Private execution outputs must remain outside Git")
    protocol = json.loads(checked(args.protocol, args.protocol_sha256).read_text())
    need(protocol["schema"] == "r146-frozen-orientation-sensitivity-protocol-v1", "Protocol schema differs")
    need(protocol["inputs"]["model_sha256"] == MODEL_SHA
         and protocol["inputs"]["loaded_FP32_state_sha256"] == STATE_SHA
         and protocol["inputs"]["roles_sha256"] == ROLE_SHA
         and protocol["inputs"]["native_diagnostic_sha256"] == ARCHIVE_SHA,
         "Declared source identities differ")
    need(protocol["views"]["canvas_clockwise_degrees"] == list(ANGLES)
         and protocol["views"]["canvas_width_height"] == [1472, 1472]
         and protocol["views"]["padding_RGB"] == [114, 114, 114]
         and protocol["views"]["resize"] is False
         and protocol["panel"]["photographs"] == 8,
         "Declared fixed panel or views differ")
    need(protocol["work_budget"] == {"C_transformed_forwards": 0, "DEV_forwards": 0,
         "helper_fits": 0, "model_promotion": False, "optimizer_updates": 0,
         "parity_forwards": 1, "planned_total_model_forwards": 49,
         "study_forwards": 48, "threshold_searches": 0}, "Work budget differs")
    need(protocol["parity_gate"]["coordinate_atol_px"] == .05
         and protocol["parity_gate"]["probability_atol"] == .0001,
         "Predeclared numerical parity bounds differ")
    inference = protocol["inference"]
    need(inference["device"] == "cpu" and inference["precision"] == "FP32"
         and inference["threads"] == 2 and inference["interop_threads"] == 1
         and inference["heads"] == list(HEADS)
         and inference["confidence_strictly_greater_than"] == .25
         and inference["primary_topk"] == inference["max_native_outputs"] == 300
         and inference["native_one2many_floor"] == .001
         and inference["native_one2many_nms_iou"] == .7
         and inference["one2many_postclip_prepass_iou"] == .7
         and inference["both_heads_postclip_suppression_iou_strictly_greater_than"] == .5,
         "Fixed inference settings differ")
    seal = json.loads(args.source_seal.read_text())
    need(seal["protocol_sha256"] == args.protocol_sha256, "Source seal belongs to another protocol")
    required = {"scripts/run_orientation_sensitivity_r146.py", "scripts/orientation_sensitivity_r146.py"}
    need(required <= set(seal["files_sha256"]), "Source seal omits a new executed implementation")
    for relative, expected in seal["files_sha256"].items():
        need(not PurePosixPath(relative).is_absolute() and ".." not in PurePosixPath(relative).parts,
             "Unsafe implementation path")
        checked(ROOT / relative, expected)
    checked(args.weights, MODEL_SHA)
    need(args.weights.stat().st_size == protocol["inputs"]["model_bytes"] == 106701518,
         "Checkpoint byte count differs")
    checked(args.roles, ROLE_SHA)
    checked(args.native_archive, ARCHIVE_SHA)
    with zipfile.ZipFile(args.native_archive) as archive:
        names = archive.namelist()
        need(len(names) == len(set(names)) and all(not PurePosixPath(n).is_absolute()
             and ".." not in PurePosixPath(n).parts and "\\" not in n for n in names),
             "Unsafe or duplicate diagnostic member")
        inventory = json.loads(archive.read("inventory.json"))
        need(len(inventory) == 89 and set(names) == set(inventory) | {"inventory.json"},
             "Native diagnostic inventory differs")
        for name, row in inventory.items():
            raw = archive.read(name)
            need(len(raw) == row["bytes"] and sha_bytes(raw) == row["sha256"], "Native member differs")
        source = json.loads(archive.read("source.json"))
        census_raw = archive.read("work/census.json.gz")
        need(sha_bytes(census_raw) == CENSUS_SHA, "Original census differs")
        census = json.loads(gzip.decompress(census_raw))
        old = json.loads(gzip.decompress(archive.read("work/heldout-export/proposals.json.gz")))
        old_traces = json.loads(archive.read("work/heldout-export/traces.json"))
        old_receipt = json.loads(archive.read("work/heldout-export/receipt.json"))
        need(archive.read("work/inputs/audit.json") == args.roles.read_bytes(), "Roles differ from archive")
    need(source["source_commit"] == SOURCE_COMMIT, "Original runtime source differs")
    for relative, expected in source["files_sha256"].items():
        checked(ROOT / relative, expected)
    roles = json.loads(args.roles.read_text())
    need(len(roles["split"]["detector_fit"]) == 113 and len(roles["split"]["heldout"]) == 30,
         "Original role sizes differ")
    counts = Counter(row["image"] for row in census["proposals"] if row["usefulness_label"] == 1)
    dominant = min(counts, key=lambda name: (-counts[name], name))
    parity_record = next(row for row in roles["records"] if row["id"] == dominant)
    need(parity_record["role"] == "heldout", "Parity photograph role differs")
    checked(args.parity_image, parity_record["image_sha256"])
    from orientation_sensitivity_r146 import panel_records
    panel, _ = panel_records(roles)
    need(len(panel) == 8 and len({row["id"] for row in panel}) == 8
         and all(row["role"] == "detector_fit" for row in panel), "Source-only panel differs")
    for row in panel:
        need(row["image_file"] == Path(row["image_file"]).name, "Unsafe image filename")
        checked(args.images / row["image_file"], row["image_sha256"])
    return protocol, seal, roles, panel, parity_record, old["images"][dominant], next(
        trace for trace in old_traces if trace["image_id"] == dominant), old_receipt


def runtime(old_receipt):
    import cv2
    import torch
    import ultralytics
    names = ("torch", "torchvision", "ultralytics", "numpy", "Pillow", "opencv-python-headless")
    versions = {name: importlib.metadata.version(name) for name in names}
    need(versions == {"torch": "2.14.1+cpu", "torchvision": "0.29.1+cpu", "ultralytics": "8.4.182",
         "numpy": "2.4.6", "Pillow": "13.0.0", "opencv-python-headless": "5.0.0.93"},
         "Prepared CPU runtime changed")
    native = old_receipt["runtime"]["native_files_sha256"]
    for relative, expected in native.items():
        checked(Path(ultralytics.__file__).parent / relative, expected)
    return {"python": platform.python_version(), "packages": versions,
        "device": "cpu", "cv2_version": cv2.__version__, "precision": "FP32", "unfused": True,
        "native_files_sha256": native, "torch_configuration": torch.__config__.show(),
        "recorded_runtime": old_receipt["runtime"],
        "parity_scope": "Retained numerical outputs and exact identities; full decoded hashes separately."}


def read_rgb(path, record):
    import cv2
    checked(path, record["image_sha256"])
    need(path.stat().st_size == record["image_bytes"], "Source image byte count differs")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    need(bgr is not None and bgr.shape == (720, 1280, 3) and str(bgr.dtype) == "uint8",
         "Source raster shape/type differs")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    typed = b"r144-decoded-rgb-v1\0" + (1280).to_bytes(4, "big") + (720).to_bytes(4, "big") + rgb.tobytes()
    need(sha_bytes(typed) == record["decoded_rgb_sha256"], "Decoded source pixels differ")
    return rgb


def tensor_for(rgb, original=False):
    import numpy as np
    import torch
    raster = np.pad(rgb, ((8, 8), (0, 0), (0, 0)), constant_values=114) if original else rgb
    tensor = torch.from_numpy(np.ascontiguousarray(raster.transpose(2, 0, 1))).float()[None] / 255
    need(list(tensor.shape) == ([1, 3, 736, 1280] if original else [1, 3, 1472, 1472]),
         "Fixed input tensor shape differs")
    return tensor


def map_rows_unclamped(rows, original):
    """Clip boxes for the existing suppression, retaining raw point coordinates."""
    import numpy as np
    values = np.asarray(rows, dtype=np.float32).copy()
    need(values.ndim == 2 and values.shape[1] == 12 and np.isfinite(values).all(), "Native rows differ")
    width, height = (1280, 720) if original else (1472, 1472)
    if original:
        values[:, [1, 3, 7, 10]] -= np.float32(8)
    values[:, [0, 2]] = np.clip(values[:, [0, 2]], 0, width)
    values[:, [1, 3]] = np.clip(values[:, [1, 3]], 0, height)
    return [{"class_id": int(row[5]), "bbox_xyxy": row[:4].tolist(), "confidence": float(row[4]),
             "keypoints": row[6:].reshape(2, 3).tolist()} for row in values]


def infer(model, tensor, raw_path, *, original, legacy_parity=False):
    import numpy as np
    import torch
    from run_current_heads_r75 import mapped_records
    from run_one2one_background_r94 import fixed_suppression, native_stage
    head = model.model[-1]
    head.end2end = False
    started = time.perf_counter()
    primary, raw = model(tensor)
    need(set(raw) == set(HEADS), "Native forward lacks both trained heads")
    mapper = mapped_records if legacy_parity else lambda rows: map_rows_unclamped(rows, original)
    candidates = 19320 if original else 44436
    frame, traces, dense = {}, {}, {}
    for branch in HEADS:
        head.end2end = branch == "one2one"
        decoded = head._inference(raw[branch])
        need(tuple(decoded.shape) == (1, 11, candidates) and decoded.dtype == torch.float32
             and bool(torch.isfinite(decoded).all()), "Native decode shape/type/values differ")
        dense[branch] = decoded.numpy().copy()
        if branch == "one2many":
            need(torch.equal(primary, decoded), "Native alternate decode changed within one forward")
            stage, pool = dense[branch], torch.arange(candidates, dtype=torch.long)
        else:
            native_top = head.postprocess(decoded.permute(0, 2, 1))
            _, _, indices = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
            pool = indices[0]
            reconstructed = torch.cat([decoded[0, :4, pool].T, decoded[0, 4, pool, None],
                                      torch.zeros((300, 1)), decoded[0, 5:, pool].T], dim=1)
            need(tuple(native_top.shape) == (1, 300, 12) and torch.equal(native_top[0], reconstructed),
                 "Native top300 anchor reconstruction differs")
            stage = native_top.numpy().copy()
            pool_records = mapper(stage[0])
            valid = [i for i, row in enumerate(pool_records) if row["bbox_xyxy"][2] > row["bbox_xyxy"][0]
                     and row["bbox_xyxy"][3] > row["bbox_xyxy"][1]]
            valid_set = set(valid)
            frame.update(primary_pool_predictions=[pool_records[i] for i in valid],
                         primary_pool_anchor_ids=[int(pool[i]) for i in valid],
                         primary_pool_invalid_anchor_ids=[int(pool[i]) for i in range(300) if i not in valid_set])
        rows, selected, low_count = native_stage(stage, branch)
        native = mapper(rows.numpy())
        anchors = pool[selected].tolist()
        final, suppression = fixed_suppression(native, branch)
        final_anchors = [anchors[i] for i in suppression["retained_native_prediction_indices"]]
        frame[branch] = {"native_predictions": native, "native_anchor_ids": anchors,
                         "predictions": final, "final_anchor_ids": final_anchors, "suppression": suppression}
        traces[branch] = {"decoded_sha256": sha_bytes(dense[branch].tobytes()),
                         "decoded_shape": list(decoded.shape), "native_low_floor_outputs": low_count,
                         "native_outputs_above_025": len(native), "final_outputs": len(final),
                         "native_anchor_ids": anchors, "final_anchor_ids": final_anchors}
    head.end2end = False
    with raw_path.open("xb") as stream:
        np.savez_compressed(stream, **dense)
    raw_path.chmod(0o600)
    return frame, {"input_tensor_sha256": sha_bytes(tensor.numpy().tobytes()), "input_shape": list(tensor.shape),
        "heads": traces, "dense_arrays_file": raw_path.name, "dense_arrays_sha256": sha(raw_path),
        "elapsed_seconds_including_decode_and_storage": time.perf_counter() - started}


def suppression_identity(value):
    prepass = value["postclip_070_prepass"]
    return {"retained": value["retained_native_prediction_indices"],
        "suppressed_050": [(row["native_prediction_index"], row["suppressor_native_prediction_index"])
                           for row in value["postclip_050_suppressed"]],
        "retained_070": prepass["retained_primary_prediction_ids"] if prepass else None,
        "suppressed_070": [(row["primary_prediction_id"], row["suppressor_primary_prediction_id"])
                           for row in prepass["suppressed_predictions"]] if prepass else None}


def numeric_records(current, previous):
    need(len(current) == len(previous), "Parity record counts differ")
    coordinate_error, probability_error = 0.0, 0.0
    for new, old in zip(current, previous):
        need(new["class_id"] == old["class_id"], "Parity class identity differs")
        a = new["bbox_xyxy"] + [point[j] for point in new["keypoints"] for j in (0, 1)]
        b = old["bbox_xyxy"] + [point[j] for point in old["keypoints"] for j in (0, 1)]
        coordinate_error = max(coordinate_error, *(abs(x-y) for x, y in zip(a, b)))
        a = [new["confidence"]] + [point[2] for point in new["keypoints"]]
        b = [old["confidence"]] + [point[2] for point in old["keypoints"]]
        probability_error = max(probability_error, *(abs(x-y) for x, y in zip(a, b)))
    return {"records": len(current), "coordinate_max_absolute_error_px": coordinate_error,
            "probability_max_absolute_error": probability_error,
            "passed": coordinate_error <= .05 and probability_error <= .0001}


def parity_check(frame, trace, old, old_trace):
    result = {"passed": False, "input_tensor_sha256_exact": trace["input_tensor_sha256"] == old_trace["input_tensor_sha256"],
        "coordinate_atol_px": .05, "probability_atol": .0001,
        "scope": "Retained primary top300 and accepted native/final outputs; dense hashes compared separately.",
        "heads": {}}
    need(result["input_tensor_sha256_exact"], "Original parity input tensor differs")
    need(frame["primary_pool_anchor_ids"] == old["primary_pool_anchor_ids"]
         and frame["primary_pool_invalid_anchor_ids"] == old["primary_pool_invalid_anchor_ids"],
         "Parity primary top300 order/validity differs")
    result["primary_pool"] = numeric_records(frame["primary_pool_predictions"], old["primary_pool_predictions"])
    for branch in HEADS:
        new, previous = frame[branch], old[branch]
        need(new["native_anchor_ids"] == previous["native_anchor_ids"]
             and new["final_anchor_ids"] == previous["final_anchor_ids"]
             and suppression_identity(new["suppression"]) == suppression_identity(previous["suppression"]),
             "Parity native/final/suppression identity differs")
        result["heads"][branch] = {"native": numeric_records(new["native_predictions"], previous["native_predictions"]),
            "final": numeric_records(new["predictions"], previous["predictions"]),
            "native_final_suppression_identities_exact": True,
            "full_decoded_sha256_exact": trace["heads"][branch]["decoded_sha256"] == old_trace["heads"][branch]["decoded_sha256"]}
    result["primary_pool_anchor_order_exact"] = True
    result["passed"] = result["primary_pool"]["passed"] and all(
        value[stage]["passed"] for value in result["heads"].values() for stage in ("native", "final"))
    return result


def execute(args):
    os.umask(0o077)
    contract = source_contract(args)
    protocol, seal, roles, panel, parity_record, old, old_trace, old_receipt = contract
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.parent / "inference-settings"))
    os.environ["YOLO_AUTOINSTALL"] = "False"
    import torch
    from ultralytics import YOLO
    from audit_score_assignment_r65 import state_hash
    from orientation_sensitivity_r146 import render_view
    from pose_checkpoint import check_loaded_pose_model
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    environment = runtime(old_receipt)
    args.output.mkdir(parents=True, mode=0o700)
    dense_dir = args.output / "dense"
    dense_dir.mkdir(mode=0o700)
    bindings = {"protocol_sha256": args.protocol_sha256, "source_seal_sha256": sha(args.source_seal),
        "model_sha256": MODEL_SHA, "role_manifest_sha256": ROLE_SHA, "native_diagnostic_sha256": ARCHIVE_SHA,
        "new_sources_sha256": seal["files_sha256"], "panel_sha256": sha_bytes(encoded(panel))}
    save(args.output / "plan.json", {"schema": "r146-frozen-view-plan-v1", **bindings,
        "runtime": environment, "panel": panel, "parity_image_id": parity_record["id"],
        "views": ["original", *[f"canvas_{angle}" for angle in ANGLES]], "planned_model_forwards": 49,
        "created_at_utc": datetime.now(timezone.utc).isoformat()})
    model, hook, before, parity = None, None, None, None
    model_loads, calls, traces, frames = 0, [], [], {}
    failure, study_forwards = None, 0
    started = time.perf_counter()
    try:
        model_loads += 1
        wrapper = YOLO(str(args.weights))
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().to("cpu").eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1
             and list(head.kpt_shape) == [2, 3], "Frozen architecture differs")
        need(any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules()), "Expected an unfused model")
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        before = state_hash(model)
        need(before == STATE_SHA, "Loaded FP32 state differs from the returned checkpoint")
        hook = model.register_forward_pre_hook(lambda module, values: calls.append(list(values[0].shape)))
        with torch.inference_mode(), (args.output / "progress.jsonl").open("x") as progress:
            rgb = read_rgb(args.parity_image, parity_record)
            frame, trace = infer(model, tensor_for(rgb, original=True), dense_dir / "parity.npz",
                                 original=True, legacy_parity=True)
            trace.update(image_id=parity_record["id"], view="parity_original", forward_number=len(calls))
            traces.append(trace)
            save(args.output / "parity-predictions.json.gz", frame)
            parity = parity_check(frame, trace, old, old_trace)
            save(args.output / "parity.json", parity)
            progress.write(json.dumps(trace, sort_keys=True, allow_nan=False) + "\n"); progress.flush()
            need(parity["passed"], "Required parity gate failed; transformed study stopped")
            print(json.dumps({"parity_passed": True, "model_forwards": len(calls)}), flush=True)
            for photo_number, record in enumerate(panel):
                rgb = read_rgb(args.images / record["image_file"], record)
                per_image = {}
                frames[record["id"]] = per_image
                for view_number, angle in enumerate((None, *ANGLES)):
                    original = angle is None
                    if original:
                        raster, affine, view = rgb, [[1., 0., 0.], [0., 1., 0.]], "original"
                    else:
                        raster, affine = render_view(rgb, angle)
                        view = f"canvas_{angle}"
                    frame, trace = infer(model, tensor_for(raster, original),
                        dense_dir / f"photo-{photo_number:02d}-view-{view_number:02d}.npz", original=original)
                    study_forwards += 1
                    frame.update(view=view, angle_clockwise_degrees=angle, source_to_view_affine=affine,
                        coordinate_system="original_pixels" if original else "canvas_pixels",
                        raw_keypoints_clamped=False, dense_arrays_file="dense/" + trace["dense_arrays_file"])
                    per_image[view] = frame
                    trace.update(image_id=record["id"], view=view, source_to_view_affine=affine,
                        forward_number=len(calls), study_forward_number=study_forwards)
                    traces.append(trace)
                    progress.write(json.dumps(trace, sort_keys=True, allow_nan=False) + "\n"); progress.flush()
                    print(json.dumps({"completed_study_forwards": study_forwards, "planned_study_forwards": 48}), flush=True)
        need(len(calls) == 49 and study_forwards == 48 and len(frames) == 8
             and all(len(row) == 6 for row in frames.values()), "Completed work differs from declaration")
        need(all(not module.training for module in model.modules())
             and all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()),
             "Frozen inference contract changed")
        need(state_hash(model) == before, "Parameter or buffer state changed during inference")
    except BaseException as error:
        failure = error
    finally:
        if hook is not None:
            hook.remove()
        after = state_hash(model) if model is not None and before is not None else None
        save(args.output / "traces.json", traces)
        save(args.output / "predictions.json.gz", {"schema": "r146-frozen-view-predictions-v1", **bindings,
            "model_state_sha256": before, "images": frames, "raw_keypoints_clamped": False,
            "study_label_files_parsed": 0, "reference_specific_angle_selection": False})
        inventory = {p.relative_to(args.output).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
                     for p in sorted(args.output.rglob("*")) if p.is_file()}
        save(args.output / "receipt.json", {"schema": "r146-frozen-view-receipt-v1", **bindings,
            "status": "complete" if failure is None else "failed-preserved",
            "failure": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
            "model_deserializations": model_loads, "actual_model_forwards": len(calls),
            "forward_input_shapes": calls, "study_forwards": study_forwards, "parity_passed": bool(parity and parity["passed"]),
            "optimizer_updates": 0, "helper_fits": 0, "threshold_searches": 0, "DEV_forwards": 0,
            "C_transformed_forwards": 0, "study_label_files_parsed": 0,
            "model_state_before_sha256": before, "model_state_after_sha256": after,
            "model_state_unchanged": before is not None and before == after,
            "runtime": environment, "elapsed_seconds": time.perf_counter() - started,
            "output_inventory": inventory})
    if failure is not None:
        raise failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "source-seal", "weights", "roles", "native-archive", "images", "parity-image", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
