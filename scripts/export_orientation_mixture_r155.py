#!/usr/bin/env python3
"""Export both fixed R155 mixture arms and score a separately sealed reference.

Exports read no reference label contents and use exactly 30 forwards per arm.
Original source staging retains C30/910. Scoring explicitly uses the sealed
R154 C30/911 reference. All per-image outputs remain private.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import stat
import zipfile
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
REFERENCE_SCHEMA = "cassette-evaluation-reference-r154-v1"
REFERENCE_DIRECTORY = "evaluation-reference"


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


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def immutable(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.is_file() and not path.is_symlink() and path.read_bytes() == raw,
             "Existing reference evidence differs; preserve it before using a new directory")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def safe_member(name):
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name and str(path) == name


def reference_context(work, plan=None, configuration=None):
    if plan is None or configuration is None:
        import orientation_mixture_r155 as training
        plan = plan if plan is not None else training.verify_stage(work)
        configuration = configuration if configuration is not None else training.protocol()["evaluation"]["reference"]
    return plan, configuration


def validate_reference_payload(payload, plan, original_root, configuration):
    """Authenticate the separate annotation edition against unchanged C910.

    The exported model does not call this function. Reference preparation and
    saved-output scoring call it; no source image or model is opened here.
    """
    from evaluate_pose import parse_pose_labels
    need("manifest.json" in payload and "annotation-delta.json" in payload,
         "Evaluation reference manifest or delta is missing")
    need(hashlib.sha256(payload["manifest.json"]).hexdigest() == configuration["manifest_sha256"],
         "Evaluation reference manifest hash differs")
    manifest = json.loads(payload["manifest.json"])
    need(manifest["schema"] == REFERENCE_SCHEMA
         and manifest["reference_version"] == configuration["version"]
         and manifest["base_reference_version"] == "R144-C30-910"
         and manifest["base_role_manifest_sha256"] == ROLE_AUDIT_SHA,
         "Evaluation reference edition or base role identity differs")
    for key in ("photographs", "fronts", "known_endpoints", "complete_pairs"):
        need(manifest[key] == configuration[key], "Evaluation reference census differs: " + key)
    need((manifest["photographs"], manifest["fronts"], manifest["known_endpoints"], manifest["complete_pairs"])
         == (30, 911, 1659, 772), "R155 requires the separately sealed C30/911 reference")
    source_records = plan["heldout_records"]
    records = manifest["records"]
    need(len(source_records) == len(records) == 30
         and sum(row["front_count"] for row in source_records) == 910
         and [row["id"] for row in records] == [row["id"] for row in source_records]
         and len({row["id"] for row in records}) == 30,
         "Evaluation reference changed original source membership, order or C910 census")
    names = [row["label_relative_path"] for row in records]
    need(len(set(names)) == 30 and all(safe_member(name) and name.startswith("labels/") for name in names)
         and set(payload) == {"manifest.json", "annotation-delta.json", *names},
         "Evaluation reference member inventory differs")
    need(hashlib.sha256(payload["annotation-delta.json"]).hexdigest() == manifest["annotation_delta_sha256"],
         "Frozen annotation delta hash differs")
    delta = json.loads(payload["annotation-delta.json"])
    need(delta["schema"] == "reference-amendment-r154-delta-v1"
         and delta["status"] == "frozen-before-amended-scoring"
         and len(delta["operations"]) == 1 and delta["operations"][0]["operation"] == "append_front",
         "Evaluation reference lacks the one frozen append")
    operation = delta["operations"][0]
    changed, gold, endpoints, pairs = 0, {}, 0, 0
    for record, original in zip(records, source_records):
        for key in ("id", "image_sha256", "width", "height", "label_relative_path"):
            need(record[key] == original[key], "Evaluation reference source record differs: " + key)
        need(record["base_label_sha256"] == original["label_sha256"]
             and record["base_front_count"] == original["front_count"]
             and (record["width"], record["height"]) == (1280, 720),
             "Evaluation reference base annotation binding differs")
        source_path = Path(original_root) / original["label_relative_path"]
        need(source_path.resolve().is_relative_to(Path(original_root).resolve()), "Original label path escapes its root")
        source_raw = checked(source_path, original["label_sha256"]).read_bytes()
        raw = payload[record["label_relative_path"]]
        need(len(raw) == record["label_bytes"] and hashlib.sha256(raw).hexdigest() == record["label_sha256"],
             "Evaluation reference label hash or byte count differs")
        old = parse_pose_labels(source_raw.decode(), 1280, 720, "authenticated original label")
        new = parse_pose_labels(raw.decode(), 1280, 720, "sealed evaluation label")
        need(len(old) == original["front_count"] and len(new) == record["front_count"],
             "Evaluation reference per-image front count differs")
        if record["id"] == operation["image_id"]:
            changed += 1
            row = operation["append_row"]
            need(isinstance(row, str) and row == row.strip() and row and "\n" not in row and "\r" not in row,
                 "Frozen append must be exactly one normalized row")
            expected = source_raw + (b"" if source_raw.endswith(b"\n") else b"\n") + row.encode() + b"\n"
            need(raw == expected and new[:-1] == old and len(old) == operation["expected_original_fronts"] == 8
                 and operation["base_label_sha256"] == record["base_label_sha256"]
                 and operation["amended_label_sha256"] == record["label_sha256"]
                 and operation["label_relative_path"] == record["label_relative_path"]
                 and operation["image_sha256"] == record["image_sha256"],
                 "Evaluation reference is not the exact authorized eight-row-preserving append")
            need(new[-1]["keypoints"] == operation["keypoints_xyv_px"] == [[0, 0, 0], [0, 0, 0]]
                 and all(abs(a - b) <= 1e-5 for a, b in zip(new[-1]["bbox_xyxy"], operation["bbox_xyxy_px"])),
                 "Appended geometry or unavailable point slots differ from frozen adjudication")
        else:
            need(raw == source_raw and new == old, "An unauthorized evaluation label changed")
        known = sum(point[2] == 2 for front in new for point in front["keypoints"])
        complete = sum(all(point[2] == 2 for point in front["keypoints"]) for front in new)
        need(known == record["known_endpoints"] and complete == record["complete_pairs"],
             "Evaluation reference per-image corner census differs")
        endpoints += known
        pairs += complete
        gold[record["id"]] = new
    need(changed == 1 and sum(map(len, gold.values())) == 911 and endpoints == 1659 and pairs == 772,
         "Evaluation reference derived census or append count differs")
    return manifest, gold


def prepare_reference(work, capsule, plan=None, configuration=None):
    work = Path(work).resolve()
    need(not work.is_relative_to(ROOT.resolve()), "Evaluation labels must be staged outside the repository")
    plan, configuration = reference_context(work, plan, configuration)
    capsule = checked(capsule, configuration["archive_sha256"])
    if "archive_bytes" in configuration:
        need(capsule.stat().st_size == configuration["archive_bytes"], "Evaluation capsule byte count differs")
    with zipfile.ZipFile(capsule) as archive:
        entries = archive.infolist()
        need(len(entries) == configuration.get("members", 32) == 32 and len({entry.filename for entry in entries}) == 32
             and all(safe_member(entry.filename) and not entry.is_dir()
                     and not stat.S_ISLNK(entry.external_attr >> 16) for entry in entries),
             "Evaluation capsule has unsafe or unexpected members")
        payload = {entry.filename: archive.read(entry) for entry in entries}
    manifest, _ = validate_reference_payload(payload, plan, work / "heldout", configuration)
    destination = work / REFERENCE_DIRECTORY
    need(not destination.is_symlink() and destination.resolve().is_relative_to(work),
         "Private evaluation reference destination is unsafe")
    for name, raw in payload.items():
        path = destination / name
        need(path.resolve().is_relative_to(destination.resolve()), "Evaluation reference output escapes its destination")
        immutable(path, raw)
    receipt = {"schema": "orientation-mixture-r155-evaluation-reference-stage-v1",
        "reference_version": manifest["reference_version"], "archive_sha256": configuration["archive_sha256"],
        "manifest_sha256": configuration["manifest_sha256"], "annotation_delta_sha256": manifest["annotation_delta_sha256"],
        "base_reference_fronts": 910, "evaluation_reference_fronts": 911,
        "source_staging_sha256": sha(work / "staging.json"),
        "files_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in payload.items()}}
    immutable(destination / "receipt.json", encoded(receipt))
    verify_reference(work, plan, configuration)
    return receipt


def verify_reference(work, plan=None, configuration=None):
    """Return the canonical manifest and parsed gold after full byte verification."""
    work = Path(work).resolve()
    plan, configuration = reference_context(work, plan, configuration)
    folder = work / REFERENCE_DIRECTORY
    need(folder.is_dir() and not folder.is_symlink(), "Separate evaluation reference has not been staged")
    receipt_path = folder / "receipt.json"
    need(receipt_path.is_file() and not receipt_path.is_symlink(), "Evaluation reference receipt is absent or unsafe")
    receipt = json.loads(receipt_path.read_bytes())
    need(receipt["schema"] == "orientation-mixture-r155-evaluation-reference-stage-v1"
         and receipt["reference_version"] == configuration["version"]
         and receipt["archive_sha256"] == configuration["archive_sha256"]
         and receipt["manifest_sha256"] == configuration["manifest_sha256"]
         and receipt["source_staging_sha256"] == sha(work / "staging.json"),
         "Evaluation reference stage receipt differs")
    files = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    need(files == set(receipt["files_sha256"]) | {"receipt.json"}, "Staged evaluation reference member inventory differs")
    payload = {}
    for name, expected in receipt["files_sha256"].items():
        need(safe_member(name), "Unsafe evaluation reference receipt member")
        path = folder / name
        need(path.resolve().is_relative_to(folder.resolve()), "Evaluation reference member escapes its root")
        payload[name] = checked(path, expected).read_bytes()
    manifest, gold = validate_reference_payload(payload, plan, work / "heldout", configuration)
    need(receipt["annotation_delta_sha256"] == manifest["annotation_delta_sha256"]
         and receipt["base_reference_fronts"] == 910 and receipt["evaluation_reference_fronts"] == 911,
         "Evaluation reference stage census binding differs")
    return manifest, gold


def input_contract(args):
    import orientation_mixture_r155 as training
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
    import orientation_mixture_r155 as runner
    reference = runner.protocol()["evaluation"]["reference"]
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
        "training_receipt_sha256": sha(args.training_receipt), "model_sha256": sha(weights),
        "evaluation_reference_version": reference["version"],
        "evaluation_reference_manifest_sha256": reference["manifest_sha256"]}
    save(args.output / "plan.json", {"schema": "r155-head-export-plan-v1", **bindings,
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
        save(args.output / "proposals.json.gz", {"schema": "r155-heldout-proposals-v1", **bindings,
            "mode": "heldout", "role": args.role, "reference_labels_used": False, "images": frames})
        save(args.output / "receipt.json", {"schema": "r155-head-export-receipt-v1", **bindings,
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
    import orientation_mixture_r155 as t
    work = Path(work)
    plan = plan or t.verify_stage(work)
    training = training or t.verify_run(work, role)
    reference = t.protocol()["evaluation"]["reference"]
    folder = work / "exports" / role
    receipt = json.loads((folder / "receipt.json").read_bytes())
    expected = {"role_manifest_sha256": ROLE_AUDIT_SHA,
                "source_manifest_sha256": SOURCE_MANIFEST_SHA,
                "training_receipt_sha256": sha(work / "runs" / role / "receipt.json"),
                "model_sha256": training["artifacts"]["fit/weights/last.pt"],
                "evaluation_reference_version": reference["version"],
                "evaluation_reference_manifest_sha256": reference["manifest_sha256"]}
    need(receipt["schema"] == "r155-head-export-receipt-v1" and receipt["status"] == "complete"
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
    need(exported["schema"] == "r155-heldout-proposals-v1" and exported["role"] == role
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


def joint_comparison(before, after):
    fn, fp = after["fn"] - before["fn"], after["fp"] - before["fp"]
    return {"delta_misses": fn, "delta_total_extras": fp,
            "neither_count_increases": fn <= 0 and fp <= 0,
            "joint_improvement": fn <= 0 and fp <= 0 and (fn < 0 or fp < 0)}


def prospective_flags(groups):
    compared = {group: joint_comparison(groups[group]["one2one"]["controls"]["reference"]["metrics"],
                                       groups[group]["one2one"]["controls"]["candidate"]["metrics"])
                for group in ("all30", "dominant", "other29")}
    return {
        "primary": {"criterion": "Neither all-C30 primary misses nor total extras increases, and at least one decreases",
                    "met_on_reused_C30": compared["all30"]["joint_improvement"], **compared["all30"],
                    "automatic_model_promotion": False},
        "subgroup_preservation": {
            "criterion": "Other29 primary joint improvement and no increase in dominant-photo primary misses",
            "other29": compared["other29"], "dominant": compared["dominant"],
            "dominant_misses_not_increased": compared["dominant"]["delta_misses"] <= 0,
            "met": compared["other29"]["joint_improvement"] and compared["dominant"]["delta_misses"] <= 0,
            "separate_from_primary_gate": True, "automatic_model_promotion": False}}


def historical_saved_r150(configuration, reference, groups):
    path = ROOT / configuration["source_path"]
    need(path.resolve().is_relative_to(ROOT.resolve()), "Historical result path escapes the source repository")
    historical = json.loads(checked(path, configuration["source_sha256"]).read_bytes())
    need(historical["schema"] == "reference-amendment-r154-results-v1" and historical["status"] == "complete"
         and historical["fixed025"]["amended"]["reference_version"] == configuration["reference_version"]
         == reference["version"], "Saved R150 comparison uses another reference version")
    saved = historical["fixed025"]["amended"]["groups"]
    for head in HEADS:
        for role in ("reference", "candidate"):
            control = saved["all30"][head]["controls"][role]
            need(control["metrics"]["gold_count"] == reference["fronts"]
                 and control["metrics"]["visible_endpoints"] == reference["known_endpoints"]
                 and control["complete_corner_pairs"]["eligible"] == reference["complete_pairs"],
                 "Saved R150 reference denominator differs")
    names = {"saved_R150_zero": "reference", "saved_R150_full": "candidate"}
    comparisons = {}
    for name, saved_role in names.items():
        comparisons[name] = {"saved_role": saved_role,
            "controls": {group: {head: saved[group][head]["controls"][saved_role] for head in HEADS}
                         for group in ("all30", "dominant", "other29")},
            "new_primary_arms": {role: {
                group: joint_comparison(saved[group]["one2one"]["controls"][saved_role]["metrics"],
                                        groups[group]["one2one"]["controls"][role]["metrics"])
                for group in ("all30", "dominant", "other29")}
                for role in ("reference", "candidate")}}
    return {"source_path": configuration["source_path"], "source_sha256": configuration["source_sha256"],
            "reference_version": reference["version"], "comparators": comparisons,
            "candidate_other29_no_worse_than_saved_zero": comparisons["saved_R150_zero"]["new_primary_arms"]["candidate"]["other29"]["neither_count_increases"],
            "scope": "Authenticated saved-R150 aggregates replayed by R154 on this same 911-front reference. These are historical comparisons, not new paired arms, runtime parity or per-identity historical joins.",
            "automatic_model_promotion": False}


def score(work):
    """Score saved predictions under the explicitly sealed amended reference."""
    import orientation_mixture_r155 as training
    from analyze_holdout_return_r145 import compare
    from analyze_reference_amendment_r154 import version_summary
    from census_detector_holdout_r144 import _head, _snapshot
    work = Path(work).resolve()
    pair, plan, protocol = training.verify_pair(work), training.verify_stage(work), training.protocol()
    configuration = protocol["evaluation"]["reference"]
    manifest, gold = verify_reference(work, plan, configuration)
    dominant_sha = protocol["evaluation"]["dominant_image_sha256"]
    dominant = [row["id"] for row in plan["heldout_records"] if row["image_sha256"] == dominant_sha]
    need(len(dominant) == 1, "Predeclared dominant-photo identity differs")
    exports = {role: verify_export(work, role, plan) for role in training.ROLES}
    need(exports["reference"][0]["runtime"] == exports["candidate"][0]["runtime"], "Paired CPU inference runtimes differ")
    per_image = []
    for record in manifest["records"]:
        image = record["id"]
        item = {"image_id": image, "subgroup": "dominant" if image == dominant[0] else "other29",
                "fronts": len(gold[image]), "snapshots": {}, "changes": {}}
        for role in training.ROLES:
            item["snapshots"][role] = {}
            for head in HEADS:
                predictions, identities = _head(exports[role][1][image], head, 1280, 720)
                item["snapshots"][role][head] = _snapshot(image, gold[image], predictions,
                                                         [role + "/" + owner for owner in identities], 1280, 720)
        for head in HEADS:
            item["changes"][head] = compare(item["snapshots"]["reference"][head], item["snapshots"]["candidate"][head])
        per_image.append(item)
    groups = version_summary(per_image)
    flags = prospective_flags(groups)
    summaries = {role: {head: groups["all30"][head]["controls"][role] for head in HEADS} for role in training.ROLES}
    for role in training.ROLES:
        for head in HEADS:
            value = summaries[role][head]
            need(value["metrics"]["gold_count"] == configuration["fronts"]
                 and value["metrics"]["visible_endpoints"] == configuration["known_endpoints"]
                 and value["complete_corner_pairs"]["eligible"] == configuration["complete_pairs"],
                 "Scored amended-reference denominator differs")
    historical = historical_saved_r150(protocol["evaluation"]["historical_saved_r150"], configuration, groups)
    public = {"schema": "orientation-mixture-r155-evaluation-v1", "status": "complete",
        "source_sha256": training.source_hashes(), "protocol_sha256": sha(ROOT / training.PROTOCOL),
        "training_pair": pair, "export_receipts_sha256": {role: sha(work / "exports" / role / "receipt.json") for role in training.ROLES},
        "evaluation_reference": configuration, "evaluation_reference_stage_sha256": sha(work / REFERENCE_DIRECTORY / "receipt.json"),
        "source_staging_reference_fronts": 910, "photographs": 30, "fronts": 911,
        "roles": {"reference": "fresh_full_mixture", "candidate": "fresh_reduced_mixture"},
        "evaluation": "Reused developmental original-view C30 with the separately sealed R154 annotation edition; no independent-recording claim",
        "primary_head": "one2one", "controls": summaries, "groups": groups,
        "predeclared_subgroups": {name: {
            "photographs": groups[name]["one2one"]["photographs"], "fronts": groups[name]["one2one"]["fronts"],
            "arms": {role: {head: groups[name][head]["controls"][role] for head in HEADS} for role in training.ROLES}}
            for name in ("dominant", "other29")},
        "changes": {head: groups["all30"][head]["changes"] for head in HEADS},
        "endpoint_cohorts": {head: groups["all30"][head]["endpoint_cohorts"] for head in HEADS},
        "joint_improvement": flags["primary"], "prospective_subgroup_preservation": flags["subgroup_preservation"],
        "historical_saved_R150_comparisons": historical,
        "prediction_ownership_interpretation": "Compare gained/lost reference identities; anchor ownership is local to each model and head.",
        "corner_interpretation": "Availability and paired continuous errors are secondary; 5px and 10px bins remain descriptive.",
        "detector_forwards_per_completed_pair_export": 60, "new_detector_forwards_for_this_scoring": 0,
        "full_numeric_decoders_preserved": True, "threshold_or_per_image_angle_search": False,
        "no_DEV_scoring": True, "automatic_model_promotion": False}
    folder = work / "evaluation"
    folder.mkdir(exist_ok=True)
    outputs = {"results.json": public,
               "private-results.json.gz": {"schema": "orientation-mixture-r155-private-evaluation-v1", "public": public, "per_image": per_image}}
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
    parser.add_argument("command", choices=("prepare-reference", "verify-reference", "export", "verify-export", "score"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--role", choices=("reference", "candidate"), default="reference")
    parser.add_argument("--reference-capsule", type=Path)
    args = parser.parse_args()
    args.work = args.work.resolve()
    if args.command == "prepare-reference":
        need(args.reference_capsule is not None, "prepare-reference requires --reference-capsule")
        prepare_reference(args.work, args.reference_capsule)
    elif args.command == "verify-reference":
        verify_reference(args.work)
    elif args.command == "export":
        args.output = args.work / "exports" / args.role
        args.output.parent.mkdir(exist_ok=True)
        execute(args)
    elif args.command == "verify-export":
        verify_export(args.work, args.role)
    else:
        score(args.work)
    print(json.dumps({"command": args.command, "status": "complete"}), flush=True)


if __name__ == "__main__":
    main()
