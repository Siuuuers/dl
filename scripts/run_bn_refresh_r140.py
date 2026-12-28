#!/usr/bin/env python3
"""Execute one TRAIN-only BN refresh and the fixed R127 development comparison.

The procedure is fixed before execution. Existing outputs are never overwritten.
This runner does not train weights, tune thresholds, or change the R139 recipe.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from analyze_training_label_return_r114 import changes, evaluate
from analyze_weak_size_r129 import load_gold, primary
from audit_score_assignment_r65 import state_hash
from export_proposals_r133 import (
    BOUNDS, PARITY_ARRAYS_SHA, PARITY_TRACES_SHA, STAGING_SHA, WEIGHT_SHA,
    checked, need, parity_check, runtime_record, sha,
)
from pose_checkpoint import check_loaded_pose_model
from refresh_bn_r140 import refresh_r133_train


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/thesis/evidence/normalization-refresh-r140/protocol.json"


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    with path.open("xb") as stream:
        stream.write(data)


def sources():
    pending, found = {Path(__file__).name}, {}
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = ROOT / "scripts" / name
        found[name] = sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([x.name for x in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                candidate = module.split(".")[0] + ".py"
                if (ROOT / "scripts" / candidate).is_file():
                    pending.add(candidate)
    return {"scripts/" + name: value for name, value in sorted(found.items())}


def statistics(model):
    return {name: value.detach().cpu().numpy().copy()
            for name, value in model.state_dict().items()
            if name.endswith((".running_mean", ".running_var"))}


def export_dev(model, entries, image_root, output, role, saved, traces):
    import cv2
    import torch
    from ultralytics.data.augment import LetterBox

    head = model.model[-1]
    letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
    rows, replay, input_traces = {}, [], []
    before = state_hash(model)
    with ZipFile(output / (role + "-arrays.npz"), "x", compression=ZIP_DEFLATED) as archive, torch.inference_mode():
        for entry in entries:
            started = time.perf_counter()
            image_path = checked(image_root / Path(entry["image"]).name, entry["image_sha256"])
            raster = cv2.imread(str(image_path))
            need(raster is not None and raster.shape == (720, 1280, 3) and raster.dtype == np.uint8,
                 "Original image contract differs")
            value = letterbox(image=raster)
            tensor = torch.from_numpy(np.ascontiguousarray(value[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
            need(list(tensor.shape) == [1, 3, 736, 1280], "Input shape differs")
            input_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
            trace = next(t for t in traces if t["role"] == "candidate" and t["head"] == "one2one"
                         and t["image_id"] == entry["id"])
            need(input_sha == trace["input_tensor_sha256"], "Input differs from authenticated R127")
            head.end2end = False
            _, raw = model(tensor)
            need(set(raw) == {"one2many", "one2one"}, "Both raw heads required")
            head.end2end = True
            decoded = head._inference(raw["one2one"])
            stage = head.postprocess(decoded.permute(0, 2, 1))
            _, _, top_ids = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
            head.end2end = False
            prefix = "candidate/one2one/" + entry["id"]
            arrays = {prefix + "/decoded": decoded.numpy().copy(),
                      prefix + "/stage_input": stage.numpy().copy(),
                      prefix + "/pool_anchor_ids": top_ids[0].numpy().copy()}
            for key, array in arrays.items():
                with archive.open(key + ".npy", "w") as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)
            rows[entry["id"]] = primary(arrays, entry["id"], .25)
            if role == "baseline":
                result = parity_check(arrays, saved, entry["id"], input_sha, trace)
                replay.append(result)
                need(result["passed"], "Fixed baseline numerical parity failed: " + entry["id"])
            input_traces.append({"image": entry["id"], "input_tensor_sha256": input_sha,
                                 "decoded_sha256": hashlib.sha256(arrays[prefix + "/decoded"].tobytes()).hexdigest(),
                                 "elapsed_seconds": time.perf_counter() - started})
            print(json.dumps({"phase": role, "completed": len(rows), "total": 20, "image": entry["id"]}), flush=True)
    need(before == state_hash(model), "Inference changed persistent model state")
    write(output / (role + "-predictions.json.gz"), rows)
    write(output / (role + "-traces.json"), input_traces)
    if replay:
        write(output / "baseline-parity.json", {"passed": all(r["passed"] for r in replay), "images": replay})
    return rows


def endpoint_comparison(before, after):
    def available(details):
        return {c["reference_id"] + "/K" + str(p["slot"]): p["error_px"]
                for c in details["cases"] for p in c["known_corner_outcomes"] if p["available"]}
    old, new = available(before), available(after)
    shared = sorted(old.keys() & new.keys())
    rows = [{"endpoint_id": k, "baseline_error_px": old[k], "candidate_error_px": new[k],
             "difference_px": new[k] - old[k]} for k in shared]
    def describe(values):
        array = np.asarray(values, dtype=np.float64)
        return {"count": len(array), "median_px": float(np.median(array)) if len(array) else None,
                "mean_px": float(np.mean(array)) if len(array) else None,
                "p95_px": float(np.percentile(array, 95)) if len(array) else None}
    return {"baseline_available": len(old), "candidate_available": len(new), "common_available": len(shared),
            "availability_gained": sorted(new.keys() - old.keys()), "availability_lost": sorted(old.keys() - new.keys()),
            "baseline_common": describe([old[k] for k in shared]),
            "candidate_common": describe([new[k] for k in shared]), "rows": rows}


def run(args):
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    started = time.perf_counter()
    need(not args.output.exists(), "Preserve existing execution; choose a new output directory")
    checked(args.weights, WEIGHT_SHA)
    staging = json.loads(checked(args.evidence / "staging.json", STAGING_SHA).read_text())
    checked(args.evidence / "evaluation/native-stage-arrays.npz", PARITY_ARRAYS_SHA)
    traces = json.loads(checked(args.evidence / "evaluation/traces.json", PARITY_TRACES_SHA).read_text())
    protocol = json.loads(PROTOCOL.read_text())
    need(protocol["checkpoint_sha256"] == WEIGHT_SHA and protocol["variant_count"] == 1,
         "Frozen protocol identity differs")
    train = sorted((r for r in staging["roles"]["candidate"] if r["split"] == "train"), key=lambda r: r["id"])
    dev = sorted((r for r in staging["roles"]["candidate"] if r["split"] == "val"), key=lambda r: r["id"])
    need(len(train) == 142 and len(dev) == 20, "Cohort membership differs")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    runtime = runtime_record(torch, cv2, ultralytics)
    source = sources()
    plan = {"schema": "r140-bn-refresh-execution-plan-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": sha(PROTOCOL), "protocol": protocol, "source_sha256": source,
            "parent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "runtime": runtime, "input_staging_sha256": STAGING_SHA,
            "train": [{"id": r["id"], "image_sha256": r["image_sha256"]} for r in train],
            "dev": [{"id": r["id"], "image_sha256": r["image_sha256"]} for r in dev]}
    args.output.mkdir(parents=True)
    write(args.output / "plan.json", plan)
    calls, phase = [], ["baseline"]
    model, handle, failure = None, None, None
    try:
        wrapper = YOLO(str(args.weights))
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().cpu().eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1
             and list(head.kpt_shape) == [2, 3], "Native head contract differs")
        need(sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) == 126, "BN inventory differs")
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        initial = state_hash(model)
        handle = model.register_forward_pre_hook(lambda module, values: calls.append({"phase": phase[0], "shape": list(values[0].shape)}))
        with np.load(args.evidence / "evaluation/native-stage-arrays.npz", allow_pickle=False) as saved:
            baseline = export_dev(model, dev, args.images / "val", args.output, "baseline", saved, traces)
        np.savez_compressed(args.output / "original-bn-statistics.npz", **statistics(model))
        phase[0] = "calibration"
        calibration = refresh_r133_train(model, args.images / "train", args.evidence / "staging.json")
        write(args.output / "calibration.json.gz", calibration)
        np.savez_compressed(args.output / "candidate-bn-statistics.npz", **statistics(model))
        sealed_state = state_hash(model)
        seal = {"schema": "r140-bn-candidate-seal-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "plan_sha256": sha(args.output / "plan.json"), "source_sha256": source,
                "original_state_sha256": initial, "candidate_state_sha256": sealed_state,
                "statistics_sha256": sha(args.output / "candidate-bn-statistics.npz"),
                "calibration_sha256": sha(args.output / "calibration.json.gz"),
                "candidate_dev_forwards_so_far": 0, "reference_labels_read_by_runner": False}
        write(args.output / "candidate-seal.json", seal)
        print(json.dumps({"candidate_sealed": True, "candidate_state_sha256": sealed_state}), flush=True)
        need(all(not m.training for m in model.modules()) and all(not p.requires_grad and p.grad is None for p in model.parameters()),
             "Candidate is not frozen EVAL")
        phase[0] = "candidate"
        candidate = export_dev(model, dev, args.images / "val", args.output, "candidate", None, traces)
        need(state_hash(model) == sealed_state, "Candidate inference changed its sealed state")
        # Reference contents are first read only after the fixed candidate is sealed and exported.
        gold = load_gold(args.evidence, [r["id"] for r in dev])
        summaries, details = {}, {}
        for role, records in (("baseline", baseline), ("candidate", candidate)):
            summaries[role], details[role] = evaluate(
                gold, {k: v["predictions"] for k, v in records.items()},
                {k: v["final_anchor_ids"] for k, v in records.items()})
        archived_summary = json.loads(checked(
            args.evidence / "evaluation/summary.json",
            protocol["qualification"]["archived_summary_sha256"]).read_text())
        archived_details = json.loads(gzip.decompress(checked(
            args.evidence / "evaluation/details.json.gz",
            protocol["qualification"]["archived_details_sha256"]).read_bytes()))
        prior_summary = archived_summary["measurement"]["references"]["r116"]["candidate"]["one2one"]
        prior_details = archived_details["references"]["r116"]["candidate"]["one2one"]
        for key, value in prior_summary["detection"].items():
            if isinstance(value, int):
                need(summaries["baseline"]["detection"][key] == value, "Baseline count differs: " + key)
        for key in ("pairs", "empty_image_outputs", "invalid_outputs", "known_corner_groups"):
            need(summaries["baseline"][key] == prior_summary[key], "Baseline outcome differs: " + key)
        old_ids = [(c["reference_id"], c["detected"], c["anchor"]) for c in prior_details["cases"]]
        new_ids = [(c["reference_id"], c["detected"], c["anchor"]) for c in details["baseline"]["cases"]]
        need(old_ids == new_ids, "Baseline matched identities differ")
        differences = changes(details["baseline"], details["candidate"])
        corners = endpoint_comparison(details["baseline"], details["candidate"])
        results = {"schema": "r140-bn-refresh-development-results-v1", "reference": "r116",
                   "images": 20, "fronts": 666, "measurements": summaries, "changes": differences,
                   "common_corners": {k: v for k, v in corners.items() if k != "rows"},
                   "application_promotion": False, "reused_development_only": True,
                   "candidate_seal_sha256": sha(args.output / "candidate-seal.json")}
        write(args.output / "results.json", results)
        write(args.output / "details.json.gz", details)
        write(args.output / "common-corners.json.gz", corners["rows"])
        need(calls == ([{"phase": "baseline", "shape": [1, 3, 736, 1280]}] * 20
                       + [{"phase": "calibration", "shape": [4, 3, 736, 1280]}] * 35
                       + [{"phase": "calibration", "shape": [2, 3, 736, 1280]}]
                       + [{"phase": "candidate", "shape": [1, 3, 736, 1280]}] * 20), "Forward ledger differs")
        need(source == sources() and sha(PROTOCOL) == plan["protocol_sha256"], "Execution source changed")
    except BaseException as error:
        failure = error
    finally:
        if handle is not None:
            handle.remove()
        write(args.output / "receipt.json", {
            "schema": "r140-bn-refresh-execution-receipt-v1", "status": "failed" if failure else "completed",
            "forward_calls": calls, "actual_forward_calls": len(calls), "optimizer_updates": 0,
            "backward_calls": 0, "runtime": runtime, "elapsed_seconds": time.perf_counter() - started,
            "failure": {"type": type(failure).__name__, "message": str(failure)} if failure else None,
            "output_sha256": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
    if failure:
        raise failure
    print(json.dumps({"status": "completed", "actual_forward_calls": len(calls), "measurements": summaries}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Staged images directory containing train and val")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
