#!/usr/bin/env python3
"""Compare stored and fixed-batch BatchNorm statistics without training.

Prepare freezes the nine R111 images in sorted batches of four, four and one.
Run performs one stored-statistics and one batch-statistics forward per batch.
Only BatchNorm's normalization statistics change. No assignment, loss,
derivative, optimizer step, suppression or recognition evaluation is performed.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

import probe_current_failures_r111 as prior

sys.dont_write_bytecode = True
BOUNDS = {"decoded_coordinate_atol_px": 0.05, "decoded_probability_atol": 1e-4}
BUDGET = {"model_loads": 1, "model_forwards": 6, "stored_forwards": 3,
          "batch_forwards": 3, "backwards": 0, "optimizer_updates": 0,
          "EMA_updates": 0, "new_recognition_evaluations": 0}
need, sha, read, save = prior.need, prior.sha, prior.read, prior.save


def paths_and_cohort(args):
    old = args.repo / "docs/thesis/evidence/annotation-clarifications-r111"
    reference = args.repo / "data/reviews/fronts-2026-12-03-r111"
    paths = {
        "checkpoint": args.r104_work / "models/reference-last.pt",
        "dense": args.r104_work / "return/evaluation/native-stage-arrays.npz",
        "cohort": old / "mechanism/mechanism-cohort.json",
        "previous_freeze": old / "mechanism/mechanism-freeze.json",
        "replay": old / "replay-details.json.gz",
        "reference_manifest": reference / "manifest.json",
        "helper": Path(prior.__file__).resolve(),
    }
    need(sha(paths["checkpoint"]) == prior.MODEL_SHA, "Checkpoint identity differs")
    need(sha(paths["dense"]) == prior.DENSE_SHA, "Dense prediction identity differs")
    need(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.native_root,
                                 text=True).strip() == prior.NATIVE_COMMIT,
         "Native source revision differs")
    for name, expected in prior.NATIVE_FILES.items():
        path = args.native_root / "ultralytics" / name
        need(sha(path) == expected, "Native source differs: " + name)
        paths["native/" + name] = path
    manifest, cohort = read(paths["reference_manifest"]), read(paths["cohort"])
    need(cohort["images"] == sorted(cohort["images"]) and len(cohort["images"]) == 9,
         "Fixed nine-image cohort differs")
    need(len(cohort["probes"]) == 32 and sum(p["anchor"] is not None for p in cohort["probes"]) == 31,
         "Fixed probe cohort differs")
    need([(p["reference_id"], p["eligible_anchor"], p["competitor_anchor"])
          for p in cohort["suppression_margin_pairs"]] ==
         [("new_000009/R057", 10328, 10168), ("new_000086/R057", 12383, 12384)],
         "Fixed suppression pairs differ")
    for image, row in manifest["files"].items():
        path = reference / row["path"]
        need(sha(path) == row["sha256"], "Reference label differs: " + image)
        paths["label/" + image] = path
    for image in cohort["images"]:
        path = args.images / (image + ".png")
        need(sha(path) == manifest["files"][image]["image_sha256"], "Original image differs: " + image)
        paths["image/" + image] = path
    return paths, cohort, read(paths["replay"])


def identities(paths):
    return {name: {"sha256": sha(path), "bytes": path.stat().st_size}
            for name, path in paths.items()}


def input_tensor(args, names, cohort, torch, cv2, LetterBox):
    parts, receipts = [], []
    for image in names:
        raster = cv2.imread(str(args.images / (image + ".png")))
        need(raster is not None and raster.shape == (720, 1280, 3), "Raster shape differs")
        padded = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)(image=raster)
        tensor = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
        digest = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        need(list(tensor.shape) == [1, 3, 736, 1280] and
             digest == cohort["source_images"][image]["trace"]["input_tensor_sha256"],
             "Saved input tensor differs: " + image)
        parts.append(tensor)
        receipts.append({"image": image, "sha256": digest})
    batch = torch.cat(parts, dim=0)
    return batch, {"images": list(names), "shape": list(batch.shape),
                   "input_sha256": hashlib.sha256(batch.numpy().tobytes()).hexdigest(),
                   "individual_inputs": receipts}


def prepare(args):
    need(not (args.output / "freeze.json").exists(), "Existing freeze preserved")
    paths, cohort, _ = paths_and_cohort(args)
    import torch
    import cv2
    from ultralytics.data.augment import LetterBox
    batches = []
    for start in (0, 4, 8):
        _, receipt = input_tensor(args, cohort["images"][start:start + 4], cohort, torch, cv2, LetterBox)
        batches.append(receipt)
    protocol = {
        "schema": "r112-fixed-batch-normalization-protocol-v1",
        "sources": identities(paths), "batches": batches, "bounds": BOUNDS, "budget": BUDGET,
        "cohort": "All 32 R111 rows, including the no-eligible-geometry miss. The same 31 anchor IDs, two suppression pairs and sole duplicate pair remain fixed. No response-based reselection.",
        "mode_contrast": "Unfused FP32 model.eval() throughout. Stored mode calls each BatchNorm2d normally. Batch mode overrides only those modules' forward with functional batch_norm(running_mean=None,running_var=None,weight=module.weight,bias=module.bias,training=True,momentum=0,eps=module.eps). Other modules and the head remain in eval. The functional estimator uses biased within-batch variance and does not update running buffers.",
        "order": "For each fixed batch, stored mode first, then batch-statistics mode at restored identical parameters, buffers, modes, head caches and RNG. No alternative batch grouping is tried.",
        "parity_gate": "Before the batch-statistics forward, require all stored decoded coordinates and probabilities within the fixed bounds of the saved R104 arrays. Require exact all-anchor score>0.25 masks, fixed measured probes' IoU>=0.50 eligibility and top300 membership, and preservation of the no-eligible-geometry status. Report complete top300 overlap/order. Stop on any failure without relaxing gates.",
        "retained_arrays": "For each batch retain both full decoded arrays, raw classifier logits and top300 anchor IDs. Save each completed forward before its following checks so a failed gate preserves its output. Retain running means/variances and observed per-channel input means/biased variances at every executed BN in each mode, plus module names, eps, input shapes and call counts. Observed moments use torch.var_mean(input,dim=(0,2,3),correction=0); these separate FP32 reductions need not be bit-identical to internal BN kernels. Original-image coordinates subtract 8 from y and clip boxes to the image. Fixed-anchor corner coordinates are unpadded and not clipped.",
        "measurements": "Fixed-anchor scores, logits, boxes, reference overlap and corner positions/confidences; fixed eligible-minus-suppressor margins; matched-minus-duplicate margin; all-anchor score/logit/geometry changes. Above-cutoff anchor counts and geometric eligibility describe candidates only. No NMS, new matching, recognition totals, assignment or gradient is computed.",
        "restoration": "Restore model parameters, all buffers, modes, requires_grad flags, head shape/anchor/stride/end2end caches and Python/NumPy/Torch RNG after every forward, including failures. Remove temporary BN forward overrides and hooks. Require no gradients and exact parameter/buffer equality before restoration as well as after it.",
        "runtime": {"torch": "2.14.1+cpu", "torchvision": "0.29.1+cpu", "ultralytics": "8.4.182",
                    "threads": 2, "interop_threads": 1, "minimum_available_memory_bytes": 4 * 1024**3,
                    "anticipated_forward_loop_seconds": 45, "maximum_forward_loop_seconds": 300,
                    "time_guard": "Checked around each forward. In-flight native kernels are not interrupted.",
                    "bn_inventory": "At least 11 live BatchNorm2d modules required. Complete names, settings and count are recorded after the sole checkpoint load and before any forward. Each mode must execute the same BN module call-count mapping for its fixed batch."},
        "limits": ["Reused development images, not an independent test or a calibration cohort.",
                   "Batch composition is fixed for this diagnostic and is not historical augmented TRAIN data. The final batch has only one image, though each channel still has spatial samples.",
                   "Forward-only normalization sensitivity does not identify a historical cause, gradient direction or better deployable detector.",
                   "The original supplied-primary 11 misses/1 duplicate/22 other extras remains the accepted measurement. No batch-statistics output or buffer is promoted.",
                   "The complete controls and most missed probes occupy different classifier levels, preventing a visibility-only interpretation."],
    }
    save(args.output / "protocol.json", protocol, True)
    save(args.output / "freeze.json", {
        "schema": "r112-normalization-freeze-v1", "runner_sha256": sha(__file__),
        "protocol_sha256": sha(args.output / "protocol.json"),
        "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preparation_model_loads": 0, "preparation_model_forwards": 0,
        "prepared_before_any_r112_model_execution": True,
    }, True)
    print("Frozen three fixed batches; no model load or forward.", flush=True)


@contextlib.contextmanager
def normalization_mode(model, torch, mode):
    modules = [(name, module) for name, module in model.named_modules()
               if isinstance(module, torch.nn.BatchNorm2d)]
    handles, overrides, moments, records = [], [], {}, {}
    try:
        for index, (name, module) in enumerate(modules):
            key = f"bn{index:03d}"
            records[key] = {"name": name, "eps": module.eps, "calls": 0, "input_shapes": []}
            moments[key + "/running_mean"] = module.running_mean.detach().cpu().numpy().copy()
            moments[key + "/running_var"] = module.running_var.detach().cpu().numpy().copy()

            def capture(mod, inputs, key=key):
                value = inputs[0]
                call = records[key]["calls"]
                records[key]["calls"] += 1
                records[key]["input_shapes"].append(list(value.shape))
                variance, mean = torch.var_mean(value, dim=(0, 2, 3), correction=0)
                moments[f"{key}/call{call}/input_mean"] = mean.detach().cpu().numpy().copy()
                moments[f"{key}/call{call}/input_variance_biased"] = variance.detach().cpu().numpy().copy()

            handles.append(module.register_forward_pre_hook(capture))
            if mode == "batch":
                overrides.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))

                def batch_forward(value, module=module):
                    return torch.nn.functional.batch_norm(value, None, None, module.weight,
                                                         module.bias, True, 0.0, module.eps)

                module.forward = batch_forward
        yield moments, records
    finally:
        for handle in handles:
            handle.remove()
        for module, owned, original in overrides:
            if owned:
                module.forward = original
            else:
                del module.forward


def forward_once(model, tensor, mode, torch, counters):
    snapshot = prior.snapshot(model, torch)
    before = prior.state_hash(model)
    original_forwards = {name: ("forward" in module.__dict__, module.__dict__.get("forward"))
                         for name, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)}
    started = time.perf_counter()
    try:
        need(prior.memory()["available_bytes"] >= 4 * 1024**3, "Memory guard failed")
        need(all(not module.training for module in model.modules()), "Other module mode differs")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad(), normalization_mode(model, torch, mode) as (moments, bn_records):
            head = model.model[-1]
            head.end2end = False
            _, raw = model(tensor)
            need(set(raw) == {"one2one", "one2many"}, "Raw head structure differs")
            head.end2end = True
            decoded = head._inference(raw["one2one"])
            _, _, pool = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
            outputs = {"decoded": decoded.cpu().numpy().copy(),
                       "logits": raw["one2one"]["scores"].cpu().numpy().copy(),
                       "pool_anchor_ids": pool.cpu().numpy().copy()}
        counters[mode + "_forwards"] += 1
        need(outputs["decoded"].shape == (len(tensor), 11, 19320) and
             outputs["logits"].shape == (len(tensor), 1, 19320), "Output shapes differ")
        need(all(np.isfinite(value).all() for value in outputs.values()), "Nonfinite outputs")
        need(all(np.isfinite(value).all() for value in moments.values()), "Nonfinite BN moments")
        need(all(torch.equal(value, snapshot["state"][name]) for name, value in model.state_dict().items()),
             "Frozen persistent model state changed before restoration")
        need(all(torch.equal(value, snapshot["buffers"][name]) for name, value in model.named_buffers()),
             "Frozen nonpersistent model buffers changed before restoration")
        need(all(parameter.grad is None for parameter in model.parameters()), "Gradient unexpectedly created")
    finally:
        prior.restore(model, torch, snapshot)
        need(prior.state_hash(model) == before, "Model state differs after restoration")
        need({name: ("forward" in module.__dict__, module.__dict__.get("forward"))
              for name, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)} == original_forwards,
             "BatchNorm forward methods were not restored")
    return outputs, moments, {"mode": mode, "seconds": time.perf_counter() - started,
                             "state_sha256_before": before, "state_sha256_after": prior.state_hash(model),
                             "state_buffers_modes_flags_rng_and_forward_methods_restored": True,
                             "bn_modules": bn_records, "memory": prior.memory()}


def parity(image, current, pool, references, probes, saved_arrays):
    key = "reference/one2one/" + image
    saved = saved_arrays[key + "/decoded"]
    coordinates = np.abs(current[:, [0, 1, 2, 3, 5, 6, 8, 9]] - saved[:, [0, 1, 2, 3, 5, 6, 8, 9]])
    probabilities = np.abs(current[:, [4, 7, 10]] - saved[:, [4, 7, 10]])
    record = {"image": image, "coordinate_max_absolute_error_px": float(coordinates.max()),
              "probability_max_absolute_error": float(probabilities.max())}
    need(record["coordinate_max_absolute_error_px"] <= BOUNDS["decoded_coordinate_atol_px"] and
         record["probability_max_absolute_error"] <= BOUNDS["decoded_probability_atol"],
         "Saved dense parity failed: " + image)
    need(np.array_equal(current[0, 4] > .25, saved[0, 4] > .25), "Saved score-gate mask differs: " + image)
    ious = prior.iou_matrix(prior.original_boxes(current), references)
    for probe in probes:
        anchor, gi = probe["anchor"], probe["reference_index"]
        if anchor is None:
            need(not np.any(ious[:, gi] >= .5), "No-geometry status differs: " + image)
        else:
            need(bool(ious[anchor, gi] >= .5) == bool(probe["saved_reference_iou"] >= .5),
                 "Fixed probe overlap eligibility differs: " + probe["probe_id"])
            need((anchor in pool) == probe["saved_in_top300"],
                 "Fixed probe top300 membership differs: " + probe["probe_id"])
    old_pool = saved_arrays[key + "/pool_anchor_ids"].tolist()
    record.update(score_gate_mask_exact=True, fixed_probe_eligibility_and_pool_membership_exact=True,
                  no_geometry_status_preserved=True, top300_common_count=len(set(pool) & set(old_pool)),
                  top300_order_exact=pool == old_pool)
    return record


def probe_value(probe, decoded, logits, pool, references):
    gi, anchor = probe["reference_index"], probe["anchor"]
    boxes = prior.original_boxes(decoded)
    ious = prior.iou_matrix(boxes, references)
    if anchor is None:
        return {"anchor": None, "maximum_dense_reference_iou": float(ious[:, gi].max()),
                "dense_geometry_eligible_count": int((ious[:, gi] >= .5).sum())}
    value = decoded[0, :, anchor]
    points = [[float(value[5]), float(value[6] - 8), float(value[7])],
              [float(value[8]), float(value[9] - 8), float(value[10])]]
    return {"anchor": anchor, "score": float(value[4]), "logit": float(logits[0, 0, anchor]),
            "bbox_xyxy": boxes[anchor].tolist(), "reference_iou": float(ious[anchor, gi]),
            "geometry_eligible": bool(ious[anchor, gi] >= .5), "above_score_gate": bool(value[4] > .25),
            "in_top300": anchor in pool, "keypoints_unpadded_unclipped": points}


def summarize_image(image, stored, batch, index, cohort, references):
    results = []
    sd, bd = stored["decoded"][index:index + 1], batch["decoded"][index:index + 1]
    sl, bl = stored["logits"][index:index + 1], batch["logits"][index:index + 1]
    sp, bp = stored["pool_anchor_ids"][index].tolist(), batch["pool_anchor_ids"][index].tolist()
    for probe in (p for p in cohort["probes"] if p["image"] == image):
        row = {"probe_id": probe["probe_id"], "reference_id": probe["reference_id"], "role": probe["role"],
               "level": probe["level"], "known_corners": probe["known_corners"],
               "stored": probe_value(probe, sd, sl, sp, references),
               "batch": probe_value(probe, bd, bl, bp, references)}
        if probe["anchor"] is not None:
            row["logit_change"] = row["batch"]["logit"] - row["stored"]["logit"]
            row["score_change"] = row["batch"]["score"] - row["stored"]["score"]
        results.append(row)
    pairs = []
    for pair in (p for p in cohort["suppression_margin_pairs"] if p["image"] == image):
        a, b = pair["eligible_anchor"], pair["competitor_anchor"]
        pairs.append({"kind": "eligible_minus_suppressor", "reference_id": pair["reference_id"],
                      "first_anchor": a, "second_anchor": b,
                      "stored_logit_margin": float(sl[0, 0, a]) - float(sl[0, 0, b]),
                      "batch_logit_margin": float(bl[0, 0, a]) - float(bl[0, 0, b])})
    matched = [p for p in cohort["probes"] if p["image"] == image and p["role"] == "duplicate_owner_match"]
    extra = [p for p in cohort["probes"] if p["image"] == image and p["role"] == "duplicate_extra"]
    if matched or extra:
        need(len(matched) == len(extra) == 1, "Sole fixed duplicate pair differs")
        a, b = matched[0]["anchor"], extra[0]["anchor"]
        pairs.append({"kind": "matched_minus_duplicate_extra", "reference_id": matched[0]["reference_id"],
                      "first_anchor": a, "second_anchor": b,
                      "stored_logit_margin": float(sl[0, 0, a]) - float(sl[0, 0, b]),
                      "batch_logit_margin": float(bl[0, 0, a]) - float(bl[0, 0, b])})
    for pair in pairs:
        pair["logit_margin_change"] = pair["batch_logit_margin"] - pair["stored_logit_margin"]
    ds = bd[0, 4].astype(np.float64) - sd[0, 4]
    dl = bl[0, 0].astype(np.float64) - sl[0, 0]
    return {"image": image, "probes": results, "fixed_pairs": pairs,
            "all_anchor_descriptors": {
                "count": len(ds), "score_change_median": float(np.median(ds)),
                "score_absolute_change_max": float(np.abs(ds).max()),
                "logit_change_median": float(np.median(dl)), "logit_absolute_change_max": float(np.abs(dl).max()),
                "stored_above_cutoff_anchors": int((sd[0, 4] > .25).sum()),
                "batch_above_cutoff_anchors": int((bd[0, 4] > .25).sum()),
                "crossed_up_cutoff_anchors": int(((sd[0, 4] <= .25) & (bd[0, 4] > .25)).sum()),
                "crossed_down_cutoff_anchors": int(((sd[0, 4] > .25) & (bd[0, 4] <= .25)).sum()),
                "top300_common_count": len(set(sp) & set(bp)),
                "decoded_coordinate_absolute_change_max_px": float(np.abs(bd[:, [0, 1, 2, 3, 5, 6, 8, 9]].astype(np.float64) - sd[:, [0, 1, 2, 3, 5, 6, 8, 9]]).max()),
            }}


def retain_forward(args, number, mode, outputs, moments, record):
    path = args.output / f"batch-{number}-{mode}-arrays.npz"
    np.savez_compressed(path, **outputs, **moments)
    receipt = {"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size}
    save(args.output / f"batch-{number}-{mode}-execution.json", {**record, "arrays": receipt}, True)
    return receipt


def run(args):
    need(not (args.output / "execution.json").exists(), "Prior execution preserved; no automatic retry")
    freeze, protocol = read(args.output / "freeze.json"), read(args.output / "protocol.json")
    need(sha(__file__) == freeze["runner_sha256"] and sha(args.output / "protocol.json") == freeze["protocol_sha256"],
         "Frozen runner or protocol differs")
    paths, cohort, replay = paths_and_cohort(args)
    need(identities(paths) == protocol["sources"], "Frozen input identities differ")
    counters, phase, records, hooks = dict.fromkeys(BUDGET, 0), {"name": "imports"}, [], []
    torch = outer_rng = None

    def progress(status, **extra):
        save(args.output / "execution.json", {"status": status, "phase": phase,
                                               "counters": counters, "completed_batches": len(records), **extra})

    progress("running")
    try:
        import torch
        import cv2
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.nn.tasks import BaseModel
        from ultralytics.data.augment import LetterBox
        need(torch.__version__ == "2.14.1+cpu" and importlib.metadata.version("torchvision") == "0.29.1+cpu" and
             ultralytics.__version__ == "8.4.182", "Pinned runtime differs")
        need(Path(ultralytics.__file__).resolve().parent == (args.native_root / "ultralytics").resolve(),
             "Native package path differs")
        outer_rng = prior.rng_snapshot(torch)
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        random.seed(46)
        np.random.seed(46)
        torch.manual_seed(46)

        def started(module, inputs):
            if isinstance(module, BaseModel):
                need(phase["name"] in ("stored_forward", "batch_forward") and counters["model_forwards"] < 6,
                     "Unexpected model forward")
                counters["model_forwards"] += 1
                progress("running")

        hooks.append(torch.nn.modules.module.register_module_forward_pre_hook(started))
        phase["name"] = "model_load"
        counters["model_loads"] += 1
        model = YOLO(str(paths["checkpoint"])).model.float().cpu().eval()
        need(counters["model_forwards"] == 0, "Checkpoint load performed a forward")
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1 and list(head.kpt_shape) == [2, 3],
             "Head architecture differs")
        bn = [{"name": name, "num_features": mod.num_features, "eps": mod.eps,
               "affine": mod.affine, "track_running_stats": mod.track_running_stats,
               "training": mod.training} for name, mod in model.named_modules()
              if isinstance(mod, torch.nn.BatchNorm2d)]
        need(len(bn) > 10 and all(x["affine"] and x["track_running_stats"] and not x["training"] for x in bn),
             "Unfused eval BatchNorm inventory differs")
        save(args.output / "runtime.json", {"torch": torch.__version__, "torchvision": importlib.metadata.version("torchvision"),
             "numpy": np.__version__, "opencv_headless": importlib.metadata.version("opencv-python-headless"),
             "ultralytics": ultralytics.__version__, "python": sys.version.split()[0],
             "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
             "memory": prior.memory(), "batchnorm_count": len(bn), "batchnorm_modules": bn,
             "model_forwards_at_inventory": counters["model_forwards"], "all_modules_eval": all(not m.training for m in model.modules())}, True)
        loop_started = time.perf_counter()
        with np.load(paths["dense"], allow_pickle=False) as saved_arrays:
            for number, expected in enumerate(protocol["batches"], 1):
                tensor, receipt = input_tensor(args, expected["images"], cohort, torch, cv2, LetterBox)
                need(receipt == expected, "Frozen batch tensor differs")
                need(time.perf_counter() - loop_started <= 300, "Forward-loop runtime guard failed")
                phase.update(name="stored_forward", batch=number, images=expected["images"])
                progress("running")
                print("Starting batch", number, "stored statistics", flush=True)
                stored, smoments, sr = forward_once(model, tensor, "stored", torch, counters)
                stored_receipt = retain_forward(args, number, "stored", stored, smoments, sr)
                parity_rows = []
                for index, image in enumerate(expected["images"]):
                    parity_rows.append(parity(image, stored["decoded"][index:index + 1],
                        stored["pool_anchor_ids"][index].tolist(), replay["gold"]["r111"][image],
                        [p for p in cohort["probes"] if p["image"] == image], saved_arrays))
                save(args.output / f"batch-{number}-parity.json", parity_rows, True)
                need(time.perf_counter() - loop_started <= 300, "Forward-loop runtime guard failed")
                phase["name"] = "batch_forward"
                progress("running")
                print("Starting batch", number, "batch statistics", flush=True)
                batch, bmoments, br = forward_once(model, tensor, "batch", torch, counters)
                batch_receipt = retain_forward(args, number, "batch", batch, bmoments, br)
                need({k: v["calls"] for k, v in sr["bn_modules"].items()} ==
                     {k: v["calls"] for k, v in br["bn_modules"].items()}, "Executed BN call counts differ")
                image_records = [summarize_image(image, stored, batch, index, cohort, replay["gold"]["r111"][image])
                                 for index, image in enumerate(expected["images"])]
                record = {"batch": number, "input": receipt, "stored_execution": sr, "batch_execution": br,
                          "parity": parity_rows, "images": image_records,
                          "arrays": {"stored": stored_receipt, "batch": batch_receipt}}
                save(args.output / f"batch-{number}.json", record, True)
                records.append(record)
                progress("running")
                print("Completed batch", number, "with all state restored", flush=True)
                del tensor, stored, batch, smoments, bmoments
                gc.collect()
                need(time.perf_counter() - loop_started <= 300, "Forward-loop runtime guard failed")
        need(counters == BUDGET, "Executed budget differs from frozen plan")
        need(sha(paths["checkpoint"]) == prior.MODEL_SHA, "Checkpoint bytes changed")
        save(args.output / "results.json", {"schema": "r112-normalization-results-v1", "status": "completed",
             "protocol_sha256": freeze["protocol_sha256"], "runner_sha256": freeze["runner_sha256"],
             "counters": counters, "batches": [f"batch-{n}.json" for n in range(1, 4)],
             "elapsed_loop_seconds": time.perf_counter() - loop_started,
             "images": [image for record in records for image in record["images"]],
             "automatic_promotion": False, "limits": protocol["limits"]}, True)
        progress("completed")
    except BaseException as exc:
        progress("failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for hook in hooks:
            hook.remove()
        if outer_rng is not None:
            prior.rng_restore(torch, outer_rng)
    print("Six forwards completed; no training or recognition evaluation.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    for name in ("repo", "images", "r104-work", "native-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    globals()[args.action](args)


if __name__ == "__main__":
    main()
