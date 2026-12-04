#!/usr/bin/env python3
"""Execute the frozen R117 thin-source TRAIN comparison without optimization.

The R116 native capture and state helpers are hash-bound. ``freeze`` authenticates
the materialized inputs and runtime without loading a detector. ``run`` performs
exactly fourteen TRAIN forwards and preserves both conditions losslessly.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import resource
import shutil
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
R117_REL = "docs/thesis/evidence/recording-validation-r117/thin-protocol/protocol.json"
R117_SHA = "69e6cda8f291af46ff92d450650845c2a907695a5519f5a849a67974c109cf4d"
R116_SHA = "0d0eab4d0f41331dee607ff54604a6bec3cc801c5d1119975fbba99f20353e8d"
R116_PROTOCOL_SHA = "8f9d41f9a2566277432773e9ca290e0d7bbbca4e27a46f618687ac3c9753f610"
ROLES = ("candidate", "reference")
CONDITIONS = ("native_pose", "single_corner_ciou")
HEADS = ("one2many", "one2one")
BATCHES = (3, 10, 16, 19, 20, 21, 29)
TENSOR_KEYS = ("img", "batch_idx", "cls", "bboxes", "keypoints")


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb" if exclusive else "wb") as stream:
        stream.write(encode(value))


def arrdesc(value):
    value = np.ascontiguousarray(value)
    return {"dtype": str(value.dtype), "shape": list(value.shape),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest()}


def bound_research(args):
    path = args.repo / R117_REL
    need(sha(path) == R117_SHA, "Frozen R117 design differs")
    design = read(path)
    need(tuple(r["batch_index"] for r in design["selected_batches"]) == BATCHES,
         "Prescribed batches differ")
    need(design["budget"]["model_forwards"] == 14 and design["budget"]["optimizer_updates"] == 0,
         "Prescribed scientific budget differs")
    need(sha(args.repo / "scripts/probe_training_assignment_r116.py") == R116_SHA,
         "R116 native capture helper differs")
    return design


def initialize_runtime(args):
    sys.path.insert(0, str(args.repo / "scripts"))
    import probe_training_assignment_r116 as previous
    torch = previous.runtime()
    import cv2
    import PIL
    info = {"python": platform.python_version(), "python_executable": sys.executable, "platform": platform.platform(),
            "torch": str(torch.__version__), "numpy": np.__version__, "opencv": cv2.__version__,
            "pillow": PIL.__version__, "ultralytics": metadata.version("ultralytics"),
            "torch_build_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
            "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    need(info["threads"] == 2 and info["interop_threads"] == 1, "Thread contract differs")
    return torch, previous, info


def inventory(args, design):
    import ultralytics
    native = Path(ultralytics.__file__).resolve().parent
    legacy_path = args.input_root / "r116-protocol.json"
    need(sha(legacy_path) == R116_PROTOCOL_SHA, "Original R116 protocol differs")
    legacy = read(legacy_path)
    helpers = {"r116_runner": args.repo / "scripts/probe_training_assignment_r116.py",
               "state_helper": args.repo / "scripts/probe_classifier_balance_r108.py",
               "qfl_wrapper": args.repo / "scripts/quality_focal_r61.py",
               "r113_driver": args.repo / "scripts/run_training_labels_r113.py"}
    paths = {**helpers, "r117_protocol": args.repo / R117_REL}
    paths.update({"native/" + str(p.relative_to(native)): p for p in sorted(native.rglob("*.py"))})
    paths["native/cfg/default.yaml"] = native / "cfg/default.yaml"
    for name, old in legacy["sources"].items():
        if name.startswith("native/") or name in ("state_helper", "qfl_wrapper", "r113_driver"):
            need(name in paths and sha(paths[name]) == old["sha256"], "Pinned R116 source differs: " + name)
    for role in ROLES:
        p = args.models / (role + "-last.pt")
        expected = design["sources"]["checkpoints"][role]
        need(p.stat().st_size == expected["bytes"] and sha(p) == expected["sha256"],
             "Checkpoint bytes differ: " + role)
        paths["checkpoint/" + role] = p
    need((args.input_root / "materialization.json").is_file(), "Input materialization receipt missing")
    materialized = read(args.input_root / "materialization.json")
    need(materialized.get("status") == "passed", "Input materialization is not passed")
    paths.update({"input/" + str(p.relative_to(args.input_root)): p
                  for p in sorted(args.input_root.rglob("*")) if p.is_file()})
    return {name: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}
            for name, p in paths.items()}


def batch_inventory(args, design):
    result = []
    for expected in design["selected_batches"]:
        index = expected["batch_index"]
        p = args.batches / (f"batch-{index:03d}.npz")
        with np.load(p, allow_pickle=False) as archive:
            need(set(archive.files) == set(TENSOR_KEYS), "Selected tensor keys differ")
            descriptors = {k: arrdesc(archive[k]) for k in TENSOR_KEYS}
        need(descriptors == expected["arrays"], "R117 prescribed tensor hashes differ: " + str(index))
        result.append({**expected, "file": str(p), "file_sha256": sha(p), "file_bytes": p.stat().st_size})
    need(sum(sum(r["target_counts"]) for r in result) == 907, "Target total differs")
    need(np.array_equal(np.sum([r["known_corner_counts"] for r in result], axis=0), [26, 112, 769]),
         "Known-corner groups differ")
    return result


def freeze(args):
    need(not (args.output / "freeze.json").exists() and not (args.output / "execution.json").exists(),
         "Existing preparation or execution is preserved")
    design = bound_research(args)
    torch, previous, runtime = initialize_runtime(args)
    sources = inventory(args, design)
    batches = batch_inventory(args, design)
    import probe_classifier_balance_r108 as states
    need(states.available_memory() >= design["resource_budget"]["minimum_available_memory_bytes"],
         "Available memory below prescribed preparation guard")
    protocol = {"schema": "r120-thin-training-execution-protocol-v1", "prepared_utc": utc(),
                "r117_protocol_sha256": R117_SHA, "r117_design": design,
                "runner_sha256": sha(__file__), "runtime": runtime, "sources": sources,
                "selected_batches": batches,
                "array_storage": "Each role/batch stores all native-pose arrays once, plus a lossless alternative delta and explicit unchanged-key/hash bindings. Reconstruct by base.copy() then update(delta).",
                "extra_passive_capture": ["actual native topk values/indices at initial and secondary stages",
                    "mask entering native conflict resolution", "Torch FP32 q sum and clamped normalizer",
                    "Actual assigner settings and native loss gains", "RLE scalar inputs/output if the native loss invokes it"],
                "execution_checks": ["Actual native E2E/PoseLoss26/assigner/assigner-inner call counters",
                    "No internal native assignment retry", "Exact final FP32 E2E weighted-vector agreement",
                    "One2many arrays and losses equal between conditions",
                    "Parameters, persistent/nonpersistent buffers, modes, requires_grad, RNG and head caches restored after every batch"],
                "limitations": design["limits"], "promotion": False,
                "model_loads_at_freeze": 0, "model_forwards_at_freeze": 0,
                "resource_interval": "The 300-second guard includes both checkpoint loads, all forwards and losses, retained-array serialization/reconstruction, summaries and final artifact hashing. Guards remain active through finalization; no automatic retry or relaxation.",
                "scientific_conditions_unchanged_from_r117": True}
    args.output.mkdir(parents=True, exist_ok=True)
    source_dir = args.output / "source"
    source_dir.mkdir(exist_ok=True)
    for path in [Path(__file__), *(args.repo / "scripts" / n for n in (
        "probe_training_assignment_r116.py", "probe_classifier_balance_r108.py",
        "quality_focal_r61.py", "run_training_labels_r113.py"))]:
        target = source_dir / path.name
        need(not target.exists(), "Existing frozen source preserved: " + str(target))
        shutil.copyfile(path, target)
    save(args.output / "protocol.json", protocol)
    record = {"schema": "r120-execution-freeze-v1", "frozen_utc": utc(),
              "runner_sha256": sha(__file__), "protocol_sha256": sha(args.output / "protocol.json"),
              "materialization_sha256": sha(args.input_root / "materialization.json"),
              "prepared_before_any_detector_load_or_forward": True, "model_loads": 0, "model_forwards": 0,
              "available_memory_bytes": states.available_memory()}
    save(args.output / "freeze.json", record)
    print(json.dumps(record, indent=2), flush=True)


def ious(boxes, target):
    boxes, target = np.asarray(boxes, dtype=np.float64), np.asarray(target, dtype=np.float64)
    inter = np.maximum(np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]), 0).prod(1)
    union = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1) + np.maximum(target[2:] - target[:2], 0).prod() - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def describe_targets(captures, arrays, selected, design):
    thin = {(r["image"], r["retained_target_row_zero_based"]): r for r in design["source_cohort"]["rows"]
            if r["survives_as_one_known_target"]}
    idx = arrays["batch_idx"].astype(int)
    known = (arrays["keypoints"][..., 2] > 0).sum(-1)
    output = []
    for bi, image in enumerate(selected["image_ids"]):
        for gi, k in enumerate(known[idx == bi]):
            source = thin.get((image, gi))
            native = captures["native_pose"]["one2one"]
            gt = native["input_4"][bi, gi]
            overlap = ious(native["input_1"][bi], gt)
            eligible = native["eligible"][bi, gi].astype(bool)
            eanchors = np.flatnonzero(eligible)
            row = {"image": image, "batch_index": selected["batch_index"], "batch_image_index": bi,
                   "retained_target_row_zero_based": gi, "known_corners": int(k),
                   "thin_source_id": source["source_id"] if source else None,
                   "is_prescribed_thin_source": source is not None,
                   "group": "thin_one_known" if source else ("other_one_known" if k == 1 else str(int(k)) + "_known"),
                   "post_augmentation_bbox_xyxy": gt.tolist(),
                   "post_augmentation_width_px": float(gt[2] - gt[0]),
                   "post_augmentation_height_px": float(gt[3] - gt[1]),
                   "native_center_eligible_count": int(eligible.sum()),
                   "raw_anchors_count": len(overlap),
                   "max_raw_iou": float(overlap.max()), "max_raw_iou_anchor": int(overlap.argmax()),
                   "raw_iou_ge_0_5_count": int((overlap >= .5).sum()),
                   "max_center_eligible_iou": float(overlap[eligible].max()) if len(eanchors) else None,
                   "max_center_eligible_iou_anchor": int(eanchors[overlap[eligible].argmax()]) if len(eanchors) else None,
                   "center_eligible_iou_ge_0_5_count": int((overlap[eligible] >= .5).sum())}
            for condition in CONDITIONS:
                v = captures[condition]["one2one"]
                anchors = np.flatnonzero(v["fg"][bi].astype(bool) & (v["owner"][bi] == gi))
                need(len(anchors) <= 1, "Native one2one has more than one positive for one target")
                values = []
                for anchor in anchors:
                    slot = np.flatnonzero((v["pair_batch"] == bi) & (v["pair_gt"] == gi) & (v["pair_anchor"] == anchor))
                    need(len(slot) == 1, "Selected positive lacks one recorded eligible pair")
                    s = int(slot[0])
                    values.append({"anchor": int(anchor), "p": float(v["input_0"][bi, anchor, 0]),
                                   "box_iou": float(overlap[anchor]), "q": float(v["q"][bi, anchor, 0]),
                                   "pair_ciou": float(v["pair_ciou"][s]),
                                   "native_pair_quality": float(v["native_pair_quality"][s]),
                                   "pair_quality": float(v["pair_quality"][s])})
                row[condition] = {"positives": values, "positive_count": len(values),
                                  "assigned_iou": values[0]["box_iou"] if values else None,
                                  "assigned_iou_ge_0_5": bool(values and values[0]["box_iou"] >= .5),
                                  "selected_score_gt_0_25": bool(values and values[0]["p"] > .25),
                                  "quality_sum": sum(v["q"] for v in values)}
            a, b = (row[c] for c in CONDITIONS)
            row["anchor_changed"] = [x["anchor"] for x in a["positives"]] != [x["anchor"] for x in b["positives"]]
            row["assigned_iou_change"] = (b["assigned_iou"] - a["assigned_iou"]
                                            if a["assigned_iou"] is not None and b["assigned_iou"] is not None else None)
            row["gained_iou_eligibility"] = not a["assigned_iou_ge_0_5"] and b["assigned_iou_ge_0_5"]
            row["lost_iou_eligibility"] = a["assigned_iou_ge_0_5"] and not b["assigned_iou_ge_0_5"]
            output.append(row)
    return output


def capture_extra_factory(previous, torch, context):
    original_factory = previous.observed_assigner

    def factory(native, alternative, ignored_torch):
        base = type(original_factory(native, alternative, torch))

        class Extended(base):
            def forward(self, *a, **kw):
                for key in ("stride_val", "stride", "alpha", "beta", "topk", "topk2", "eps", "num_classes"):
                    dtype = np.int64 if key in ("topk", "topk2", "num_classes") else np.float64
                    self.capture["config_" + key] = np.asarray(getattr(self, key), dtype=dtype).copy()
                need(float(self.stride_val) == 16 and self.alpha == .5 and self.beta == 6 and self.eps == 1e-9,
                     "Native assigner settings differ")
                out = super().forward(*a, **kw)
                need(out[2].dtype == torch.float32, "Native q dtype differs")
                qsum = out[2].sum()
                self.capture["q_sum_torch_fp32"] = qsum.detach().cpu().numpy().copy()
                self.capture["q_normalizer_torch_fp32"] = qsum.clamp_min(1).detach().cpu().numpy().copy()
                self.capture["sigmas"] = self.sigmas.detach().cpu().numpy().copy()
                return out

            def select_topk_candidates(self, *a, **kw):
                need(context.get("topk_owner") is None, "Nested topk capture")
                context.update(topk_owner=self, topk_stage="initial_topk")
                try:
                    return super().select_topk_candidates(*a, **kw)
                finally:
                    context.update(topk_owner=None, topk_stage=None)

            def select_highest_overlaps(self, mask_pos, overlaps, n_max_boxes, align_metric):
                self.capture["pre_conflict_mask"] = mask_pos.detach().cpu().numpy().copy().astype(bool)
                need(context.get("topk_owner") is None, "Nested secondary topk capture")
                context.update(topk_owner=self, topk_stage="secondary_topk")
                try:
                    return super().select_highest_overlaps(mask_pos, overlaps, n_max_boxes, align_metric)
                finally:
                    context.update(topk_owner=None, topk_stage=None)
        return Extended()
    return factory


def exact_cache(a, b, torch):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(exact_cache(a[k], b[k], torch) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(exact_cache(x, y, torch) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def flattened(capture, predictions, torch):
    values = {head + "/" + key: value for head, row in capture.items() for key, value in row.items()}
    values.update({head + "/raw_" + key: value.detach().cpu().numpy().copy()
                   for head, row in predictions.items() for key, value in row.items() if isinstance(value, torch.Tensor)})
    need(all(np.isfinite(value).all() for value in values.values()), "Nonfinite retained array")
    return values


def save_bundles(output, role, batch_index, arrays_by_condition):
    prefix = f"{role}-batch-{batch_index:03d}"
    directory = output / "arrays"
    directory.mkdir(exist_ok=True)
    base = arrays_by_condition["native_pose"]
    other = arrays_by_condition["single_corner_ciou"]
    need(set(base) == set(other), "Condition array-key inventory differs")
    descriptors = {c: {k: arrdesc(v) for k, v in values.items()} for c, values in arrays_by_condition.items()}
    unchanged = [key for key in sorted(base) if descriptors["native_pose"][key] == descriptors["single_corner_ciou"][key]]
    unchanged_set = set(unchanged)
    delta = {key: other[key] for key in sorted(other) if key not in unchanged_set}
    base_path = directory / (prefix + "-native_pose.npz")
    delta_path = directory / (prefix + "-single_corner_ciou-delta.npz")
    need(not base_path.exists() and not delta_path.exists(), "Existing raw arrays preserved")
    np.savez_compressed(base_path, **base)
    np.savez_compressed(delta_path, **delta)
    # Reading stored arrays also verifies the lossless materialization contract.
    with np.load(base_path, allow_pickle=False) as z:
        materialized = {key: z[key].copy() for key in z.files}
    with np.load(delta_path, allow_pickle=False) as z:
        materialized.update({key: z[key].copy() for key in z.files})
    need({k: arrdesc(v) for k, v in materialized.items()} == descriptors["single_corner_ciou"],
         "Lossless alternative reconstruction differs")
    return {"role": role, "batch_index": batch_index,
            "native_file": str(base_path.relative_to(output)), "native_file_sha256": sha(base_path),
            "alternative_delta_file": str(delta_path.relative_to(output)), "alternative_delta_file_sha256": sha(delta_path),
            "alternative_unchanged_keys": unchanged, "alternative_changed_keys": sorted(delta),
            "conditions": descriptors,
            "lossless_alternative_reconstruction_verified": True}


def summarize(results, design):
    summary = {"schema": "r120-thin-training-summary-v1", "roles": {},
               "source_cohort_dispositions": design["source_cohort"], "promotion": False,
               "new_recognition_evaluations": 0, "new_optimizer_updates": 0,
               "scope": "Current-state TRAIN assignment and loss response, not learned recognition or historical training replay."}
    for role in ROLES:
        selected = [r for r in results if r["role"] == role]
        rows = [row for result in selected for row in result["targets"]]
        groups = {}
        for name in ("thin_one_known", "other_one_known", "0_known", "2_known", "all"):
            group = rows if name == "all" else [r for r in rows if r["group"] == name]
            stats = {"targets": len(group), "anchor_changes": sum(r["anchor_changed"] for r in group),
                     "assigned_iou_increases": sum(r["assigned_iou_change"] is not None and r["assigned_iou_change"] > 0 for r in group),
                     "assigned_iou_decreases": sum(r["assigned_iou_change"] is not None and r["assigned_iou_change"] < 0 for r in group),
                     "assigned_iou_ties": sum(r["assigned_iou_change"] == 0 for r in group),
                     "undefined_iou_comparisons": sum(r["assigned_iou_change"] is None for r in group),
                     "gained_iou_eligibility": sum(r["gained_iou_eligibility"] for r in group),
                     "lost_iou_eligibility": sum(r["lost_iou_eligibility"] for r in group)}
            for condition in CONDITIONS:
                positives = [p for r in group for p in r[condition]["positives"]]
                stats[condition] = {"rows_without_positive": sum(r[condition]["positive_count"] == 0 for r in group),
                                    "positive_count": len(positives),
                                    "selected_score_gt_0_25": sum(p["p"] > .25 for p in positives),
                                    "assigned_iou_ge_0_5": sum(p["box_iou"] >= .5 for p in positives),
                                    "mean_assigned_iou": float(np.mean([p["box_iou"] for p in positives])) if positives else None,
                                    "mean_p": float(np.mean([p["p"] for p in positives])) if positives else None,
                                    "mean_q": float(np.mean([p["q"] for p in positives])) if positives else None,
                                    "mean_pair_quality": float(np.mean([p["pair_quality"] for p in positives])) if positives else None}
            groups[name] = stats
        need([groups[n]["targets"] for n in ("thin_one_known", "other_one_known", "0_known", "2_known", "all")] == [8, 104, 26, 769, 907],
             "Result group coverage differs")
        summary["roles"][role] = {"groups": groups, "thin_targets": [r for r in rows if r["is_prescribed_thin_source"]],
                                  "losses_sum_over_batches": {c: {head: np.sum([r["losses"][c][head] for r in selected], axis=0).tolist()
                                                                       for head in (*HEADS, "weighted")} for c in CONDITIONS}}
    return summary


def run(args):
    design = bound_research(args)
    freeze_record = read(args.output / "freeze.json")
    protocol = read(args.output / "protocol.json")
    need(sha(__file__) == freeze_record["runner_sha256"] == protocol["runner_sha256"], "Frozen runner differs")
    need(sha(args.output / "source" / Path(__file__).name) == sha(__file__), "Frozen source copy differs")
    need(sha(args.output / "protocol.json") == freeze_record["protocol_sha256"], "Frozen protocol differs")
    need(not (args.output / "execution.json").exists(), "Existing execution preserved, no automatic retry")
    torch, previous, runtime = initialize_runtime(args)
    need(runtime == protocol["runtime"], "Frozen runtime differs")
    need(inventory(args, design) == protocol["sources"], "Frozen source or materialized input inventory differs")
    need(batch_inventory(args, design) == protocol["selected_batches"], "Frozen selected batch files differ")
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import BaseModel
    from ultralytics.utils.loss import E2ELoss, PoseLoss26, RLELoss
    from ultralytics.utils.tal import TaskAlignedAssigner
    import probe_classifier_balance_r108 as states
    import quality_focal_r61 as focal
    budget = design["resource_budget"]
    counters = {k: 0 for k in ("model_loads", "model_forwards_started", "model_forwards_completed", "native_E2E_calls",
                  "native_PoseLoss26_calls", "native_assignment_calls", "native_assignment_inner_calls", "native_RLE_calls",
                  "autograd_calls", "backwards", "optimizer_updates", "EMA_updates", "recognition_evaluations")}
    phase = {"name": "startup"}
    context = {"topk_owner": None, "topk_stage": None, "loss_branch": None}
    started = time.monotonic()
    started_utc = utc()
    results, bundle_index, hooks, patches = [], [], [], []
    global_rng = states.rng_snapshot(torch)

    def record(status, **extra):
        save(args.output / "execution.json", {"schema": "r120-execution-v1", "status": status, "updated_utc": utc(),
             "started_utc": started_utc, "python_executable": sys.executable, "argv": sys.argv,
             "phase": phase.copy(), "counters": counters.copy(), **extra}, exclusive=False)

    def guard():
        need(time.monotonic() - started <= budget["maximum_loop_seconds"], "Frozen wallclock budget exceeded")
        need(states.available_memory() >= budget["minimum_available_memory_bytes"], "Available memory below frozen guard")
        need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= budget["maximum_peak_RSS_bytes"],
             "Frozen peak RSS budget exceeded")

    def before(module, inputs):
        if isinstance(module, BaseModel):
            need(phase["name"] == "forward" and counters["model_forwards_started"] < 14, "Unexpected detector forward")
            counters["model_forwards_started"] += 1
            record("running")

    def after(module, inputs, output):
        if isinstance(module, BaseModel):
            counters["model_forwards_completed"] += 1

    def patch(owner, name, replacement):
        original = getattr(owner, name)
        patches.append((owner, name, original))
        setattr(owner, name, replacement)
        return original

    original_topk = torch.topk
    def topk(*a, **kw):
        result = original_topk(*a, **kw)
        owner, stage = context["topk_owner"], context["topk_stage"]
        if owner is not None:
            need(stage + "_indices" not in owner.capture, "Repeated topk stage")
            owner.capture[stage + "_values"] = result.values.detach().cpu().numpy().copy()
            owner.capture[stage + "_indices"] = result.indices.detach().cpu().numpy().copy()
        return result

    original_e2e, original_pose = E2ELoss.__call__, PoseLoss26.loss
    original_assign, original_inner = TaskAlignedAssigner.forward, TaskAlignedAssigner._forward
    original_rle = RLELoss.forward
    def e2e(self, *a, **kw):
        need(phase["name"] == "criterion" and counters["native_E2E_calls"] < 28, "Unexpected E2E call")
        counters["native_E2E_calls"] += 1
        return original_e2e(self, *a, **kw)

    def pose(self, *a, **kw):
        need(phase["name"] == "criterion" and counters["native_PoseLoss26_calls"] < 56, "Unexpected PoseLoss26 call")
        counters["native_PoseLoss26_calls"] += 1
        need(context["loss_branch"] is None, "Nested pose loss")
        context["loss_branch"] = self
        for key in ("box", "pose", "kobj", "cls", "dfl", "rle"):
            self.assigner.capture["config_loss_gain_" + key] = np.asarray(getattr(self.hyp, key), dtype=np.float64)
        try:
            return original_pose(self, *a, **kw)
        finally:
            context["loss_branch"] = None

    def assign(self, *a, **kw):
        need(phase["name"] == "criterion" and counters["native_assignment_calls"] < 56, "Unexpected assignment call")
        counters["native_assignment_calls"] += 1
        return original_assign(self, *a, **kw)

    def inner(self, *a, **kw):
        need(counters["native_assignment_inner_calls"] < counters["native_assignment_calls"],
             "Unexpected native assignment retry, second kernel was not executed")
        counters["native_assignment_inner_calls"] += 1
        return original_inner(self, *a, **kw)

    def rle(self, *a, **kw):
        branch = context["loss_branch"]
        need(branch is not None and len(a) == 4 and not kw, "Unexpected native RLE signature/context")
        counters["native_RLE_calls"] += 1
        for key, value in zip(("rle_sigma", "rle_log_phi", "rle_error", "rle_target_weight"), a):
            need(key not in branch.assigner.capture, "Repeated native RLE call")
            branch.assigner.capture[key] = value.detach().cpu().numpy().copy()
        result = original_rle(self, *a, **kw)
        branch.assigner.capture["rle_output"] = result.detach().cpu().numpy().copy()
        return result

    def forbidden(*a, **kw):
        raise RuntimeError("Autograd or backward execution is forbidden in this diagnostic")

    record("running", protocol_sha256=freeze_record["protocol_sha256"])
    try:
        patch(previous, "observed_assigner", capture_extra_factory(previous, torch, context))
        patch(torch, "topk", topk)
        patch(E2ELoss, "__call__", e2e)
        patch(PoseLoss26, "loss", pose)
        patch(TaskAlignedAssigner, "forward", assign)
        patch(TaskAlignedAssigner, "_forward", inner)
        patch(RLELoss, "forward", rle)
        patch(torch.autograd, "grad", forbidden)
        patch(torch.autograd, "backward", forbidden)
        patch(torch.Tensor, "backward", forbidden)
        hooks = [torch.nn.modules.module.register_module_forward_pre_hook(before),
                 torch.nn.modules.module.register_module_forward_hook(after)]
        for role in ROLES:
            guard()
            phase.update(name="load", role=role)
            counters["model_loads"] += 1
            need(counters["model_loads"] <= 2, "Unexpected model load")
            record("running")
            model = YOLO(str(args.models / (role + "-last.pt"))).model.float().cpu()
            model.args = get_cfg(overrides={**design["recipe"], "task": "pose", "mode": "train", "workers": 0})
            head = model.model[-1]
            need(type(head).__name__ == "Pose26" and head.nc == 1 and head.kpt_shape == [2, 3] and head.reg_max == 1,
                 "Native model head differs")
            need(sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) > 10, "Unfused model required")
            checkpoint_state_hash = states.model_hash(model)
            for selected in protocol["selected_batches"]:
                guard()
                index = selected["batch_index"]
                path = Path(selected["file"])
                need(sha(path) == selected["file_sha256"], "Selected batch file changed")
                with np.load(path, allow_pickle=False) as archive:
                    arrays = {k: archive[k].copy() for k in TENSOR_KEYS}
                need({k: arrdesc(v) for k, v in arrays.items()} == selected["arrays"], "Selected tensor content changed")
                batch = {k: torch.from_numpy(v) for k, v in arrays.items()}
                state = states.snapshot(model, torch)
                state_hash = states.model_hash(model)
                need(state_hash == checkpoint_state_hash, "Batch did not start at original checkpoint state")
                cache_names = ("shape", "anchors", "strides")
                cache_present = {k: hasattr(head, k) for k in cache_names}
                caches = {k: copy.deepcopy(getattr(head, k)) for k in cache_names if cache_present[k]}
                counts_before = counters.copy()
                try:
                    model.train()
                    phase.update(name="forward", role=role, batch_index=index)
                    record("running")
                    with torch.no_grad():
                        pred = model(batch["img"])
                    need(set(pred) == set(HEADS), "Native TRAIN head outputs differ")
                    guard()
                    captures, losses, all_arrays = {}, {}, {}
                    phase["name"] = "criterion"
                    for condition in CONDITIONS:
                        phase["condition"] = condition
                        with torch.no_grad():
                            loss, capture = previous.criterion_once(model, pred, batch, condition == "single_corner_ciou", torch, focal)
                        weighted = torch.tensor(loss["one2many"], dtype=torch.float32) * .1 + torch.tensor(loss["one2one"], dtype=torch.float32) * .9
                        need(arrdesc(weighted.numpy()) == arrdesc(np.asarray(loss["weighted"], dtype=np.float32)),
                             "Actual FP32 E2E aggregation differs")
                        captures[condition], losses[condition] = capture, loss
                        all_arrays[condition] = flattened(capture, pred, torch)
                        record("running")
                        guard()
                    native, alternative = (captures[c] for c in CONDITIONS)
                    need(arrdesc(np.asarray(losses["native_pose"]["one2many"], dtype=np.float32)) ==
                         arrdesc(np.asarray(losses["single_corner_ciou"]["one2many"], dtype=np.float32)),
                         "Untreated one2many loss changed")
                    need(set(native["one2many"]) == set(alternative["one2many"]) and all(
                        arrdesc(value) == arrdesc(alternative["one2many"][key]) for key, value in native["one2many"].items()),
                        "Untreated one2many capture changed")
                    aa, bb = native["one2one"], alternative["one2one"]
                    for key in ("pair_batch", "pair_gt", "pair_anchor", "pair_known", "eligible"):
                        need(np.array_equal(aa[key], bb[key]), "Condition eligible pair inventory differs")
                    other = aa["pair_known"] != 1
                    need(np.array_equal(aa["pair_quality"][other], bb["pair_quality"][other]), "Zero/two-known pair formula changed")
                    need(np.array_equal(bb["pair_quality"][~other], bb["pair_ciou"][~other]), "One-known alternative formula differs")
                    need(all(torch.equal(p, state["state"][n]) for n, p in model.named_parameters()), "Frozen parameter changed")
                    need(all(p.grad is None for p in model.parameters()), "Unexpected parameter gradient")
                    bundle = save_bundles(args.output, role, index, all_arrays)
                    bundle_index.append(bundle)
                    result = {"schema": "r120-thin-training-batch-result-v1", "role": role, "batch_index": index,
                              "image_ids": selected["image_ids"], "known_corner_counts": selected["known_corner_counts"],
                              "losses": losses, "targets": describe_targets(captures, arrays, selected, design),
                              "one2many_exact_parity": True, "zero_two_pair_exact_parity": True,
                              "native_weighted_E2E_fp32_exact": True,
                              "q_sums": {c: {h: {"torch_fp32": float(v[h]["q_sum_torch_fp32"]),
                                                     "torch_clamped_normalizer_fp32": float(v[h]["q_normalizer_torch_fp32"]),
                                                     "numpy_fp32": float(v[h]["q"].sum()),
                                                     "numpy_fp64": float(v[h]["q"].sum(dtype=np.float64))} for h in HEADS}
                                         for c, v in captures.items()},
                              "empty_images": [{"image": image, "batch_image_index": bi,
                                  "all_anchor_foreground_count": {c: {h: int(captures[c][h]["fg"][bi].sum()) for h in HEADS} for c in CONDITIONS},
                                  "all_anchor_q_sum": {c: {h: float(captures[c][h]["q"][bi].sum(dtype=np.float64)) for h in HEADS} for c in CONDITIONS}}
                                  for bi, image in enumerate(selected["image_ids"]) if selected["target_counts"][bi] == 0],
                              "changed_bn_buffer_count": sum(not torch.equal(v, state["buffers"][n]) for n, v in model.named_buffers()),
                              "state_sha256_before": state_hash}
                finally:
                    states.restore(model, state, torch)
                    for key in cache_names:
                        if cache_present[key]:
                            setattr(head, key, caches[key])
                        elif hasattr(head, key):
                            delattr(head, key)
                    need(all(hasattr(head, k) == cache_present[k] for k in cache_names), "Head cache presence not restored")
                    need(all(exact_cache(getattr(head, k), value, torch) for k, value in caches.items()), "Head cache values not restored")
                need(states.model_hash(model) == state_hash, "Complete restored model state differs")
                need(counters["model_forwards_started"] - counts_before["model_forwards_started"] == 1 and
                     counters["model_forwards_completed"] - counts_before["model_forwards_completed"] == 1 and
                     counters["native_E2E_calls"] - counts_before["native_E2E_calls"] == 2 and
                     counters["native_PoseLoss26_calls"] - counts_before["native_PoseLoss26_calls"] == 4 and
                     counters["native_assignment_calls"] - counts_before["native_assignment_calls"] == 4 and
                     counters["native_assignment_inner_calls"] - counts_before["native_assignment_inner_calls"] == 4,
                     "Per-batch actual execution budget differs")
                result.update(state_sha256_after=states.model_hash(model), state_restored=True,
                              head_cache_presence_and_values_restored=True,
                              actual_call_delta={k: counters[k] - counts_before[k] for k in counters})
                save(args.output / "cases" / f"{role}-batch-{index:03d}.json", result)
                save(args.output / "array-manifest.json", {"schema": "r120-lossless-array-bundles-v1", "cases": bundle_index}, exclusive=False)
                results.append(result)
                guard()
                print(json.dumps({"completed": role, "batch_index": index, "forwards": counters["model_forwards_completed"],
                                  "state_restored": True}), flush=True)
                del pred, captures, all_arrays, state, batch, arrays
            del model
        need(counters["model_loads"] == 2 and counters["model_forwards_started"] == counters["model_forwards_completed"] == 14 and
             counters["native_E2E_calls"] == 28 and counters["native_PoseLoss26_calls"] == 56 and
             counters["native_assignment_calls"] == counters["native_assignment_inner_calls"] == 56, "Frozen total execution budget differs")
        guard()
        save(args.output / "results.json", {"schema": "r120-thin-training-results-v1", "results": results,
             "counters": counters, "elapsed_seconds": time.monotonic() - started,
             "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
             "limits": design["limits"], "promotion": False})
        save(args.output / "summary.json", summarize(results, design))
        guard()
        phase["name"] = "finalization"
        record("finalizing", elapsed_seconds=time.monotonic() - started, completed_cases=len(results))
    except BaseException as error:
        record("failed", error_type=type(error).__name__, error=str(error), completed_cases=len(results))
        raise
    finally:
        try:
            for hook in hooks:
                hook.remove()
            for owner, name, original in reversed(patches):
                setattr(owner, name, original)
            states.rng_restore(torch, global_rng)
            need(encode(states.rng_record(states.rng_snapshot(torch))) == encode(states.rng_record(global_rng)), "Global RNG not restored")
        except BaseException as error:
            record("failed", error_type=type(error).__name__, error=str(error), completed_cases=len(results))
            raise
    try:
        output_files = {str(p.relative_to(args.output)): {"bytes": p.stat().st_size, "sha256": sha(p)}
                        for p in sorted(args.output.rglob("*")) if p.is_file() and p not in (
                            args.output / "receipt.json", args.output / "execution.json")}
        guard()
        record("complete", elapsed_seconds=time.monotonic() - started, completed_cases=len(results))
        execution_path = args.output / "execution.json"
        output_files["execution.json"] = {"bytes": execution_path.stat().st_size, "sha256": sha(execution_path)}
        save(args.output / "receipt.json", {"schema": "r120-thin-training-receipt-v1", "completed_utc": utc(),
             "started_utc": started_utc, "python_executable": sys.executable, "argv": sys.argv,
             "protocol_sha256": sha(args.output / "protocol.json"), "runner_sha256": sha(__file__),
             "freeze_sha256": sha(args.output / "freeze.json"), "files": output_files, "actual_calls": counters,
             "elapsed_seconds_through_artifact_hashing": time.monotonic() - started,
             "all_selected_tensor_hashes_match_r117": True, "all_batch_state_and_cache_restoration_passed": True,
             "global_rng_restored": True, "promotion": False})
    except BaseException as error:
        record("failed", error_type=type(error).__name__, error=str(error), completed_cases=len(results))
        raise
    print(json.dumps(read(args.output / "summary.json"), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    for name in ("repo", "input-root", "batches", "models", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for name in ("repo", "input_root", "batches", "models", "output"):
        setattr(args, name, getattr(args, name).resolve())
    (freeze if args.command == "freeze" else run)(args)


if __name__ == "__main__":
    main()
