#!/usr/bin/env python3
"""Fixed-inference-statistics classifier diagnosis of the current R111 failures.

Prepare freezes cases, controls, source identities, tolerances and call budget.
Run makes one shared, unfused FP32 forward per selected image, verifies saved
inference correspondence, then separates the one-to-one QFL classifier gradient.
No optimizer, model selection, loss treatment or recognition intervention occurs.
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
MODEL_SHA = "532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3"
DENSE_SHA = "c4c260a06f042aab9e6eaefe8ce92055d96437397c0c3a972e6c37e2ae6a5270"
NATIVE_COMMIT = "ee00414e1d86e111ab17fe2aa12a29452eb4b55d"
QFL_SHA = "18105030962dead359ccab0aca74af050a184cd0544f1f510f0e0464343bca34"
GROUPS = ("target_foreground", "other_foreground", "background_same_reference",
          "background_other_reference", "background_no_reference_overlap")
BOUNDS = {
    "decoded_coordinate_atol_px": 0.05,
    "decoded_probability_atol": 1e-4,
    "native_scalar_atol": 1e-5, "native_scalar_rtol": 3e-6,
    "gradient_closure_atol": 2e-6, "gradient_closure_operand_rtol": 5e-5,
    "analytic_derivative_atol": 2e-8, "analytic_derivative_rtol": 1e-5,
    "dot_atol": 1e-12, "dot_epsilon64_multiplier": 256,
}
NATIVE_FILES = {
    "nn/tasks.py": "1048ab8db7504e7c57a77d05bfbd855e9de0ef477e15a5aae8cdb7e8a958246a",
    "nn/modules/head.py": "b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee",
    "nn/modules/conv.py": "927d511e0b494307e5e8104893f28addf27425999eab0ec83452bbf1f3b4df17",
    "nn/modules/block.py": "3be57fed557f10f76701f66cf91788bc6ec9ce1683f1a34b407aba65847c744f",
    "utils/loss.py": "f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2",
    "utils/tal.py": "7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd",
    "utils/ops.py": "499672757c9463187ce2b354585a9ada28325e57178f4bc3307d9548bd552089",
    "utils/metrics.py": "e2f216964bb0d89ac26efecb4e0a76750b554d2e670a27e6ed4a8f42d998b2a0",
    "data/augment.py": "802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3",
    "cfg/default.yaml": "b91e4622e293270595e6e58d5bc3f3cdcb4a1d4f8b28c9035ec883bb2835081f",
}


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def encode(value):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=convert) + "\n").encode()


def save(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb" if exclusive else "wb") as stream:
        stream.write(encode(value))


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def original_boxes(decoded):
    boxes = decoded[0, :4].T.astype(np.float64).copy()
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - 8, 0, 720)
    return boxes


def iou_matrix(boxes, references):
    targets = np.asarray([g["bbox_xyxy"] for g in references], dtype=np.float64)
    intersection = np.maximum(np.minimum(boxes[:, None, 2:], targets[None, :, 2:]) -
                              np.maximum(boxes[:, None, :2], targets[None, :, :2]), 0).prod(-1)
    area1 = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(-1)
    area2 = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(-1)
    return intersection / np.maximum(area1[:, None] + area2[None] - intersection, 1e-12)


def classifier_level(anchor):
    return None if anchor is None else 0 if anchor < 14720 else 1 if anchor < 18400 else 2


def known(gold):
    return sum(point[2] > 0 for point in gold["keypoints"])


def input_paths(args):
    returned = args.r104_work / "return"
    paths = {
        "checkpoint": args.r104_work / "models/reference-last.pt",
        "dense": returned / "evaluation/native-stage-arrays.npz",
        "traces": returned / "evaluation/traces.json",
        "r104_summary": returned / "evaluation/summary.json",
        "staging": returned / "staging.json",
        "qfl": returned / "source/scripts/quality_focal_r61.py",
        "replay": args.replay,
        "reference_manifest": args.reference / "manifest.json",
        "saved_suppression_competitors": args.output / "saved-suppression-competitors.json",
    }
    manifest = read(paths["reference_manifest"])
    for image, row in manifest["files"].items():
        paths["label/" + image] = args.reference / row["path"]
    return paths


def verify_inputs(args):
    paths = input_paths(args)
    need(sha(paths["checkpoint"]) == MODEL_SHA, "Supplied R104 checkpoint differs")
    need(sha(paths["dense"]) == DENSE_SHA, "Saved full dense arrays differ")
    need(sha(paths["qfl"]) == QFL_SHA, "Executed R104 QFL wrapper differs")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.native_root, text=True).strip()
    need(revision == NATIVE_COMMIT, "Native source revision differs")
    for name, expected in NATIVE_FILES.items():
        path = args.native_root / "ultralytics" / name
        need(sha(path) == expected, "Native source differs: " + name)
        paths["native/" + name] = path
    manifest, replay = read(paths["reference_manifest"]), read(paths["replay"])
    need("r111" in replay["gold"] and "r111" in replay["references"], "R111 replay missing")
    gold = replay["gold"]["r111"]
    need(set(gold) == set(manifest["files"]) and len(gold) == 20, "Reference cohort differs")
    for image, row in manifest["files"].items():
        need(sha(paths["label/" + image]) == row["sha256"], "Label bytes differ: " + image)
    return paths, manifest, replay


def prepare(args):
    need(not (args.output / "mechanism-freeze.json").exists(), "Existing freeze preserved")
    paths, manifest, replay = verify_inputs(args)
    gold = replay["gold"]["r111"]
    case_data = replay["references"]["r111"]["reference"]["one2one"]
    cases = {c["reference_id"]: c for c in case_data["cases"]}
    misses = sorted(k for k, c in cases.items() if not c["detected"])
    duplicate_rows = case_data["duplicate_owners"]
    owner_ids = sorted({k for row in duplicate_rows for k in row["matched_reference_owners"]})
    subject_ids = set(misses + owner_ids)
    suppression = read(paths["saved_suppression_competitors"])
    suppression_pairs = []
    for row in suppression["rows"]:
        chosen = [r for r in row["all_eligible_above_gate_native_records"] if r["is_frozen_selected_probe"]]
        need(len(chosen) == 1, "Suppression pair identity differs")
        pair = chosen[0]
        suppression_pairs.append({"reference_id": row["reference_id"], "image": row["reference_id"].split("/")[0],
            "eligible_anchor": pair["removed"]["anchor"], "competitor_anchor": pair["suppressor"]["anchor"],
            "eligible_probe_id": row["reference_id"] + ":miss:A" + str(pair["removed"]["anchor"]),
            "competitor_probe_id": row["reference_id"] + ":suppression_competitor:A" + str(pair["suppressor"]["anchor"]),
            "saved_pair_iou": pair["postclip_pair_iou"], "competitor_final_fate": pair["suppressor"]["final_fate"]})
    need([(p["reference_id"], p["eligible_anchor"], p["competitor_anchor"]) for p in suppression_pairs] ==
         [("new_000009/R057", 10328, 10168), ("new_000086/R057", 12383, 12384)], "Prospective two-pair amendment differs")
    images = sorted({k.split("/")[0] for k in subject_ids})
    traces = {r["image_id"]: r for r in read(paths["traces"]) if r["role"] == "reference" and r["head"] == "one2one"}
    probes, stages, controls, sources = [], [], [], {}
    with np.load(paths["dense"], allow_pickle=False) as arrays:
        for image in images:
            image_path = args.images / (image + ".png")
            need(sha(image_path) == manifest["files"][image]["image_sha256"], "Original image differs")
            paths["image/" + image] = image_path
            key = "reference/one2one/" + image
            decoded = arrays[key + "/decoded"]
            need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32, "Dense array contract differs")
            need(hashlib.sha256(decoded.tobytes()).hexdigest() == traces[image]["full_decoded_sha256"], "Dense image hash differs")
            scores = decoded[0, 4]
            ious = iou_matrix(original_boxes(decoded), gold[image])
            pool = set(arrays[key + "/pool_anchor_ids"].tolist())
            native = set(arrays[key + "/selected_anchor_ids"].tolist())
            final = set(replay["final_anchor_ids"]["reference"]["one2one"][image])
            sources[image] = {"trace": traces[image], "targets": len(gold[image])}

            def make_probe(ref_id, anchor, role):
                c = cases[ref_id]
                gi = c["reference_index"]
                return {"probe_id": ref_id + ":" + role + (":A" + str(anchor) if anchor is not None else ":no-eligible-anchor"),
                    "reference_id": ref_id, "reference_index": gi, "image": image, "role": role,
                    "anchor": anchor, "level": classifier_level(anchor), "known_corners": known(gold[image][gi]),
                    "bbox_xyxy": gold[image][gi]["bbox_xyxy"], "saved_detected": c["detected"],
                    "saved_score": float(scores[anchor]) if anchor is not None else None,
                    "saved_reference_iou": float(ious[anchor, gi]) if anchor is not None else None,
                    "saved_in_top300": anchor in pool if anchor is not None else None,
                    "saved_above_score_gate": bool(scores[anchor] > .25) if anchor is not None else None,
                    "saved_native_selected": anchor in native if anchor is not None else None,
                    "saved_final_selected": anchor in final if anchor is not None else None}

            for ref_id in [k for k in misses if k.startswith(image + "/")]:
                gi = cases[ref_id]["reference_index"]
                eligible = np.flatnonzero(ious[:, gi] >= .5).tolist()
                above = [a for a in eligible if scores[a] > .25]
                above_pool = [a for a in above if a in pool]
                final_eligible = [a for a in eligible if a in final]
                anchor = min(eligible, key=lambda a: (-float(scores[a]), a)) if eligible else None
                stage = ("no_eligible_dense_geometry" if not eligible else
                    "eligible_geometry_at_or_below_score_gate" if not above else
                    "top300_truncation" if not above_pool else
                    "postclip_suppression" if not final_eligible else "final_matching_conflict")
                probe = make_probe(ref_id, anchor, "miss")
                probes.append(probe)
                stages.append({**probe, "stage": stage, "maximum_dense_iou": float(ious[:, gi].max()),
                    "maximum_iou_anchor": int(ious[:, gi].argmax()), "eligible_dense_count": len(eligible),
                    "eligible_above_score_gate_count": len(above), "eligible_above_gate_top300_count": len(above_pool),
                    "eligible_native_count": len(set(eligible) & native), "eligible_final_count": len(final_eligible)})
            for pair in [p for p in suppression_pairs if p["image"] == image]:
                need(any(p["probe_id"] == pair["eligible_probe_id"] for p in probes), "Previously selected eligible probe differs")
                competitor = make_probe(pair["reference_id"], pair["competitor_anchor"], "suppression_competitor")
                need(competitor["saved_final_selected"] and not (competitor["saved_reference_iou"] >= .5), "Saved competitor fate differs")
                probes.append(competitor)
            for ref_id in [k for k in owner_ids if k.startswith(image + "/")]:
                probes.append(make_probe(ref_id, cases[ref_id]["anchor"], "duplicate_owner_match"))
                for row in duplicate_rows:
                    if row["image"] == image and ref_id in row["matched_reference_owners"]:
                        probes.append(make_probe(ref_id, row["anchor"], "duplicate_extra"))
            subjects = sorted((p for p in probes if p["image"] == image), key=lambda p: (p["reference_id"], p["role"]))
            target = subjects[0]
            target_box = target["bbox_xyxy"]
            tw, th = target_box[2] - target_box[0], target_box[3] - target_box[1]
            for kind in ("partial", "complete"):
                candidates = []
                for ref_id, c in cases.items():
                    if c["image"] != image or not c["detected"] or ref_id in subject_ids:
                        continue
                    g = gold[image][c["reference_index"]]
                    k = known(g)
                    if (k == 2) != (kind == "complete"):
                        continue
                    b = g["bbox_xyxy"]
                    cost = abs(math.log((b[2] - b[0]) / tw)) + abs(math.log((b[3] - b[1]) / th))
                    mismatch = target["level"] is not None and classifier_level(c["anchor"]) != target["level"]
                    candidates.append(((int(mismatch), abs(k - target["known_corners"]) if kind == "partial" else 0, cost, ref_id), ref_id))
                if not candidates:
                    controls.append({"image": image, "kind": kind, "selection_subject": target["probe_id"], "status": "no_available_detected_control"})
                    continue
                rank, ref_id = min(candidates)
                probe = make_probe(ref_id, cases[ref_id]["anchor"], kind + "_control")
                probes.append(probe)
                controls.append({"image": image, "kind": kind, "selection_subject": target["probe_id"],
                    "selected_probe": probe["probe_id"], "rank": list(rank), "level_match": rank[0] == 0 if target["level"] is not None else None, "status": "selected"})
    need(len({p["probe_id"] for p in probes}) == len(probes), "Duplicate probe identity")
    measured = [p for p in probes if p["anchor"] is not None]
    owner_counts = {image: len({p["reference_id"] for p in measured if p["image"] == image}) for image in images}
    budget = {"model_loads": 1, "model_forwards": len(images), "component_parameter_calls": 5 * sum(owner_counts.values()),
              "native_parameter_calls": len(images), "direct_logit_calls": len(images), "selected_jacobian_calls": len(measured),
              "optimizer_updates": 0, "EMA_updates": 0, "new_recognition_evaluations": 0, "BN_mode_sweeps": 0}
    cohort = {"schema": "r111-current-failure-cohort-v1", "images": images, "miss_ids": misses,
        "duplicate_owner_ids": owner_ids, "probes": probes, "residual_stages": stages,
        "controls": controls, "source_images": sources, "unique_reference_groups_per_image": owner_counts, "budget": budget}
    cohort["suppression_margin_pairs"] = suppression_pairs
    identity = {name: {"sha256": sha(p), "bytes": p.stat().st_size} for name, p in paths.items()}
    protocol = {"schema": "r111-current-failure-classifier-protocol-v1", "reference": "r111", "role": "reference", "head": "one2one",
        "checkpoint_sha256": MODEL_SHA, "native_commit": NATIVE_COMMIT, "sources": identity, "bounds": BOUNDS, "budget": budget,
        "selection": "All current supplied-primary misses; highest saved score among IoU>=0.50 anchors, lower anchor ID breaks exact score ties; retain absent eligible candidates. Every current duplicate extra and its matched representative. The two saved suppressors new9/A10168 and new86/A12384 were prospectively added before any model execution, paired with the existing R057 selected probes and using their same component groups. One detected partial and one complete control per image, excluding all subjects; compare to lowest stable subject ID, same level first, then partial known-corner-count distance, then sum absolute log-width/log-height ratios, then stable R ID. No replacement after gradients.",
        "input": "Exact original 1280x720 PNG; native LetterBox1280,auto=True,stride32,scaleup=False; BGR to RGB CHW FP32/255;1x3x736x1280; exact saved input hash. Current R111 labels transformed by +8 vertical pixels, then normalized to the padded tensor.",
        "model_mode": "Unfused model.eval(), all BatchNorm eval; one shared full-model forward with head.end2end=False returns raw branches, then decode raw one2one with head.end2end=True. Only the42 one2one classifier parameter tensors require gradients; feature tensors have no graph.",
        "objective": "Current R111 labels, fresh native PoseTaskAlignedAssigner at this fixed CPU state, beta2 QFL, unchanged unweighted target-score normalizer, class gain0.5, declared final branch coefficient0.9, batch multiplier1. This is a per-image development-label diagnostic, not a historical TRAIN update.",
        "partition": "Target-owned foreground; all other foreground; native-background anchors whose decoded clipped boxes have maximum IoU>=0.50 with target; native-background owned geometrically by another reference; remaining native-background. Geometric ownership uses greatest current CPU box IoU, then lowest R ID. These are geometric groups, not certified physical background. The probe's individual scalar derivative and native foreground/owner are recorded separately.",
        "parity_gate": "Before any gradient in each image: exact source/input hashes, full19320-anchor decoded coordinate/probability bounds, exact all-anchor score>0.25 mask, selected probes' IoU eligibility and top300 membership preserved. Report top300 overlap/order and CPU/GPU differences; do not claim bit equality. Any failure stops without relaxing tolerances.",
        "closure": "Five components independently differentiated per target group and compared against one independently differentiated native classifier gradient per image, reused across target groups; native scalar and direct QFL derivative checks; FP64 projections with closure envelopes.",
        "suppression_margin": "For the two prospectively selected pairs report current eligible-minus-suppressor logit margin and -(J_eligible-J_suppressor) dot G, with the same five components and closure envelope. Since sigmoid is monotonic this concerns score ordering, but the first-order direction does not establish a finite ranking reversal or detection recovery.",
        "restoration": "Restore all parameters,buffers,module modes,requires_grad flags,RNG and head shape/anchor/stride/end2end cache. No optimizer,EMA,finite step,score threshold change or loss treatment.",
        "runtime": {"torch": "2.14.1+cpu", "torchvision": "0.29.1+cpu", "ultralytics": "8.4.182", "threads": 2, "interop_threads": 1, "minimum_available_memory_bytes": 4 * 1024**3,
            "anticipated_image_loop_seconds": 120, "maximum_image_loop_seconds": 300, "time_guard": "Checked before and after each image; an in-flight native kernel is not interrupted."},
        "limits": ["Reused development photographs; no independent test.", "Single-image diagnostic classification objective; not the accumulated training gradient or AdamW response.", "Inference statistics only; native training-BN comparison is deferred.", "No geometry-eligible anchor means no substituted classifier probe.", "First-order shared-classifier projections do not establish a finite detection gain."]}
    save(args.output / "mechanism-cohort.json", cohort, True)
    save(args.output / "mechanism-protocol.json", protocol, True)
    freeze = {"schema": "r111-current-failure-freeze-v1", "runner_sha256": sha(__file__),
        "protocol_sha256": sha(args.output / "mechanism-protocol.json"), "cohort_sha256": sha(args.output / "mechanism-cohort.json"),
        "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model_loads": 0, "model_forwards": 0,
        "budget": budget, "prepared_before_any_current_model_execution": True}
    save(args.output / "mechanism-freeze.json", freeze, True)
    print(encode({"freeze": freeze, "stage_rows": stages, "controls": controls}).decode(), flush=True)


def memory():
    lines = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return {"available_bytes": int(lines["MemAvailable"].split()[0]) * 1024,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def rng_snapshot(torch):
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def rng_restore(torch, values):
    random.setstate(values[0]); np.random.set_state(values[1]); torch.set_rng_state(values[2])


def state_hash(model):
    h = hashlib.sha256()
    for kind, values in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, value in sorted(values):
            h.update(kind.encode() + name.encode() + array_sha(value.detach().cpu().numpy()).encode())
    return h.hexdigest()


def snapshot(model, torch):
    need(all(p.grad is None for p in model.parameters()), "Existing gradients not supported")
    head = model.model[-1]
    return {"state": {n: v.detach().clone() for n, v in model.state_dict().items()},
        "buffers": {n: v.detach().clone() for n, v in model.named_buffers()},
        "modes": {n: m.training for n, m in model.named_modules()}, "flags": {n: p.requires_grad for n, p in model.named_parameters()},
        "head_cache": {n: copy.deepcopy(getattr(head, n)) for n in ("anchors", "strides", "shape", "_end2end")}, "rng": rng_snapshot(torch)}


def restore(model, torch, state):
    model.load_state_dict(state["state"], strict=True)
    with torch.no_grad():
        for name, value in model.named_buffers(): value.copy_(state["buffers"][name])
    for name, module in model.named_modules(): module.training = state["modes"][name]
    for name, parameter in model.named_parameters(): parameter.requires_grad_(state["flags"][name]); parameter.grad = None
    for name, value in state["head_cache"].items(): setattr(model.model[-1], name, value)
    rng_restore(torch, state["rng"])
    need(all(torch.equal(v, state["state"][n]) for n, v in model.state_dict().items()), "Model state restoration differs")
    need(all(torch.equal(v, state["buffers"][n]) for n, v in model.named_buffers()), "Nonpersistent buffer restoration differs")
    need({n: m.training for n, m in model.named_modules()} == state["modes"], "Module modes not restored")
    need({n: p.requires_grad for n, p in model.named_parameters()} == state["flags"], "Gradient flags not restored")
    now, old = rng_snapshot(torch), state["rng"]
    need(now[0] == old[0] and now[1][0] == old[1][0] and np.array_equal(now[1][1], old[1][1])
         and now[1][2:] == old[1][2:] and torch.equal(now[2], old[2]), "RNG state not restored")
    need(all(p.grad is None for p in model.parameters()), "Gradient field changed")


def flatten(values, parameters, torch):
    need(all(v is None or bool(torch.isfinite(v).all()) for v in values), "Nonfinite derivative")
    return torch.cat([torch.zeros_like(p).flatten() if v is None else v.detach().flatten()
                      for p, v in zip(parameters, values)]).cpu().numpy().copy()


def dot(left, right):
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    products = left * right
    value = -float(products.sum(dtype=np.float64))
    bound = BOUNDS["dot_atol"] + BOUNDS["dot_epsilon64_multiplier"] * np.finfo(np.float64).eps * float(np.abs(products).sum())
    norm = float(np.linalg.norm(right))
    return {"negative_gradient_logit_direction": value, "reduction_bound": bound,
        "resolved_sign": 1 if value > bound else -1 if value < -bound else 0,
        "gradient_norm": norm, "direction_per_unit_gradient_norm": value / norm if norm else None}


def capture_loss(model, focal, torch):
    criterion = model.init_criterion()
    need(type(criterion).__name__ == "E2ELoss" and type(criterion.one2one).__name__ == "PoseLoss26", "Native criterion differs")
    criterion.updates = 199; criterion.o2m = criterion.decay(199); criterion.o2o = max(criterion.total - criterion.o2m, 0)
    need(criterion.o2o == .9 and criterion.o2m == .1 and criterion.one2one.hyp.cls == .5, "Loss scaling differs")
    branch, capture = criterion.one2one, {}
    need(branch.class_weights is None and type(branch.bce) is torch.nn.BCEWithLogitsLoss and branch.bce.reduction == "none", "Classification contract differs")
    def assignment(module, inputs, kwargs, result):
        need("assigned" not in capture, "Repeated assignment")
        capture["assigned"] = tuple(v.detach().clone() for v in result)
    class ObservedQFL(torch.nn.Module):
        def __init__(self, original): super().__init__(); self.original = original
        def forward(self, logits, targets):
            need("logits" not in capture, "Repeated classification")
            terms = focal.quality_focal_terms(logits, targets, 2, self.original(logits, targets))
            capture.update(logits=logits, targets=targets, qfl=terms)
            return terms
    handle = branch.assigner.register_forward_hook(assignment, with_kwargs=True)
    branch.bce = ObservedQFL(branch.bce)
    return criterion, capture, handle


def measure_image(args, image, model, torch, cv2, LetterBox, focal, references, cohort, arrays, counters):
    state = snapshot(model, torch); before = state_hash(model); handle = None
    started = time.perf_counter(); head = model.model[-1]
    try:
        need(memory()["available_bytes"] >= 4 * 1024**3, "Memory guard failed")
        model.eval()
        for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith("model.23.one2one_cv3."))
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        need(len(named) == 42, "Expected42 classifier parameter tensors")
        names, parameters = zip(*named)
        raster = cv2.imread(str(args.images / (image + ".png")))
        need(raster is not None and raster.shape == (720, 1280, 3), "Original raster differs")
        transformed = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)(image=raster)
        tensor = torch.from_numpy(np.ascontiguousarray(transformed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
        input_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        need(list(tensor.shape) == [1, 3, 736, 1280] and input_sha == cohort["source_images"][image]["trace"]["input_tensor_sha256"], "Saved preprocessed input differs")
        head.end2end = False
        _, raw = model(tensor)
        need(set(raw) == {"one2many", "one2one"} and raw["one2one"]["scores"].requires_grad, "Native raw output differs")
        need(all(not f.requires_grad and f.grad_fn is None for f in raw["one2one"]["feats"]), "Feature inputs retain unwanted graph")
        need(not raw["one2many"]["scores"].requires_grad and all(not m.training for m in model.modules()), "Frozen inference mode differs")
        head.end2end = True
        decoded = head._inference(raw["one2one"])
        current = decoded.detach().cpu().numpy().copy(); saved = arrays["reference/one2one/" + image + "/decoded"]
        need(current.shape == saved.shape == (1, 11, 19320) and np.isfinite(current).all(), "Decoded contract differs")
        coordinate = np.abs(current[:, [0,1,2,3,5,6,8,9], :] - saved[:, [0,1,2,3,5,6,8,9], :])
        probability = np.abs(current[:, [4,7,10], :] - saved[:, [4,7,10], :])
        need(float(coordinate.max()) <= BOUNDS["decoded_coordinate_atol_px"] and float(probability.max()) <= BOUNDS["decoded_probability_atol"], "Saved dense numerical parity gate failed")
        need(np.array_equal(current[0,4] > .25, saved[0,4] > .25), "Score-gate identities changed")
        with torch.no_grad():
            _, _, top = head.get_topk_index(decoded[:, 4:5].permute(0,2,1), 300)
        pool = top[0].cpu().tolist(); saved_pool = arrays["reference/one2one/" + image + "/pool_anchor_ids"].tolist()
        image_probes = [p for p in cohort["probes"] if p["image"] == image and p["anchor"] is not None]
        ious = iou_matrix(original_boxes(current), references)
        for p in image_probes:
            a, gi = p["anchor"], p["reference_index"]
            need(bool(ious[a,gi] >= .5) == bool(p["saved_reference_iou"] >= .5), "Probe IoU eligibility changed")
            need((a in pool) == p["saved_in_top300"], "Probe top300 membership changed")
        parity = {"input_sha256": input_sha, "coordinate_max_absolute_error_px": float(coordinate.max()),
            "probability_max_absolute_error": float(probability.max()), "top300_common_count": len(set(pool)&set(saved_pool)),
            "top300_order_exact": pool == saved_pool, "score_gate_mask_exact": True, "probe_eligibility_and_pool_membership_exact": True}
        save(args.output / (image + "-parity.json"), parity, True)
        # Only now, after inference parity, construct and differentiate the diagnostic loss.
        gboxes = np.asarray([r["bbox_xyxy"] for r in references], np.float64)
        gboxes[:,[1,3]] += 8
        xywh = np.concatenate(((gboxes[:,:2]+gboxes[:,2:])/2, gboxes[:,2:]-gboxes[:,:2]),1) / [1280,736,1280,736]
        points = np.asarray([r["keypoints"] for r in references], np.float64)
        points[:,:,0] /= 1280; points[:,:,1] = (points[:,:,1]+8)/736
        batch = {"img": tensor, "batch_idx": torch.zeros(len(references)), "cls": torch.zeros((len(references),1)),
                 "bboxes": torch.tensor(xywh,dtype=torch.float32), "keypoints": torch.tensor(points,dtype=torch.float32)}
        criterion, captured, handle = capture_loss(model, focal, torch)
        native_vector = criterion.one2one.loss(raw["one2one"], batch)[0]
        z, q, assignment = captured["logits"], captured["targets"], captured["assigned"]
        fg, owner = assignment[3].bool(), assignment[4].long()
        need(not q.requires_grad and torch.equal(q,assignment[2].to(q.dtype)) and bool((q[~fg] == 0).all()), "Detached targets differ")
        normalizer = q.sum().clamp(min=1); scale = criterion.o2o * criterion.one2one.hyp.cls / normalizer
        terms = captured["qfl"]; native_loss = criterion.o2o * native_vector[3]
        need(torch.allclose(native_loss,terms.sum()*scale,atol=BOUNDS["native_scalar_atol"],rtol=BOUNDS["native_scalar_rtol"]), "Native scalar differs")
        counters["native_parameter_calls"] += 1
        native_gradient = flatten(torch.autograd.grad(native_loss, parameters, retain_graph=True, allow_unused=True),parameters,torch)
        counters["direct_logit_calls"] += 1
        direct = torch.autograd.grad(native_loss,z,retain_graph=True)[0].detach().cpu().numpy().copy()
        za,qa = z.detach().cpu().numpy().copy(),q.cpu().numpy().copy()
        p64 = np.exp(-np.logaddexp(0.,-za.astype(np.float64))); delta=p64-qa
        analytic = float(scale) * delta * (delta**2 + 2*p64*(1-p64)*(np.logaddexp(0.,za.astype(np.float64))-qa.astype(np.float64)*za.astype(np.float64)))
        derivative_error=np.abs(direct-analytic); derivative_bound=BOUNDS["analytic_derivative_atol"]+BOUNDS["analytic_derivative_rtol"]*np.abs(analytic)
        need(np.all(derivative_error<=derivative_bound),"QFL direct derivative differs")
        geom = ious.argmax(1); best = ious.max(1); geom[best<.5] = -1
        geom_tensor = torch.tensor(geom,dtype=torch.long)[None]
        ref_ids = sorted({p["reference_id"] for p in image_probes}); component_vectors=[]; component_rows=[]; envelopes=[]
        for ref_id in ref_ids:
            gi=int(ref_id.rsplit('R',1)[1])-1
            masks=[fg&(owner==gi),fg&(owner!=gi),(~fg)&(geom_tensor==gi),(~fg)&(geom_tensor>=0)&(geom_tensor!=gi),(~fg)&(geom_tensor<0)]
            need(torch.equal(sum(mask.long() for mask in masks),torch.ones_like(owner)),"Classification partition not disjoint/complete")
            losses=[terms[mask].sum()*scale for mask in masks]
            need(torch.allclose(sum(losses),native_loss,atol=BOUNDS["native_scalar_atol"],rtol=BOUNDS["native_scalar_rtol"]),"Component scalar closure differs")
            vectors=[]
            for loss in losses:
                counters["component_parameter_calls"] += 1
                vectors.append(flatten(torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True),parameters,torch))
            vectors=np.stack(vectors); g=vectors.astype(np.float64)
            error=np.abs(native_gradient.astype(np.float64)-g.sum(0))
            bound=BOUNDS["gradient_closure_atol"]+BOUNDS["gradient_closure_operand_rtol"]*np.abs(g).sum(0)
            need(np.all(error<=bound),"Independent component gradient closure failed")
            component_vectors.append(vectors); envelopes.append(bound)
            component_rows.append({"reference_id":ref_id,"counts":dict(zip(GROUPS,[int(m.sum()) for m in masks])),
                "scalars":dict(zip(GROUPS,[float(l.detach()) for l in losses])),"gradient_closure_max_error":float(error.max()),
                "gradient_closure_max_fraction_of_envelope":float((error/bound).max()),
                "native_assigned_anchors":torch.where(fg[0]&(owner[0]==gi))[0].tolist()})
        records=[]; jacobians=[]
        for probe in image_probes:
            a=probe["anchor"]; idx=ref_ids.index(probe["reference_id"])
            counters["selected_jacobian_calls"]+=1
            jac=flatten(torch.autograd.grad(z[0,a,0],parameters,retain_graph=True,allow_unused=True),parameters,torch)
            jacobians.append(jac);j=jac.astype(np.float64); g=component_vectors[idx].astype(np.float64)
            a_local=float(direct[0,a,0]); baseline=dot(j,native_gradient); envelope=float(np.abs(j)@envelopes[idx])
            baseline["component_closure_projection_envelope"]=envelope
            baseline["sign_exceeds_component_closure_envelope"]=abs(baseline["negative_gradient_logit_direction"])>envelope+baseline["reduction_bound"]
            assigned_owner=int(owner[0,a]) if bool(fg[0,a]) else None
            own_request=1 if a_local<0 else -1 if a_local>0 else 0
            records.append({**probe,"native_foreground":bool(fg[0,a]),"native_owner_reference":image+f'/R{assigned_owner+1:03d}' if assigned_owner is not None else None,
                "native_owner_is_selected_reference":assigned_owner==probe["reference_index"] if assigned_owner is not None else False,
                "logit":float(za[0,a,0]),"probability":float(p64[0,a,0]),"quality_target":float(qa[0,a,0]),
                "direct_dloss_dlogit":a_local,"own_scalar_requested_direction":own_request,
                "own_scalar_projection":dot(j,a_local*j),"native_gradient_projection":baseline,
                "component_projections":{name:dot(j,v) for name,v in zip(GROUPS,g)},
                "native_direction_agrees_with_own_scalar":baseline["resolved_sign"]==own_request if own_request else None,
                "current_reference_iou":float(ious[a,probe["reference_index"]]),
                "current_geometric_owner_reference":image+f'/R{int(geom[a])+1:03d}' if geom[a]>=0 else None,
                "gradient_group_index":idx,"jacobian_index":len(jacobians)-1})
        need(all(parameter.grad is None for parameter in model.parameters()),"autograd.grad wrote parameter gradients")
        margins=[]
        for pair in [p for p in cohort['suppression_margin_pairs'] if p['image']==image]:
            er=next(r for r in records if r['probe_id']==pair['eligible_probe_id'])
            sr=next(r for r in records if r['probe_id']==pair['competitor_probe_id'])
            need(er['gradient_group_index']==sr['gradient_group_index'],'Pair component group differs')
            idx=er['gradient_group_index']
            j=jacobians[er['jacobian_index']].astype(np.float64)-jacobians[sr['jacobian_index']].astype(np.float64)
            report=dot(j,native_gradient); envelope=float(np.abs(j)@envelopes[idx])
            report['component_closure_projection_envelope']=envelope
            report['sign_exceeds_component_closure_envelope']=abs(report['negative_gradient_logit_direction'])>envelope+report['reduction_bound']
            margins.append({**pair,'eligible_minus_competitor_logit_margin':er['logit']-sr['logit'],
                'native_gradient_margin_direction':report,
                'component_margin_directions':{name:dot(j,v) for name,v in zip(GROUPS,component_vectors[idx])}})
        need(all(torch.equal(v,state['state'][n]) for n,v in model.state_dict().items()),"Frozen model parameters/buffers changed")
        raw_output={"decoded":current,"logits":za,"quality_targets":qa,"foreground":fg.cpu().numpy(),"native_owner":owner.cpu().numpy(),
            "geometric_owner":geom,"direct_logit_gradient":direct,"native_classifier_gradient":native_gradient,
            "component_classifier_gradients":np.stack(component_vectors),"selected_logit_jacobians":np.stack(jacobians),
            "reference_box_xyxy_input":gboxes,"reference_keypoints_input_normalized":points}
        need(all(np.isfinite(v).all() for v in raw_output.values()),"Nonfinite retained raw data")
        record={"image":image,"parity":parity,"elapsed_seconds":time.perf_counter()-started,"memory":memory(),
            "parameter_names":list(names),"parameter_shapes":[list(p.shape) for p in parameters],"classifier_parameter_count":int(native_gradient.size),
            "loss_scale":float(scale),"normalizer":float(normalizer),"raw_target_score_sum":float(q.sum()),"batch_multiplier":1,"class_gain":.5,"one2one_weight":.9,
            "classification_scalar":float(native_loss.detach()),"foreground_count":int(fg.sum()),"background_count":int((~fg).sum()),
            "components":list(GROUPS),"component_groups":component_rows,"probes":records,"suppression_margins":margins,"state_sha256_before":before,
            "direct_derivative_max_error":float(derivative_error.max()),"all_component_scalar_and_gradient_closures_passed":True}
    finally:
        if handle is not None:handle.remove()
        restore(model,torch,state)
    need(state_hash(model)==before,"Complete model state differs after restoration")
    record.update(state_sha256_after=state_hash(model),state_restored=True,buffers_modes_flags_rng_restored=True)
    return record,raw_output


def run(args):
    need(not (args.output/'mechanism-execution.json').exists(),"Existing execution preserved; no automatic retry")
    frozen=read(args.output/'mechanism-freeze.json'); protocol=read(args.output/'mechanism-protocol.json');cohort=read(args.output/'mechanism-cohort.json')
    need(sha(__file__)==frozen['runner_sha256'] and sha(args.output/'mechanism-protocol.json')==frozen['protocol_sha256'] and sha(args.output/'mechanism-cohort.json')==frozen['cohort_sha256'],"Frozen executable/protocol/cohort differs")
    paths,manifest,replay=verify_inputs(args)
    for image in cohort['images']:paths['image/'+image]=args.images/(image+'.png')
    need({n:{'sha256':sha(p),'bytes':p.stat().st_size} for n,p in paths.items()}==protocol['sources'],"Reverified source closure differs")
    counters={k:0 for k in cohort['budget']};phase={'name':'runtime_import','image':None};hooks=[];records=[];torch=None;outer_rng=None
    def progress(status,**extra):save(args.output/'mechanism-execution.json',{'status':status,'phase':phase,**counters,**extra})
    progress('running')
    try:
        import torch
        import cv2
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import BaseModel
        from ultralytics.data.augment import LetterBox
        sys.path.insert(0,str(args.r104_work/'return/source/scripts'))
        import quality_focal_r61 as focal
        need(torch.__version__=='2.14.1+cpu' and importlib.metadata.version('torchvision')=='0.29.1+cpu' and ultralytics.__version__=='8.4.182',"Pinned CPU runtime differs")
        need(Path(ultralytics.__file__).resolve().parent==(args.native_root/'ultralytics').resolve(),"Native package path differs")
        focal.verify_native_sources();outer_rng=rng_snapshot(torch)
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        random.seed(46);np.random.seed(46);torch.manual_seed(46)
        save(args.output/'mechanism-runtime.json',{'torch':torch.__version__,'torchvision':importlib.metadata.version('torchvision'),'numpy':np.__version__,
            'opencv_headless':importlib.metadata.version('opencv-python-headless'),'ultralytics':ultralytics.__version__,'python':sys.version.split()[0],
            'threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),'memory':memory()},True)
        def forward_started(module,inputs):
            if isinstance(module,BaseModel):
                need(phase['name']=='image_graph' and counters['model_forwards']<cohort['budget']['model_forwards'],"Unexpected model forward")
                counters['model_forwards']+=1;progress('running')
        hooks=[torch.nn.modules.module.register_module_forward_pre_hook(forward_started)]
        phase['name']='model_load';counters['model_loads']+=1;progress('running')
        model=YOLO(str(paths['checkpoint'])).model.float().cpu().eval()
        need(counters['model_forwards']==0,"Checkpoint loading executed a forward")
        model.args=get_cfg(overrides={**read(paths['staging'])['recipe']['settings'],'task':'pose','mode':'train','workers':0})
        head=model.model[-1]
        need(type(head).__name__=='Pose26' and head.nc==1 and head.reg_max==1 and list(head.kpt_shape)==[2,3],"Head architecture differs")
        need(sum(isinstance(m,torch.nn.BatchNorm2d) for m in model.modules())>10,"Unfused model required")
        image_loop_started=time.perf_counter()
        with np.load(paths['dense'],allow_pickle=False) as arrays:
            for image in cohort['images']:
                need(time.perf_counter()-image_loop_started<=protocol['runtime']['maximum_image_loop_seconds'],'Image-loop runtime guard failed')
                phase.update(name='image_graph',image=image);progress('running')
                print('Starting fixed inference-statistics diagnostic:',image,flush=True)
                record,raw=measure_image(args,image,model,torch,cv2,LetterBox,focal,replay['gold']['r111'][image],cohort,arrays,counters)
                np.savez_compressed(args.output/(image+'-mechanism.npz'),**raw)
                record['raw_sha256']=sha(args.output/(image+'-mechanism.npz'));save(args.output/(image+'-mechanism.json'),record,True)
                records.append(record);progress('running',completed_images=len(records))
                print('Completed',image,'probes',len(record['probes']),'seconds',round(record['elapsed_seconds'],3),flush=True)
                del raw;gc.collect()
                need(time.perf_counter()-image_loop_started<=protocol['runtime']['maximum_image_loop_seconds'],'Image-loop runtime guard failed')
        need(counters==cohort['budget'],"Actual model/derivative work differs from frozen budget")
        need(sha(paths['checkpoint'])==MODEL_SHA,"Checkpoint bytes changed")
        result={'schema':'r111-current-failure-classifier-results-v1','status':'completed','protocol_sha256':frozen['protocol_sha256'],
            'runner_sha256':frozen['runner_sha256'],'cohort_sha256':frozen['cohort_sha256'],'images':records,'counters':counters,
            'unmeasured_no_geometry_probes':[p for p in cohort['probes'] if p['anchor'] is None], 'automatic_promotion':False,'limits':protocol['limits']}
        save(args.output/'mechanism-results.json',result,True);progress('completed',completed_images=len(records))
    except BaseException as exc:
        progress('failed',completed_images=len(records),error_type=type(exc).__name__,error=str(exc));raise
    finally:
        for hook in hooks:hook.remove()
        if outer_rng is not None:rng_restore(torch,outer_rng)
    print('Completed current-case classifier diagnostic; no optimizer updates or changed predictions.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run'])
    for name in ('repo','images','r104-work','reference','replay','native-root','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    (prepare if args.action=='prepare' else run)(args)


if __name__=='__main__':main()
