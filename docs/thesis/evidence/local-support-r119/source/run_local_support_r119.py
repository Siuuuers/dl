#!/usr/bin/env python3
"""Test local earlier-frame support for frozen current proposals, without models."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

sys.dont_write_bytecode = True


class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "torchvision", "ultralytics"}:
            raise RuntimeError("Model import prohibited: " + fullname)


sys.meta_path.insert(0, NoModels())
import cv2
import numpy as np
from PIL import Image
import PIL


REFERENCE = "data/reviews/fronts-2026-12-03-r116/manifest.json"
REFERENCE_SHA = "db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d"
CUTOFF = "docs/thesis/evidence/temporal-support-r118/cutoff/details.json.gz"
CUTOFF_SHA = "77f1afe41164c7a70eb7b02cb72e4aa6312f86cd519a2e02401508d008558816"
NEIGHBOR = "docs/thesis/evidence/temporal-support-r118/neighbor"
SCORERS = ("scripts/review_cutoff_r118.py", "scripts/review_reference_replay_r116.py")
PROVENANCE = ("docs/thesis/evidence/local-support-r119/user-confirmation.json",
              "docs/thesis/evidence/local-support-r119/input-audit/audit.json")
PARAMETERS = {
    "current_pool": "all 1253 saved native one2one top300 rows passing strict p > .10, including six zero-area rows",
    "previous": "numeric t-1 only when present in the same available DEV run; four starts have no previous image",
    "previous_support": "unchanged saved baseline .25 final predictions only; no recursive support",
    "features": {"method": "Shi-Tomasi", "maxCorners": 40, "qualityLevel": .01,
                 "minDistance": 3, "blockSize": 3, "useHarrisDetector": False},
    "pixel_convention": "integer pixel centers 0..W-1 and 0..H-1; continuous closed prediction box bounds",
    "core_radius_px": 4,
    "guard_px": 2,
    "containment": "guarded integer envelope [floor(x-6),ceil(x+6)] by [floor(y-6),ceil(y+6)] fully inside image and relevant box",
    "guard_limit": "conservative derivative/interpolation endpoint guard; does not establish one physical surface or inspect every LK iteration",
    "lk": {"winSize": [9, 9], "maxLevel": 0, "maxCount": 30, "epsilon": .01,
           "minEigThreshold": 1e-4, "flags": "OPTFLOW_USE_INITIAL_FLOW", "threads": 1, "opencl": False},
    "initializations": ["zero_displacement", "immutable_R118_global_affine"],
    "reverse_initialization": "zero starts at tracked previous point; affine applies independent previous-to-current R118 transform to that point; never seed at original point",
    "point_pass": {"both_status": 1, "all_coordinates_finite": True, "guard_in_both_images": True,
                   "fb_error_max_px": 1., "ncc_min": .8, "patch_variance": "strictly positive in both images"},
    "ncc": "9x9 original grayscale patches sampled bilinearly into float32, centered correlation accumulated in float64",
    "hypothesis_selection": "if both pass and endpoints differ >2px exclude as ambiguous; if both pass and agree choose zero endpoint; if one passes choose it",
    "hypothesis_disagreement_px": 2.,
    "owner": "a previous final .25 box qualifies with at least two selected point correspondences whose source separation and mapped separation are each >=3px; exactly one qualifying previous anchor required",
    "owner_separation_px": 3.,
    "conditions": ["baseline_025", "positive_area_010", "local_gate"],
    "admission": "all native p>.25 rows retained; only supported positive-area .10<p<=.25 rows added, in unchanged native pool order",
    "suppression": "same-class stable descending original score/input order, strict box IoU>.50",
    "output_geometry": "only original current boxes, class, scores and predicted keypoints; no score boost, warp, corner fill, or high-score reranking",
    "same_image_check": {"image": "first sorted image with proposals", "points": "all unique selected current points",
                         "initialization": "zero", "minimum_both_status_points": 1,
                         "maximum_displacement_px": 1e-3, "maximum_fb_error_px": 1e-3,
                         "maximum_absolute_ncc_error_from_one": 1e-6,
                         "status_failures": "retained and counted; numerical assertions apply to both-status points"},
    "replay_tolerances": {"relative": 1e-12, "absolute": 1e-12},
}
LIMITS = [
    "Development-only exploratory replay after R118 outcomes were known; no independent-scene validation.",
    "Numeric adjacency does not verify frame interval or capture-session identity; gaps reset the analysis.",
    "The global-affine and zero initializations are motion hypotheses, not verified rack and held-object labels.",
    "A supported proposal has algorithmic local evidence, not verified physical cassette identity.",
    "Image texture features are not annotated pose corners; current model keypoints are never replaced.",
    "A guarded patch inside a rectangular proposal can still contain an occluder, reflection, or another surface.",
    "Thin fragments, poor texture, changed visibility, and inaccurate initial flow can cause abstention; abstention is not proof of absence.",
    "Two individually accepted correspondences do not establish a rigid transform; repeated texture can yield consistent wrong correspondences.",
    "The fine-resolution solver is deliberately bounded; it is not a broad test of every optical-flow method.",
    "Higher-confidence current proposals and their ranking are unchanged, so a weak proposal suppressed by a retained higher-scoring box can remain lost.",
    "No model loads, model forwards, optimizer updates, future-frame support, recursive history, or parameter sweeps.",
]
FIELDS = ("bbox_xyxy", "class_id", "confidence", "keypoints")


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def write(path, value):
    path = Path(path)
    need(not path.exists(), "Preserve existing output: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def verify(path, expected):
    actual = sha(path)
    need(actual == expected, "SHA256 differs: " + str(path))
    return actual


def utc():
    return datetime.now(timezone.utc).isoformat()


def native(row):
    return {key: row[key] for key in FIELDS}


def positive(row):
    x1, y1, x2, y2 = row["bbox_xyxy"]
    return x2 > x1 and y2 > y1


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    if intersection == 0:
        return 0.
    return intersection / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def suppress(rows):
    kept, events = [], []
    for index in sorted(range(len(rows)), key=lambda j: (-rows[j]["confidence"], j)):
        blocker = next((k for k in kept if rows[k]["class_id"] == rows[index]["class_id"]
                        and iou(rows[k]["bbox_xyxy"], rows[index]["bbox_xyxy"]) > .5), None)
        if blocker is None:
            kept.append(index)
        else:
            events.append({"input_index": index, "anchor_id": rows[index]["anchor_id"],
                           "suppressor_input_index": blocker, "suppressor_anchor_id": rows[blocker]["anchor_id"],
                           "iou": iou(rows[blocker]["bbox_xyxy"], rows[index]["bbox_xyxy"])})
    return [rows[i] for i in kept], events


def runtime():
    return {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            "pillow": PIL.__version__, "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest()}


def load_staged(path):
    staged = read(path)
    images = staged["images"]
    need(len(images) == 20, "Expected twenty images")
    total = Counter()
    for image, record in sorted(images.items()):
        need(record["width"] == 1280 and record["height"] == 720, "Unexpected image size")
        for name, cutoff in [("native_lower", .10), ("native_high", .25), ("final_high", .25)]:
            rows = record[name]
            total[name] += len(rows)
            need(len({r["anchor_id"] for r in rows}) == len(rows), "Duplicate native identity")
            for row in rows:
                need(set(row) == set(FIELDS) | {"anchor_id", "pool_index"}, "Unexpected candidate field")
                need(row["confidence"] > cutoff, "Saved confidence gate differs")
                need(np.isfinite(np.asarray(row["bbox_xyxy"]+sum(row["keypoints"], [])+[row["confidence"]])).all(), "Non-finite prediction")
        lower = record["native_lower"]
        need(record["native_high"] == [r for r in lower if r["confidence"] > .25], "High native subset differs")
        need([r["pool_index"] for r in lower] == sorted(r["pool_index"] for r in lower), "Native order differs")
        high_final, _ = suppress(record["native_high"])
        need(high_final == record["final_high"], "Baseline final suppression differs")
        total["degenerate_lower"] += sum(not positive(r) for r in lower)
        previous = f"new_{int(image[-6:])-1:06d}"
        total["unavailable_previous_images"] += previous not in images
    need(dict(total) == {"native_lower": 1253, "native_high": 771, "final_high": 671,
                         "degenerate_lower": 6, "unavailable_previous_images": 4}, "Candidate inventory differs: "+str(total))
    return staged


def hashes_for_freeze(args, staged):
    inputs = {"candidate_sha256": sha(args.candidates), "cutoff_details_sha256": verify(args.repo/CUTOFF, CUTOFF_SHA),
              "images": {}, "registrations": {}, "reference_files": {}, "source_files": {}, "provenance_files": {}}
    source = read(args.repo/CUTOFF)
    for image, record in sorted(staged["images"].items()):
        for name, source_name, row_key, anchor_key in [
            ("native_lower", "lower_010", "native_predictions", "native_anchor_ids"),
            ("native_high", "baseline_025", "native_predictions", "native_anchor_ids"),
            ("final_high", "baseline_025", "predictions", "final_anchor_ids")]:
            need([native(r) for r in record[name]] == source[source_name][row_key][image], "Staged prediction differs")
            need([r["anchor_id"] for r in record[name]] == source[source_name][anchor_key][image], "Staged anchor differs")
        image_path = args.images/(image+".png")
        inputs["images"][image] = verify(image_path, record["image_sha256"])
        previous = f"new_{int(image[-6:])-1:06d}"
        if previous in staged["images"]:
            for a, b in [(image, previous), (previous, image)]:
                relative = NEIGHBOR+f"/registration/{a}--{b}.json"
                inputs["registrations"][relative] = sha(args.repo/relative)
    verify(args.repo/REFERENCE, REFERENCE_SHA)
    inputs["reference_files"][REFERENCE] = REFERENCE_SHA
    manifest = read(args.repo/REFERENCE)
    for record in manifest["files"].values():
        relative = str(Path(REFERENCE).parent/record["path"])
        inputs["reference_files"][relative] = verify(args.repo/relative, record["sha256"])
    for relative in SCORERS:
        inputs["source_files"][relative] = sha(args.repo/relative)
    for relative in PROVENANCE:
        inputs["provenance_files"][relative] = sha(args.repo/relative)
    return inputs


def freeze(args):
    need(not (args.output/"protocol.json").exists(), "Existing protocol is preserved")
    staged = load_staged(args.candidates)
    need(args.candidate_sha and sha(args.candidates) == args.candidate_sha, "Supply verified staged candidate SHA256")
    protocol = {"schema": "local-support-r119-protocol-v1", "frozen_utc": utc(), "parameters": PARAMETERS,
                "script_sha256": sha(__file__), "runtime": runtime(), "inputs": hashes_for_freeze(args, staged),
                "source_base_commit": "f95c8ad724f9ad3e0b2763cf9174766a1ac07fa9",
                "prior_knowledge": "User motion/output facts, the candidate cohort audit, R118 cutoff results and global ORB/affine observations were known before LK; local LK outcomes were not run before this freeze",
                "phase_order": "label-free candidate extraction/support saved and hashed before importing scorer or parsing reference labels; reference bytes are hash-verified only before execution",
                "policy_goal": "selective weak admission versus broad .10 admission; baseline extras cannot be removed by design",
                "conditions": {"baseline_025": {"expected_fn": 10, "expected_duplicate_fp": 0, "expected_other_fp": 15},
                               "positive_area_010": {"expected_fn": 4, "expected_duplicate_fp": 7, "expected_other_fp": 125},
                               "local_gate": "unknown; no target metric or adoption requirement"}, "limits": LIMITS}
    write(args.output/"protocol.json", protocol)
    (args.output/"source").mkdir(exist_ok=True)
    shutil.copyfile(__file__, args.output/"source"/Path(__file__).name)
    for relative in SCORERS:
        shutil.copyfile(args.repo/relative, args.output/"source"/Path(relative).name)
    print(json.dumps({"status": "frozen_without_LK_execution", "protocol_sha256": sha(args.output/"protocol.json"),
                      "source_sha256": protocol["script_sha256"]}, indent=2))


def guarded_bounds(point):
    if not np.isfinite(point).all():
        return None
    x, y = map(float, point)
    return [math.floor(x-6), math.floor(y-6), math.ceil(x+6), math.ceil(y+6)]


def contained(point, box):
    b = guarded_bounds(point)
    return b is not None and b[0] >= box[0] and b[1] >= box[1] and b[2] <= box[2] and b[3] <= box[3]


def image_box(gray):
    return [0, 0, gray.shape[1]-1, gray.shape[0]-1]


def feature_points(gray, prediction):
    if not positive(prediction):
        return np.empty((0, 2), np.float32), "degenerate_current_box"
    box = prediction["bbox_xyxy"]
    left = max(6, math.ceil(box[0]+6))
    top = max(6, math.ceil(box[1]+6))
    right = min(gray.shape[1]-7, math.floor(box[2]-6))
    bottom = min(gray.shape[0]-7, math.floor(box[3]-6))
    if right < left or bottom < top:
        return np.empty((0, 2), np.float32), "guarded_interior_empty"
    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[top:bottom+1, left:right+1] = 255
    found = cv2.goodFeaturesToTrack(gray, maxCorners=40, qualityLevel=.01, minDistance=3,
                                   mask=mask, blockSize=3, useHarrisDetector=False)
    points = np.empty((0, 2), np.float32) if found is None else found.reshape(-1, 2).astype(np.float32)
    need(all(contained(p, box) and contained(p, image_box(gray)) for p in points), "Feature outside guarded proposal")
    return points, "selected" if len(points) else "no_trackable_features"


def apply_affine(points, matrix):
    return (np.asarray(points, np.float64)@np.asarray(matrix, np.float64)[:, :2].T+
            np.asarray(matrix, np.float64)[:, 2]).astype(np.float32)


def patch(gray, center):
    return cv2.getRectSubPix(gray, (9, 9), tuple(map(float, center)), patchType=cv2.CV_32F).astype(np.float64)


def ncc(first, second):
    a, b = first-first.mean(), second-second.mean()
    va, vb = float(np.mean(a*a)), float(np.mean(b*b))
    if not (va > 0 and vb > 0):
        return np.nan, va, vb
    return float(np.sum(a*b)/math.sqrt(float(np.sum(a*a)*np.sum(b*b)))), va, vb


def track_points(current, previous, points, forward_matrix=None, reverse_matrix=None):
    n = len(points)
    data = {"initial_previous_xy": np.full((n, 2), np.nan, np.float32),
            "previous_xy": np.full((n, 2), np.nan, np.float32),
            "initial_back_xy": np.full((n, 2), np.nan, np.float32),
            "back_xy": np.full((n, 2), np.nan, np.float32),
            "forward_status": np.full(n, -1, np.int8), "backward_status": np.full(n, -1, np.int8),
            "forward_lk_error": np.full(n, np.nan, np.float32), "backward_lk_error": np.full(n, np.nan, np.float32),
            "fb_error_px": np.full(n, np.nan, np.float64), "ncc": np.full(n, np.nan, np.float64),
            "current_patch_variance": np.full(n, np.nan, np.float64), "previous_patch_variance": np.full(n, np.nan, np.float64),
            "finite_coordinates": np.zeros(n, bool), "guard_inside_images": np.zeros(n, bool),
            "passed": np.zeros(n, bool)}
    if not n:
        return data
    initial = points.copy() if forward_matrix is None else apply_affine(points, forward_matrix)
    data["initial_previous_xy"] = initial.copy()
    valid_initial = np.isfinite(initial).all(axis=1)
    ids = np.flatnonzero(valid_initial)
    if not len(ids):
        return data
    options = dict(winSize=(9, 9), maxLevel=0, criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS, 30, .01),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-4)
    q, ok, err = cv2.calcOpticalFlowPyrLK(current, previous, points[ids].reshape(-1, 1, 2),
                                         initial[ids].copy().reshape(-1, 1, 2), **options)
    data["previous_xy"][ids] = q.reshape(-1, 2)
    data["forward_status"][ids] = ok.reshape(-1).astype(np.int8)
    # OpenCV does not define the error for failed points.
    success_ids = ids[ok.reshape(-1).astype(bool)]
    data["forward_lk_error"][success_ids] = err.reshape(-1)[ok.reshape(-1).astype(bool)]
    q_all = data["previous_xy"]
    reverse_ids = np.flatnonzero((data["forward_status"] == 1)&np.isfinite(q_all).all(axis=1))
    if len(reverse_ids):
        back_initial = q_all[reverse_ids].copy() if reverse_matrix is None else apply_affine(q_all[reverse_ids], reverse_matrix)
        data["initial_back_xy"][reverse_ids] = back_initial
        good = np.isfinite(back_initial).all(axis=1)
        reverse_ids, back_initial = reverse_ids[good], back_initial[good]
        if len(reverse_ids):
            back, ok_back, err_back = cv2.calcOpticalFlowPyrLK(previous, current, q_all[reverse_ids].copy().reshape(-1, 1, 2),
                                                             back_initial.copy().reshape(-1, 1, 2), **options)
            data["back_xy"][reverse_ids] = back.reshape(-1, 2)
            data["backward_status"][reverse_ids] = ok_back.reshape(-1).astype(np.int8)
            good_ids = reverse_ids[ok_back.reshape(-1).astype(bool)]
            data["backward_lk_error"][good_ids] = err_back.reshape(-1)[ok_back.reshape(-1).astype(bool)]
    data["finite_coordinates"] = np.isfinite(points).all(axis=1)&np.isfinite(data["initial_previous_xy"]).all(axis=1)&np.isfinite(q_all).all(axis=1)&np.isfinite(data["initial_back_xy"]).all(axis=1)&np.isfinite(data["back_xy"]).all(axis=1)
    for i in range(n):
        if not data["finite_coordinates"][i]:
            continue
        data["fb_error_px"][i] = float(np.linalg.norm(data["back_xy"][i].astype(float)-points[i]))
        guard = contained(points[i], image_box(current)) and contained(q_all[i], image_box(previous)) and contained(data["back_xy"][i], image_box(current))
        data["guard_inside_images"][i] = guard
        if guard:
            value, va, vb = ncc(patch(current, points[i]), patch(previous, q_all[i]))
            data["ncc"][i], data["current_patch_variance"][i], data["previous_patch_variance"][i] = value, va, vb
        data["passed"][i] = bool(data["forward_status"][i] == 1 and data["backward_status"][i] == 1 and guard
                                  and data["fb_error_px"][i] <= 1 and np.isfinite(data["ncc"][i]) and data["ncc"][i] >= .8)
    return data


def point_selection(zero, affine):
    n = len(zero["passed"])
    both = zero["passed"]&affine["passed"]
    distance = np.full(n, np.nan, float)
    finite = np.isfinite(zero["previous_xy"]).all(axis=1)&np.isfinite(affine["previous_xy"]).all(axis=1)
    distance[finite] = np.linalg.norm(zero["previous_xy"][finite].astype(float)-affine["previous_xy"][finite], axis=1)
    ambiguous = both&(distance > 2)
    selected = np.zeros(n, np.int8)
    selected[zero["passed"]&~ambiguous] = 1
    selected[affine["passed"]&~zero["passed"]] = 2
    coords = np.full((n, 2), np.nan, np.float32)
    coords[selected == 1] = zero["previous_xy"][selected == 1]
    coords[selected == 2] = affine["previous_xy"][selected == 2]
    return {"selected_hypothesis": selected, "selected_previous_xy": coords,
            "hypothesis_distance_px": distance, "ambiguous_point": ambiguous}


def owners(points, selection, previous_rows, current_class):
    records = []
    selected = selection["selected_hypothesis"] != 0
    mapped = selection["selected_previous_xy"]
    for prior in previous_rows:
        if prior["class_id"] != current_class:
            continue
        ids = [i for i in np.flatnonzero(selected).tolist() if contained(mapped[i], prior["bbox_xyxy"])]
        if not ids:
            continue
        witness, max_source, max_mapped = None, 0., 0.
        for a, i in enumerate(ids):
            for j in ids[a+1:]:
                source_distance = float(np.linalg.norm(points[i].astype(float)-points[j]))
                mapped_distance = float(np.linalg.norm(mapped[i].astype(float)-mapped[j]))
                max_source, max_mapped = max(max_source, source_distance), max(max_mapped, mapped_distance)
                if witness is None and source_distance >= 3 and mapped_distance >= 3:
                    witness = {"source_point_indices": [i, j], "source_separation_px": source_distance,
                               "mapped_separation_px": mapped_distance}
        records.append({"previous_anchor_id": prior["anchor_id"], "previous_pool_index": prior["pool_index"],
                        "previous_confidence": prior["confidence"], "previous_bbox_xyxy": prior["bbox_xyxy"],
                        "contained_point_indices": ids, "point_count": len(ids), "qualified": witness is not None,
                        "separation_witness": witness, "maximum_source_pair_distance_px": max_source,
                        "maximum_mapped_pair_distance_px": max_mapped})
    return records


def same_image_check(gray, points):
    points = np.unique(np.asarray(points, np.float32).reshape(-1, 2), axis=0)
    need(len(points) > 0, "Same-image execution check has no selected points")
    tracked = track_points(gray, gray, points)
    valid = (tracked["forward_status"] == 1)&(tracked["backward_status"] == 1)
    need(valid.sum() >= 1, "Same-image execution check has no both-status points")
    displacement = np.linalg.norm(tracked["previous_xy"][valid].astype(float)-points[valid], axis=1)
    need(tracked["finite_coordinates"][valid].all() and tracked["guard_inside_images"][valid].all(), "Same-image check has invalid coordinates/guard")
    need(np.isfinite(tracked["ncc"][valid]).all(), "Same-image NCC unavailable")
    need(float(displacement.max()) <= 1e-3 and float(tracked["fb_error_px"][valid].max()) <= 1e-3, "Same-image displacement/FB tolerance failed")
    need(float(np.abs(tracked["ncc"][valid]-1).max()) <= 1e-6, "Same-image NCC tolerance failed")
    return {"passed": True, "selected_unique_points": len(points), "both_status_points": int(valid.sum()),
            "status_failures": int((~valid).sum()), "max_displacement_px": float(displacement.max()),
            "max_fb_error_px": float(tracked["fb_error_px"][valid].max()),
            "max_absolute_ncc_error": float(np.abs(tracked["ncc"][valid]-1).max())}, points, tracked


def array_manifest(arrays):
    return {name: {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
            for name, a in sorted(arrays.items())}


def save_npz(path, arrays):
    need(not path.exists(), "Preserve existing arrays")
    np.savez_compressed(path, **arrays)


def support_phase(args, staged):
    gray, features = {}, {}
    image_names = sorted(staged["images"])
    for image in image_names:
        rgb = np.asarray(Image.open(args.images/(image+".png")).convert("RGB"))
        gray[image] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        features[image] = [feature_points(gray[image], row) for row in staged["images"][image]["native_lower"]]
    check_image = next(image for image in image_names if staged["images"][image]["native_lower"])
    check_points = np.concatenate([p for p, _ in features[check_image]], axis=0)
    check, check_points, check_arrays = same_image_check(gray[check_image], check_points)
    check["image"] = check_image
    check_arrays = {"source_xy": check_points, **check_arrays}
    save_npz(args.output/"same-image-check.npz", check_arrays)
    write(args.output/"same-image-check.json", {**check, "arrays": array_manifest(check_arrays),
          "npz_sha256": sha(args.output/"same-image-check.npz"), "tolerances": PARAMETERS["same_image_check"]})
    pieces, records, offset = {}, [], 0
    for image_index, image in enumerate(image_names):
        previous = f"new_{int(image[-6:])-1:06d}"
        available = previous in staged["images"]
        forward = reverse = None
        if available:
            forward = read(args.repo/NEIGHBOR/"registration"/f"{image}--{previous}.json")["matrix_source_to_target"]
            reverse = read(args.repo/NEIGHBOR/"registration"/f"{previous}--{image}.json")["matrix_source_to_target"]
            need(forward is not None and reverse is not None, "Frozen affine unavailable; retain failure rather than alter method")
        for index, (row, (points, feature_status)) in enumerate(zip(staged["images"][image]["native_lower"], features[image])):
            n = len(points)
            zero = track_points(gray[image], gray[previous], points) if available else track_points(gray[image], gray[image], points[:0])
            affine = track_points(gray[image], gray[previous], points, forward, reverse) if available else track_points(gray[image], gray[image], points[:0])
            if not available:
                # Preserve selected source points but do not execute flow for unavailable history.
                for group in [zero, affine]:
                    for key, value in group.items():
                        shape = (n, *value.shape[1:])
                        fill = False if value.dtype == bool else -1 if key.endswith("status") else np.nan
                        group[key] = np.full(shape, fill, dtype=value.dtype)
            selection = point_selection(zero, affine)
            owner_rows = owners(points, selection, staged["images"][previous]["final_high"], row["class_id"]) if available else []
            qualified = [r for r in owner_rows if r["qualified"]]
            supported = len(qualified) == 1
            status = ("degenerate_current_box" if not positive(row) else "previous_unavailable" if not available
                      else feature_status if not n else "multiple_qualifying_previous_owners" if len(qualified) > 1
                      else "supported" if supported else "no_qualifying_previous_owner")
            record = {"candidate_index": len(records), "image": image, "previous_image": previous if available else None,
                      "native_lower_index": index, **row, "positive_area": positive(row), "high_native": row["confidence"] > .25,
                      "feature_status": feature_status, "support_status": status, "supported": supported,
                      "point_offset": offset, "point_count": n, "zero_pass_points": int(zero["passed"].sum()),
                      "affine_pass_points": int(affine["passed"].sum()), "ambiguous_points": int(selection["ambiguous_point"].sum()),
                      "selected_points": int((selection["selected_hypothesis"] != 0).sum()),
                      "zero_guard_valid_points": int(zero["guard_inside_images"].sum()),
                      "affine_guard_valid_points": int(affine["guard_inside_images"].sum()),
                      "previous_owner_candidates": owner_rows,
                      "qualifying_previous_anchors": [r["previous_anchor_id"] for r in qualified],
                      "admitted_by_local_gate": row["confidence"] > .25 or (positive(row) and supported),
                      "identity_verified": False}
            local_arrays = {"source_xy": points, **selection,
                            **{"zero_"+k: v for k, v in zero.items()}, **{"affine_"+k: v for k, v in affine.items()}}
            for key, value in local_arrays.items():
                pieces.setdefault(key, []).append(value)
            records.append(record)
            offset += n
        print(json.dumps({"phase": "label_free_support", "image": image, "images_done": image_index+1,
                          "candidate_records": len(records)}), flush=True)
    arrays = {key: np.concatenate(value, axis=0) for key, value in pieces.items()}
    save_npz(args.output/"support-arrays.npz", arrays)
    write(args.output/"support-records.json.gz", {"schema": "local-support-r119-records-v1", "records": records,
          "array_schema": {"selected_hypothesis": "0=none,1=zero,2=affine", "status": "-1=not attempted,0=LK failure,1=LK success",
                           "missing_float": "NaN retained in NPZ, never an accepted value", "lk_error": "OpenCV mean L1 patch error, defined only for status=1",
                           "offsets": "Each candidate point_offset/point_count indexes every array"}})
    status_counts = dict(Counter(r["support_status"] for r in records))
    seal = {"schema": "local-support-r119-seal-v1", "sealed_utc": utc(), "reference_labels_parsed": False,
            "reference_bytes_verified_only": True,
            "scorer_imported": False, "candidate_records": len(records), "point_records": offset,
            "candidate_source_sha256": sha(args.candidates), "support_records_sha256": sha(args.output/"support-records.json.gz"),
            "support_arrays_sha256": sha(args.output/"support-arrays.npz"), "arrays": array_manifest(arrays),
            "support_status_counts": status_counts, "feature_status_counts": dict(Counter(r["feature_status"] for r in records)),
            "same_image_check_sha256": sha(args.output/"same-image-check.json"), "model_imports": []}
    write(args.output/"support-seal.json", seal)
    return records, seal


def score_phase(args, staged, records, seal):
    # Reference interpretation begins only after the label-free outputs are sealed.
    verify(args.output/"support-records.json.gz", seal["support_records_sha256"])
    verify(args.output/"support-arrays.npz", seal["support_arrays_sha256"])
    import review_cutoff_r118 as evaluator
    scalar = evaluator.scalar
    _, gold, _, label_receipts = scalar.load_reference(args.repo/REFERENCE, REFERENCE_SHA)
    previous = read(args.repo/CUTOFF)
    indexed = {(r["image"], r["anchor_id"]): r for r in records}
    results = {}
    for name in PARAMETERS["conditions"]:
        condition = {"native_predictions": {}, "native_anchor_ids": {}, "predictions": {}, "final_anchor_ids": {}, "suppression": {}}
        for image, meta in sorted(staged["images"].items()):
            if name == "baseline_025":
                rows = meta["native_high"]
            elif name == "positive_area_010":
                rows = [r for r in meta["native_lower"] if positive(r)]
            else:
                rows = [r for r in meta["native_lower"] if indexed[(image, r["anchor_id"])]["admitted_by_local_gate"]]
            final, events = suppress(rows)
            condition["native_predictions"][image] = [native(r) for r in rows]
            condition["native_anchor_ids"][image] = [r["anchor_id"] for r in rows]
            condition["predictions"][image] = [native(r) for r in final]
            condition["final_anchor_ids"][image] = [r["anchor_id"] for r in final]
            condition["suppression"][image] = events
            if name == "baseline_025":
                need(final == meta["final_high"], "Baseline final parity failed")
            if name == "local_gate":
                need([r for r in final if r["confidence"] > .25] == meta["final_high"], "High-score final output changed")
        measurement, evaluation = evaluator.evaluate(gold, condition["predictions"], condition["final_anchor_ids"])
        condition.update({"measurement": measurement, "evaluation": evaluation})
        results[name] = condition
    for key in ["native_predictions", "native_anchor_ids", "predictions", "final_anchor_ids"]:
        need(results["baseline_025"][key] == previous["baseline_025"][key], "Published baseline output changed: "+key)
    for name, expected in [("baseline_025", (10, 0, 15)), ("positive_area_010", (4, 7, 125))]:
        d = results[name]["measurement"]["detection"]
        need((d["fn"], d["duplicate_fp"], d["other_fp"]) == expected, "Fixed control outcome differs: "+name)
    before = {r["reference_id"]: r for r in results["baseline_025"]["evaluation"]["cases"]}
    after = {r["reference_id"]: r for r in results["local_gate"]["evaluation"]["cases"]}
    for key, row in before.items():
        if row["detected"]:
            need(after[key]["detected"] and after[key]["anchor"] == row["anchor"], "Original matched anchor changed")
    changed = {"gained": [k for k in before if not before[k]["detected"] and after[k]["detected"]],
               "lost": [k for k in before if before[k]["detected"] and not after[k]["detected"]]}
    extras_before = {(r["image"], r["anchor"]): r for r in results["baseline_025"]["evaluation"]["unmatched"]}
    extras_after = {(r["image"], r["anchor"]): r for r in results["local_gate"]["evaluation"]["unmatched"]}
    changed["added_extra_anchors"] = [list(k) for k in sorted(extras_after.keys()-extras_before.keys())]
    changed["removed_extra_anchors"] = [list(k) for k in sorted(extras_before.keys()-extras_after.keys())]
    changed["existing_extra_subtype_changes"] = [{"image": k[0], "anchor": k[1],
        "before": extras_before[k]["category"], "after": extras_after[k]["category"]}
        for k in sorted(extras_before.keys()&extras_after.keys()) if extras_before[k]["category"] != extras_after[k]["category"]]
    need(extras_before.keys() <= extras_after.keys(), "Existing baseline extra was removed")
    write(args.output/"outcomes.json.gz", results)
    write(args.output/"reference-scoring.json", {"started_after_support_seal": True, "support_seal_sha256": sha(args.output/"support-seal.json"),
          "reference_sha256": REFERENCE_SHA, "label_receipts": label_receipts, "changes_from_baseline": changed,
          "baseline_high_predictions_and_matched_anchors_unchanged": True})
    weak = [r for r in records if not r["high_native"]]
    summary = {"schema": "local-support-r119-summary-v1", "conditions": {n: r["measurement"] for n, r in results.items()},
               "support": {"all_native_records": len(records), "weak_native_records": len(weak),
                           "weak_supported": sum(r["supported"] for r in weak),
                           "weak_admitted_before_NMS": sum(r["admitted_by_local_gate"] for r in weak),
                           "status_counts_all": dict(Counter(r["support_status"] for r in records)),
                           "status_counts_weak": dict(Counter(r["support_status"] for r in weak)),
                           "feature_status_all": dict(Counter(r["feature_status"] for r in records)),
                           "feature_status_weak": dict(Counter(r["feature_status"] for r in weak))},
               "changes_from_baseline": changed, "new_model_loads": 0, "new_model_forwards": 0, "new_training_runs": 0,
               "automatic_adoption": False, "identity_claim": "algorithmic support only; no physical identity independently verified",
               "limits": LIMITS}
    write(args.output/"summary.json", summary)
    return summary


def run(args):
    protocol_path = args.output/"protocol.json"
    need(args.protocol_sha and sha(protocol_path) == args.protocol_sha, "Supply frozen protocol SHA256")
    protocol = read(protocol_path)
    need(protocol["parameters"] == PARAMETERS and protocol["runtime"] == runtime(), "Parameters/runtime differ from freeze")
    verify(__file__, protocol["script_sha256"])
    verify(args.output/"source"/Path(__file__).name, protocol["script_sha256"])
    need(not (args.output/"receipt.json").exists() and not (args.output/"execution-start.json").exists(), "Existing execution is preserved")
    inputs = protocol["inputs"]
    verify(args.candidates, inputs["candidate_sha256"])
    verify(args.repo/CUTOFF, inputs["cutoff_details_sha256"])
    for image, expected in inputs["images"].items():
        verify(args.images/(image+".png"), expected)
    for group in ["registrations", "reference_files", "source_files", "provenance_files"]:
        for relative, expected in inputs[group].items():
            verify(args.repo/relative, expected)
    staged = load_staged(args.candidates)
    write(args.output/"execution-start.json", {"started_utc": utc(), "protocol_sha256": args.protocol_sha,
          "source_sha256": protocol["script_sha256"], "candidate_sha256": inputs["candidate_sha256"]})
    began = time.perf_counter()
    records, seal = support_phase(args, staged)
    support_seconds = time.perf_counter()-began
    summary = score_phase(args, staged, records, seal)
    forbidden = [name for name in sys.modules if name.split(".")[0] in {"torch", "torchvision", "ultralytics"}]
    need(not forbidden, "Model module present")
    paths = {str(p.relative_to(args.output)): {"bytes": p.stat().st_size, "sha256": sha(p)}
             for p in sorted(args.output.rglob("*")) if p.is_file() and p.name != "receipt.json"}
    write(args.output/"receipt.json", {"schema": "local-support-r119-receipt-v1", "completed_utc": utc(),
          "source_sha256": protocol["script_sha256"], "protocol_sha256": args.protocol_sha,
          "support_execution_seconds": support_seconds, "total_execution_seconds": time.perf_counter()-began,
          "files": paths, "forbidden_model_modules": forbidden, "input_hashes_verified": True,
          "support_sealed_before_reference_scoring": True, "automatic_adoption": False})
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"docs/thesis/evidence/local-support-r119")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--candidate-sha")
    parser.add_argument("--protocol-sha")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(0)
    if args.freeze:
        freeze(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
