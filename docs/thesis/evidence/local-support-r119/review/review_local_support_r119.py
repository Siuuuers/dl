#!/usr/bin/env python3
"""Independent review of retained R119 arrays; never execute a tracker or model.

The reviewer shares only image decoding, grayscale conversion and float32
bilinear patch sampling with the producer.  It does not import the producer or
any previous project evaluator.  All decisions, suppression and reference
scoring below are independently reconstructed from retained raw coordinates.
"""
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
import shutil
import sys

sys.dont_write_bytecode = True
PROHIBITED_MODULES = {
    "torch", "torchvision", "ultralytics", "run_local_support_r119",
    "review_cutoff_r118", "review_reference_replay_r116",
}


class ImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in PROHIBITED_MODULES:
            raise RuntimeError("Review must not import " + fullname)


sys.meta_path.insert(0, ImportGuard())
import cv2
import numpy as np
from PIL import Image

BLOCKED_CALLS = Counter()


def prohibited_call(name):
    def blocked(*args, **kwargs):
        BLOCKED_CALLS[name] += 1
        raise RuntimeError("Review must not execute " + name)
    return blocked


for _name in ("calcOpticalFlowPyrLK", "goodFeaturesToTrack", "estimateAffine2D",
              "estimateAffinePartial2D", "findHomography", "calcOpticalFlowFarneback"):
    setattr(cv2, _name, prohibited_call(_name))

CANDIDATE_SHA = "6438dd28bafbaf36a60efad2af4dcaf156618717c0e9deeb13e9896c7a48227d"
PROTOCOL_SHA = "d66e0a968ca5ab6de9fafd4d722ea7613fff908b6abcd3b933db6191ffcdfbf3"
REFERENCE_SHA = "db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d"
REFERENCE = "data/reviews/fronts-2026-12-03-r116/manifest.json"
REGISTRATIONS = "docs/thesis/evidence/temporal-support-r118/neighbor/registration"
FIELDS = ("bbox_xyxy", "class_id", "confidence", "keypoints")
CONDITIONS = ("baseline_025", "positive_area_010", "local_gate")
NUMERIC_RELATIVE_TOLERANCE = 1e-12
NUMERIC_ABSOLUTE_TOLERANCE = 1e-12
VARIANCE_ABSOLUTE_TOLERANCE = 1e-8
DERIVED_FLOATS = ("fb_error_px", "ncc", "current_patch_variance", "previous_patch_variance")
DERIVED_BOOLS = ("finite_coordinates", "guard_inside_images", "passed")
RAW_XY = ("initial_previous_xy", "previous_xy", "initial_back_xy", "back_xy")
RAW_STATUS = ("forward_status", "backward_status")
RAW_ERRORS = ("forward_lk_error", "backward_lk_error")
LIMITS = [
    "No fresh LK, optical flow, feature detection, affine estimation or model execution is performed.",
    "Raw LK coordinates/statuses/errors are authenticated and checked for internal coverage, not independently re-solved.",
    "Feature positions are checked for count, uniqueness, integer centers and guarded containment; Shi-Tomasi selection is not rerun.",
    "OpenCV grayscale conversion and float32 bilinear patch extraction are shared numerical primitives; correlation arithmetic and all decisions are independent.",
    "Endpoint footprint checks do not inspect every internal LK iteration and do not prove one physical surface or object identity.",
    "Source-derived LK call counts are reconstructed from branch/status coverage, not runtime instrumentation.",
    "This is a development-only retained-output review after known R118 outcomes; no independent-scene validation is claimed.",
]


def need(test, message):
    if not test:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def write(path, value):
    path = Path(path)
    need(not path.exists(), "Preserve existing review artifact: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def verify(path, digest):
    actual = sha(path)
    need(actual == digest, "Input hash differs: " + str(path))
    return actual


def finite(values):
    return all(math.isfinite(float(v)) for v in values)


def serial(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else str(value)
    return value


class Audit:
    def __init__(self):
        self.groups = {}
        self.mismatches = []
        self.mismatch_count = 0

    def fail(self, path, actual, expected, group):
        self.mismatch_count += 1
        if len(self.mismatches) < 100:
            self.mismatches.append({"path": path, "actual": serial(actual),
                                    "expected": serial(expected), "group": group})

    def compare(self, actual, expected, path, group="general", exact=False,
                abs_tol=NUMERIC_ABSOLUTE_TOLERANCE, float32_ulp=False):
        stats = self.groups.setdefault(group, {"numeric_values": 0, "exact_values": 0,
            "paired_nan_values": 0, "maximum_absolute_difference": 0., "maximum_difference_path": None})
        if isinstance(expected, np.ndarray):
            if not isinstance(actual, np.ndarray) or actual.shape != expected.shape or actual.dtype != expected.dtype:
                self.fail(path, str(getattr(actual, "shape", None)) + "/" + str(getattr(actual, "dtype", None)),
                          str(expected.shape) + "/" + str(expected.dtype), group)
                return
            for i, (a, b) in enumerate(zip(actual.flat, expected.flat)):
                self.compare(a.item(), b.item(), path + "/flat" + str(i), group, exact, abs_tol, float32_ulp)
        elif isinstance(expected, dict):
            if not isinstance(actual, dict) or set(actual) != set(expected):
                self.fail(path + "/keys", sorted(actual) if isinstance(actual, dict) else str(type(actual)), sorted(expected), group)
                return
            for key in expected:
                self.compare(actual[key], expected[key], path + "/" + str(key), group, exact, abs_tol, float32_ulp)
        elif isinstance(expected, (list, tuple)):
            if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
                self.fail(path + "/length", len(actual) if isinstance(actual, (list, tuple)) else str(type(actual)), len(expected), group)
                return
            for index, (a, b) in enumerate(zip(actual, expected)):
                self.compare(a, b, path + "/" + str(index), group, exact, abs_tol, float32_ulp)
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if not isinstance(actual, (int, float)) or isinstance(actual, bool):
                self.fail(path, actual, expected, group)
                return
            stats["numeric_values"] += 1
            if isinstance(expected, float) and math.isnan(expected):
                if math.isnan(actual):
                    stats["paired_nan_values"] += 1
                else:
                    self.fail(path, actual, expected, group)
                return
            if not math.isfinite(actual) or not math.isfinite(expected):
                if actual != expected:
                    self.fail(path, actual, expected, group)
                return
            delta = abs(actual-expected)
            if delta > stats["maximum_absolute_difference"]:
                stats["maximum_absolute_difference"] = delta
                stats["maximum_difference_path"] = path
            if exact or isinstance(expected, int):
                passed = actual == expected
            elif float32_ulp:
                center = np.float32(expected)
                lower = float(np.nextafter(center, np.float32(-np.inf)))
                upper = float(np.nextafter(center, np.float32(np.inf)))
                passed = lower <= actual <= upper
            else:
                passed = math.isclose(actual, expected, rel_tol=NUMERIC_RELATIVE_TOLERANCE, abs_tol=abs_tol)
            if not passed:
                self.fail(path, actual, expected, group)
        else:
            stats["exact_values"] += 1
            if type(actual) is not type(expected) or actual != expected:
                self.fail(path, actual, expected, group)

    def receipt(self):
        return {"passed": self.mismatch_count == 0, "mismatch_count": self.mismatch_count,
                "first_mismatches": self.mismatches, "comparison_groups": self.groups}


def positive(row):
    x1, y1, x2, y2 = row["bbox_xyxy"]
    return x2 > x1 and y2 > y1


def footprint(point, bounds):
    if not finite(point):
        return False
    x, y = float(point[0]), float(point[1])
    return (math.floor(x-6) >= bounds[0] and math.floor(y-6) >= bounds[1]
            and math.ceil(x+6) <= bounds[2] and math.ceil(y+6) <= bounds[3])


def distance(first, second):
    return math.hypot(float(first[0])-float(second[0]), float(first[1])-float(second[1]))


def transformed(point, matrix):
    x, y = float(point[0]), float(point[1])
    return np.asarray([matrix[0][0]*x + matrix[0][1]*y + matrix[0][2],
                       matrix[1][0]*x + matrix[1][1]*y + matrix[1][2]], dtype=np.float32)


def correlation(current, previous, p, q):
    # Shared sampler only: independent scalar centering and accumulation.
    a = cv2.getRectSubPix(current, (9, 9), (float(p[0]), float(p[1])), patchType=cv2.CV_32F)
    b = cv2.getRectSubPix(previous, (9, 9), (float(q[0]), float(q[1])), patchType=cv2.CV_32F)
    av, bv = list(map(float, a.flat)), list(map(float, b.flat))
    mean_a, mean_b = math.fsum(av)/81, math.fsum(bv)/81
    ca, cb = [v-mean_a for v in av], [v-mean_b for v in bv]
    ss_a, ss_b = math.fsum(v*v for v in ca), math.fsum(v*v for v in cb)
    if ss_a == 0 or ss_b == 0:
        return math.nan, ss_a/81, ss_b/81
    return math.fsum(x*y for x, y in zip(ca, cb))/math.sqrt(ss_a*ss_b), ss_a/81, ss_b/81


def check_track(raw, points, current, previous, forward, reverse, available, audit, path, counters):
    n = len(points)
    wanted_shapes = {**{key: ((n, 2), "float32") for key in RAW_XY},
                     **{key: ((n,), "int8") for key in RAW_STATUS},
                     **{key: ((n,), "float32") for key in RAW_ERRORS},
                     **{key: ((n,), "float64") for key in DERIVED_FLOATS},
                     **{key: ((n,), "bool") for key in DERIVED_BOOLS}}
    need(set(raw) == set(wanted_shapes), "Track array keys differ: " + path)
    for key, (shape, dtype) in wanted_shapes.items():
        need(raw[key].shape == shape and str(raw[key].dtype) == dtype, "Track shape/dtype differs: " + path + "/" + key)
    derived = {key: np.full(n, np.nan, np.float64) for key in DERIVED_FLOATS}
    derived.update({key: np.zeros(n, bool) for key in DERIVED_BOOLS})
    source_bounds = [0, 0, current.shape[1]-1, current.shape[0]-1]
    target_bounds = None if previous is None else [0, 0, previous.shape[1]-1, previous.shape[0]-1]
    forward_attempts = backward_attempts = 0
    for i, p in enumerate(points):
        counters["point_hypotheses"] += 1
        location = path + "/point" + str(i)
        init = raw["initial_previous_xy"][i]
        q, rinit, back = raw["previous_xy"][i], raw["initial_back_xy"][i], raw["back_xy"][i]
        fs, bs = int(raw["forward_status"][i]), int(raw["backward_status"][i])
        need(fs in (-1, 0, 1) and bs in (-1, 0, 1), "Invalid LK status: " + location)
        desired_init = np.full(2, np.nan, np.float32) if not available else p.copy() if forward is None else transformed(p, forward)
        audit.compare(init, desired_init, location + "/initial_previous", "initialization",
                      exact=forward is None, float32_ulp=forward is not None)
        should_forward = available and finite(desired_init)
        audit.compare(fs != -1, should_forward, location + "/forward_attempt", "status_coverage")
        forward_attempts += int(should_forward)
        if not should_forward:
            audit.compare(q, np.full(2, np.nan, np.float32), location + "/unattempted_previous", "status_coverage", exact=True)
        should_initialize_back = should_forward and fs == 1 and finite(q)
        desired_back_init = (q.copy() if reverse is None else transformed(q, reverse)) if should_initialize_back else np.full(2, np.nan, np.float32)
        audit.compare(rinit, desired_back_init, location + "/initial_back", "initialization",
                      exact=reverse is None, float32_ulp=reverse is not None)
        should_back = should_initialize_back and finite(desired_back_init)
        audit.compare(bs != -1, should_back, location + "/back_attempt", "status_coverage")
        backward_attempts += int(should_back)
        if not should_back:
            audit.compare(back, np.full(2, np.nan, np.float32), location + "/unattempted_back", "status_coverage", exact=True)
        for key, status in (("forward_lk_error", fs), ("backward_lk_error", bs)):
            value = float(raw[key][i])
            if status != 1:
                audit.compare(value, math.nan, location + "/" + key, "status_coverage", exact=True)
            else:
                audit.compare(math.isfinite(value) and value >= 0, True, location + "/" + key + "/defined", "status_coverage")
        all_finite = all(finite(v) for v in (p, init, q, rinit, back))
        derived["finite_coordinates"][i] = all_finite
        if all_finite:
            derived["fb_error_px"][i] = distance(back, p)
            guarded = footprint(p, source_bounds) and footprint(q, target_bounds) and footprint(back, source_bounds)
            derived["guard_inside_images"][i] = guarded
            if guarded:
                value, va, vb = correlation(current, previous, p, q)
                derived["ncc"][i] = value
                derived["current_patch_variance"][i] = va
                derived["previous_patch_variance"][i] = vb
                counters["patch_pairs_recomputed"] += 1
            value = float(derived["ncc"][i])
            derived["passed"][i] = bool(fs == bs == 1 and guarded and derived["fb_error_px"][i] <= 1
                                          and math.isfinite(value) and value >= .8)
    for key in DERIVED_FLOATS + DERIVED_BOOLS:
        audit.compare(raw[key], derived[key], path + "/" + key, "point_" + key,
                      abs_tol=VARIANCE_ABSOLUTE_TOLERANCE if key.endswith("variance") else NUMERIC_ABSOLUTE_TOLERANCE)
    counters["reconstructed_forward_calls"] += int(forward_attempts > 0)
    counters["reconstructed_backward_calls"] += int(backward_attempts > 0)
    counters["forward_point_attempts"] += forward_attempts
    counters["backward_point_attempts"] += backward_attempts
    counters["forward_successes"] += int(np.count_nonzero(raw["forward_status"] == 1))
    counters["backward_successes"] += int(np.count_nonzero(raw["backward_status"] == 1))
    return derived


def choose(points, raw_zero, raw_affine, zero, affine):
    n = len(points)
    selected = np.zeros(n, np.int8)
    mapped = np.full((n, 2), np.nan, np.float32)
    disagreement = np.full(n, np.nan, np.float64)
    ambiguous = np.zeros(n, bool)
    for i in range(n):
        qz, qa = raw_zero["previous_xy"][i], raw_affine["previous_xy"][i]
        if finite(qz) and finite(qa):
            disagreement[i] = distance(qz, qa)
        zpass, apass = bool(zero["passed"][i]), bool(affine["passed"][i])
        if zpass and apass and disagreement[i] > 2:
            ambiguous[i] = True
        elif zpass:
            selected[i], mapped[i] = 1, qz
        elif apass:
            selected[i], mapped[i] = 2, qa
    return {"selected_hypothesis": selected, "selected_previous_xy": mapped,
            "hypothesis_distance_px": disagreement, "ambiguous_point": ambiguous}


def previous_owners(points, selected, prior_rows, class_id):
    output = []
    for prior in prior_rows:
        if prior["class_id"] != class_id:
            continue
        indices = [i for i in range(len(points)) if selected["selected_hypothesis"][i] != 0
                   and footprint(selected["selected_previous_xy"][i], prior["bbox_xyxy"])]
        if not indices:
            continue
        witness, maximum_source, maximum_mapped = None, 0., 0.
        for a in range(len(indices)):
            for b in range(a+1, len(indices)):
                i, j = indices[a], indices[b]
                ds = distance(points[i], points[j])
                dm = distance(selected["selected_previous_xy"][i], selected["selected_previous_xy"][j])
                maximum_source, maximum_mapped = max(maximum_source, ds), max(maximum_mapped, dm)
                if witness is None and ds >= 3 and dm >= 3:
                    witness = {"source_point_indices": [i, j], "source_separation_px": ds, "mapped_separation_px": dm}
        output.append({"previous_anchor_id": prior["anchor_id"], "previous_pool_index": prior["pool_index"],
                       "previous_confidence": prior["confidence"], "previous_bbox_xyxy": prior["bbox_xyxy"],
                       "contained_point_indices": indices, "point_count": len(indices), "qualified": witness is not None,
                       "separation_witness": witness, "maximum_source_pair_distance_px": maximum_source,
                       "maximum_mapped_pair_distance_px": maximum_mapped})
    return output


def array_manifest(arrays):
    return {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                   "sha256": hashlib.sha256(value.tobytes()).hexdigest()} for name, value in sorted(arrays.items())}


def review_support(args, staged, records, arrays, gray, audit):
    npoints = len(arrays["source_xy"])
    expected_keys = {"source_xy", "selected_hypothesis", "selected_previous_xy", "hypothesis_distance_px", "ambiguous_point"}
    expected_keys.update(h + "_" + k for h in ("zero", "affine") for k in RAW_XY + RAW_STATUS + RAW_ERRORS + DERIVED_FLOATS + DERIVED_BOOLS)
    need(set(arrays) == expected_keys, "Unexpected global array inventory")
    need(arrays["source_xy"].dtype == np.float32 and arrays["source_xy"].shape == (npoints, 2), "Source coordinate shape/dtype differs")
    need(all(len(v) == npoints for v in arrays.values()), "Incomplete global point-axis coverage")
    need(len(records) == 1253, "Expected every lower native candidate")
    next_row = next_point = 0
    reconstructed, per_image = [], {}
    counters = Counter()
    margins = {"fb_to_one_px": [], "ncc_to_point_eight": [], "disagreement_to_two_px": [], "owner_separation_to_three_px": []}
    for image, info in sorted(staged["images"].items()):
        prior_name = f"new_{int(image[-6:])-1:06d}"
        available = prior_name in staged["images"]
        audit.compare(info["previous_numeric_image_id"], prior_name if available else None, image + "/previous_input", "cohort", exact=True)
        forward = reverse = None
        if available:
            forward = read(args.repo/REGISTRATIONS/(image + "--" + prior_name + ".json"))["matrix_source_to_target"]
            reverse = read(args.repo/REGISTRATIONS/(prior_name + "--" + image + ".json"))["matrix_source_to_target"]
            need(forward is not None and reverse is not None, "Frozen affine absent")
        before_counts = counters.copy()
        for lower_index, candidate in enumerate(info["native_lower"]):
            saved = records[next_row]
            count = saved["point_count"]
            need(isinstance(count, int) and 0 <= count <= 40, "Invalid retained feature count")
            audit.compare(saved["point_offset"], next_point, image + "/offset" + str(lower_index), "coverage", exact=True)
            points = arrays["source_xy"][next_point:next_point+count]
            need(len(points) == count, "Point slice truncated")
            current = gray[image]
            raw = {h: {key: arrays[h + "_" + key][next_point:next_point+count]
                       for key in RAW_XY + RAW_STATUS + RAW_ERRORS + DERIVED_FLOATS + DERIVED_BOOLS} for h in ("zero", "affine")}
            x1, y1, x2, y2 = candidate["bbox_xyxy"]
            left, right = max(6, math.ceil(x1+6)), min(info["width"]-7, math.floor(x2-6))
            top, bottom = max(6, math.ceil(y1+6)), min(info["height"]-7, math.floor(y2-6))
            if not positive(candidate):
                feature_status = "degenerate_current_box"
                need(count == 0, "Degenerate box has features")
            elif right < left or bottom < top:
                feature_status = "guarded_interior_empty"
                need(count == 0, "Empty guarded interior has features")
            else:
                feature_status = "selected" if count else "no_trackable_features"
            for point in points:
                need(finite(point) and all(float(v).is_integer() for v in point), "Invalid/noninteger retained source center")
                need(footprint(point, candidate["bbox_xyxy"]) and footprint(point, [0, 0, info["width"]-1, info["height"]-1]), "Source footprint outside candidate/image")
            need(len(set(map(tuple, points.tolist()))) == count, "Duplicate feature coordinates in candidate")
            prefix = image + "/A" + str(candidate["anchor_id"])
            zero = check_track(raw["zero"], points, current, gray.get(prior_name), None, None, available, audit, prefix + "/zero", counters)
            affine = check_track(raw["affine"], points, current, gray.get(prior_name), forward, reverse, available, audit, prefix + "/affine", counters)
            selection = choose(points, raw["zero"], raw["affine"], zero, affine)
            for key, value in selection.items():
                audit.compare(arrays[key][next_point:next_point+count], value, prefix + "/" + key, "hypothesis_selection", exact=key != "hypothesis_distance_px")
            owner_rows = previous_owners(points, selection, staged["images"][prior_name]["final_high"] if available else [], candidate["class_id"])
            qualified = [r["previous_anchor_id"] for r in owner_rows if r["qualified"]]
            supported = len(qualified) == 1
            if not positive(candidate):
                support_status = "degenerate_current_box"
            elif not available:
                support_status = "previous_unavailable"
            elif not count:
                support_status = feature_status
            elif len(qualified) > 1:
                support_status = "multiple_qualifying_previous_owners"
            else:
                support_status = "supported" if supported else "no_qualifying_previous_owner"
            rebuilt = {"candidate_index": next_row, "image": image, "previous_image": prior_name if available else None,
                       "native_lower_index": lower_index, **candidate, "positive_area": positive(candidate),
                       "high_native": candidate["confidence"] > .25, "feature_status": feature_status,
                       "support_status": support_status, "supported": supported, "point_offset": next_point,
                       "point_count": count, "zero_pass_points": int(np.count_nonzero(zero["passed"])),
                       "affine_pass_points": int(np.count_nonzero(affine["passed"])),
                       "ambiguous_points": int(np.count_nonzero(selection["ambiguous_point"])),
                       "selected_points": int(np.count_nonzero(selection["selected_hypothesis"])),
                       "zero_guard_valid_points": int(np.count_nonzero(zero["guard_inside_images"])),
                       "affine_guard_valid_points": int(np.count_nonzero(affine["guard_inside_images"])),
                       "previous_owner_candidates": owner_rows, "qualifying_previous_anchors": qualified,
                       "admitted_by_local_gate": candidate["confidence"] > .25 or (positive(candidate) and supported),
                       "identity_verified": False}
            audit.compare(saved, rebuilt, prefix + "/record", "candidate_record")
            reconstructed.append(rebuilt)
            for group in (zero, affine):
                margins["fb_to_one_px"].extend(abs(float(v)-1) for v in group["fb_error_px"] if math.isfinite(v))
                margins["ncc_to_point_eight"].extend(abs(float(v)-.8) for v in group["ncc"] if math.isfinite(v))
            margins["disagreement_to_two_px"].extend(abs(float(v)-2) for v in selection["hypothesis_distance_px"] if math.isfinite(v))
            for owner in owner_rows:
                witness = owner["separation_witness"]
                if witness:
                    margins["owner_separation_to_three_px"].extend([abs(witness["source_separation_px"]-3), abs(witness["mapped_separation_px"]-3)])
            next_row += 1
            next_point += count
        per_image[image] = {k: counters[k]-before_counts[k] for k in counters}
    need(next_row == len(records) and next_point == npoints, "Incomplete retained candidate/point coverage")
    margins = {key: {"values": len(values), "minimum_absolute_margin": min(values) if values else None} for key, values in margins.items()}
    return reconstructed, {"candidate_records": next_row, "point_records": next_point, "counters": dict(counters),
                           "per_image": per_image, "threshold_margins": margins}


def box_overlap(first, second):
    # Scalar geometric area, independent of project helper implementations.
    ix0, ix1 = max(first[0], second[0]), min(first[2], second[2])
    iy0, iy1 = max(first[1], second[1]), min(first[3], second[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.
    shared = (ix1-ix0)*(iy1-iy0)
    union = (first[2]-first[0])*(first[3]-first[1]) + (second[2]-second[0])*(second[3]-second[1]) - shared
    return shared/union


def suppress(rows):
    ranking = list(range(len(rows)))
    ranking.sort(key=lambda index: (-rows[index]["confidence"], index))
    kept, removed = [], []
    for index in ranking:
        for previous in kept:
            if rows[index]["class_id"] == rows[previous]["class_id"]:
                value = box_overlap(rows[index]["bbox_xyxy"], rows[previous]["bbox_xyxy"])
                if value > .5:
                    removed.append({"input_index": index, "anchor_id": rows[index]["anchor_id"],
                                    "suppressor_input_index": previous, "suppressor_anchor_id": rows[previous]["anchor_id"], "iou": value})
                    break
        else:
            kept.append(index)
    return [rows[i] for i in kept], removed


def references(repo):
    path = repo/REFERENCE
    verify(path, REFERENCE_SHA)
    manifest = read(path)
    gold, receipts = {}, {}
    for image, meta in sorted(manifest["files"].items()):
        label = path.parent/meta["path"]
        verify(label, meta["sha256"])
        lines = [s for s in label.read_text().splitlines() if s.strip()]
        need(len(lines) == meta["rows"], "Reference row count differs")
        receipts[image] = {"path": meta["path"], "sha256": sha(label), "rows": len(lines)}
        targets = []
        for line in lines:
            parts = [float(s) for s in line.split()]
            need(len(parts) == 11 and finite(parts), "Malformed reference")
            category, x, y, width, height, lx, ly, lv, rx, ry, rv = parts
            need(category == 0 and lv in (0, 2) and rv in (0, 2) and width > 0 and height > 0, "Invalid reference semantics")
            targets.append({"class_id": int(category), "bbox_xyxy": [(x-width/2)*1280, (y-height/2)*720,
                            (x+width/2)*1280, (y+height/2)*720], "keypoints": [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]})
        gold[image] = targets
    need(len(gold) == 20 and sum(map(len, gold.values())) == 666, "Unexpected reference cohort")
    return gold, receipts


def percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*quantile
    index = math.floor(position)
    fraction = position-index
    return ordered[index] + fraction*(ordered[min(index+1, len(ordered)-1)]-ordered[index])


def endpoint_available(point):
    return finite(point) and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5


def measurement(gold_count, prediction_count, matched_count, duplicate_count, known_count, errors):
    return {"gold_count": gold_count, "prediction_count": prediction_count, "tp": matched_count,
            "fn": gold_count-matched_count, "fp": prediction_count-matched_count, "duplicate_fp": duplicate_count,
            "other_fp": prediction_count-matched_count-duplicate_count, "visible_endpoints": known_count,
            "returned_endpoints": len(errors), "missing_endpoints": known_count-len(errors),
            "endpoint_coverage": len(errors)/known_count if known_count else None,
            "conditional_median_error_px": percentile(errors, .5), "conditional_p95_error_px": percentile(errors, .95),
            "endpoint_errors_px": errors}


def score_one(image, targets, predictions, anchors):
    occupied_gold, occupied_predictions, matches = set(), set(), []
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]["confidence"], i)):
        eligible = [(box_overlap(predictions[pi]["bbox_xyxy"], target["bbox_xyxy"]), gi)
                    for gi, target in enumerate(targets) if gi not in occupied_gold and target["class_id"] == predictions[pi]["class_id"]]
        eligible = [(value, gi) for value, gi in eligible if value >= .5]
        if eligible:
            overlap, gi = min(eligible, key=lambda pair: (-pair[0], pair[1]))
            occupied_gold.add(gi)
            occupied_predictions.add(pi)
            matches.append({"gold_index": gi, "prediction_index": pi, "iou": overlap})
    unused = [i for i in range(len(predictions)) if i not in occupied_predictions]
    duplicate = [i for i in unused if any(predictions[i]["class_id"] == targets[j]["class_id"]
                 and box_overlap(predictions[i]["bbox_xyxy"], targets[j]["bbox_xyxy"]) >= .5 for j in occupied_gold)]
    errors = []
    for match in matches:
        for target, prediction in zip(targets[match["gold_index"]]["keypoints"], predictions[match["prediction_index"]]["keypoints"]):
            if target[2] == 2 and endpoint_available(prediction):
                errors.append(distance(prediction, target))
    known = sum(point[2] == 2 for target in targets for point in target["keypoints"])
    result = measurement(len(targets), len(predictions), len(matches), len(duplicate), known, errors)
    result.update({"matches": matches, "unmatched_gold_indices": [i for i in range(len(targets)) if i not in occupied_gold],
                   "unmatched_prediction_indices": unused, "duplicate_prediction_indices": duplicate,
                   "other_fp_prediction_indices": [i for i in unused if i not in duplicate]})
    matched = {m["gold_index"]: m["prediction_index"] for m in matches}
    cases, owners, extras = [], [], []
    for gi, target in enumerate(targets):
        pi = matched.get(gi)
        complete = all(k[2] == 2 for k in target["keypoints"])
        corners = []
        if pi is not None:
            for slot, desired in enumerate(target["keypoints"]):
                if desired[2] == 2:
                    point = predictions[pi]["keypoints"][slot]
                    available = endpoint_available(point)
                    error = distance(point, desired) if available else None
                    corners.append({"slot": slot, "available": available, "error_px": error,
                                    "within5": available and error <= 5, "within10": available and error <= 10})
        pair_error = max(c["error_px"] for c in corners) if complete and len(corners) == 2 and all(c["available"] for c in corners) else None
        cases.append({"image": image, "reference_index": gi, "prediction_index": pi, "complete_reference": complete,
                      "detected": pi is not None, "maximum_corner_error_px": pair_error,
                      "within5": pair_error is not None and pair_error <= 5, "within10": pair_error is not None and pair_error <= 10,
                      "reference_id": image + f"/R{gi+1:03d}", "anchor": anchors[pi] if pi is not None else None,
                      "known_corner_outcomes": corners})
    for pi in duplicate:
        owners.append({"image": image, "prediction_index": pi, "anchor": anchors[pi],
                       "matched_reference_owners": [image + f"/R{gi+1:03d}" for gi in matched
                        if targets[gi]["class_id"] == predictions[pi]["class_id"] and box_overlap(predictions[pi]["bbox_xyxy"], targets[gi]["bbox_xyxy"]) >= .5]})
    for pi in unused:
        extras.append({"image": image, "prediction_index": pi, "anchor": anchors[pi],
                       "category": "duplicate" if pi in duplicate else "other", "prediction": predictions[pi]})
    return result, cases, owners, extras


def score_all(gold, condition):
    per_image, cases, owners, extras = {}, [], [], []
    groups = {str(n): {"fronts": 0, "matched": 0} for n in (0, 1, 2)}
    invalid = empty = 0
    for image, targets in sorted(gold.items()):
        predictions, anchors = condition["predictions"][image], condition["final_anchor_ids"][image]
        scored, case_rows, owner_rows, extra_rows = score_one(image, targets, predictions, anchors)
        per_image[image] = scored
        cases.extend(case_rows)
        owners.extend(owner_rows)
        extras.extend(extra_rows)
        invalid += sum(not positive(p) for p in predictions)
        empty += len(predictions) if not targets else 0
        for case, target in zip(case_rows, targets):
            count = str(sum(point[2] == 2 for point in target["keypoints"]))
            groups[count]["fronts"] += 1
            groups[count]["matched"] += int(case["detected"])
    totals = list(per_image.values())
    detection = measurement(sum(s["gold_count"] for s in totals), sum(s["prediction_count"] for s in totals),
                            sum(s["tp"] for s in totals), sum(s["duplicate_fp"] for s in totals),
                            sum(s["visible_endpoints"] for s in totals), [e for s in totals for e in s["endpoint_errors_px"]])
    del detection["endpoint_errors_px"]
    detection["image_count"] = len(totals)
    complete = [c for c in cases if c["complete_reference"]]
    pairs = {"eligible": len(complete), "missed_box": sum(not c["detected"] for c in complete),
             "returned_pairs": sum(c["maximum_corner_error_px"] is not None for c in complete),
             "matched_pair_unavailable": sum(c["detected"] and c["maximum_corner_error_px"] is None for c in complete),
             "within5": sum(c["within5"] for c in complete), "within10": sum(c["within10"] for c in complete)}
    pairs["over5"] = pairs["returned_pairs"]-pairs["within5"]
    return {"detection": detection, "pairs": pairs, "invalid_outputs": invalid, "empty_image_outputs": empty,
            "known_corner_groups": groups}, {"per_image": per_image, "cases": cases, "duplicate_owners": owners, "unmatched": extras}


def rebuild_conditions(staged, records, gold, audit, published):
    indexed = {(r["image"], r["anchor_id"]): r for r in records}
    output = {}
    for name in CONDITIONS:
        condition = {key: {} for key in ("native_predictions", "native_anchor_ids", "predictions", "final_anchor_ids", "suppression")}
        for image, meta in sorted(staged["images"].items()):
            if name == "baseline_025":
                admitted = list(meta["native_high"])
            elif name == "positive_area_010":
                admitted = [p for p in meta["native_lower"] if positive(p)]
            else:
                admitted = [p for p in meta["native_lower"] if indexed[(image, p["anchor_id"])]["admitted_by_local_gate"]]
            final, removed = suppress(admitted)
            for row_key, anchor_key, rows in (("native_predictions", "native_anchor_ids", admitted), ("predictions", "final_anchor_ids", final)):
                condition[row_key][image] = [{key: row[key] for key in FIELDS} for row in rows]
                condition[anchor_key][image] = [row["anchor_id"] for row in rows]
            condition["suppression"][image] = removed
            if name in ("baseline_025", "local_gate"):
                audit.compare([r for r in final if r["confidence"] > .25], meta["final_high"], name + "/" + image + "/high_invariant", "high_invariants", exact=True)
        summary, evaluation = score_all(gold, condition)
        condition.update(measurement=summary, evaluation=evaluation)
        for key in ("native_predictions", "native_anchor_ids", "predictions", "final_anchor_ids"):
            audit.compare(published[name][key], condition[key], name + "/" + key, "prediction_identity", exact=True)
        audit.compare(published[name]["suppression"], condition["suppression"], name + "/suppression", "suppression")
        audit.compare(published[name]["measurement"], summary, name + "/measurement", "reference_measurement")
        audit.compare(published[name]["evaluation"], evaluation, name + "/evaluation", "reference_records")
        output[name] = condition
    return output


def changed_cases(conditions):
    before, after = [{r["reference_id"]: r for r in conditions[name]["evaluation"]["cases"]} for name in ("baseline_025", "local_gate")]
    first, second = [{(r["image"], r["anchor"]): r for r in conditions[name]["evaluation"]["unmatched"]} for name in ("baseline_025", "local_gate")]
    changed = {"gained": [k for k in before if not before[k]["detected"] and after[k]["detected"]],
               "lost": [k for k in before if before[k]["detected"] and not after[k]["detected"]],
               "added_extra_anchors": [list(k) for k in sorted(second.keys()-first.keys())],
               "removed_extra_anchors": [list(k) for k in sorted(first.keys()-second.keys())],
               "existing_extra_subtype_changes": [{"image": k[0], "anchor": k[1], "before": first[k]["category"], "after": second[k]["category"]}
                    for k in sorted(first.keys() & second.keys()) if first[k]["category"] != second[k]["category"]]}
    return changed


def named_cases(conditions, records, gold):
    indexed = {(r["image"], r["anchor_id"]): r for r in records}
    traces = []
    for image, reference_index, anchor in (("new_000058", 19, 9687), ("new_000058", 19, 9527),
                                            ("new_000008", 0, 239), ("new_000008", 0, 14759), ("new_000008", 0, 238)):
        record = indexed[(image, anchor)]
        trace = {"image": image, "reference_id": image + f"/R{reference_index+1:03d}", "anchor": anchor,
                 "physical_identity": None, "candidate": record, "reference_iou": box_overlap(record["bbox_xyxy"], gold[image][reference_index]["bbox_xyxy"]), "conditions": {}}
        for name, condition in conditions.items():
            event = next((e for e in condition["suppression"][image] if e["anchor_id"] == anchor), None)
            case = next(c for c in condition["evaluation"]["cases"] if c["reference_id"] == trace["reference_id"])
            trace["conditions"][name] = {"admitted": anchor in condition["native_anchor_ids"][image],
                                        "retained": anchor in condition["final_anchor_ids"][image], "suppression": event,
                                        "reference_detected": case["detected"], "matched_anchor": case["anchor"]}
        traces.append(trace)
    return traces


def review_same_image(args, staged, records, arrays, gray, audit):
    saved = read(args.main/"same-image-check.json")
    with np.load(args.main/"same-image-check.npz", allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    image = next(image for image, info in sorted(staged["images"].items()) if info["native_lower"])
    points = []
    for r in records:
        if r["image"] == image:
            points.extend(arrays["source_xy"][r["point_offset"]:r["point_offset"]+r["point_count"]].tolist())
    expected = np.asarray(sorted(set(map(tuple, points))), np.float32)
    audit.compare(raw["source_xy"], expected, "same_image/source_points", "same_image", exact=True)
    audit.compare(saved["arrays"], array_manifest(raw), "same_image/array_hashes", "hashes", exact=True)
    verify(args.main/"same-image-check.npz", saved["npz_sha256"])
    counters = Counter()
    derived = check_track({k: v for k, v in raw.items() if k != "source_xy"}, raw["source_xy"], gray[image], gray[image],
                          None, None, True, audit, "same_image", counters)
    both = [i for i in range(len(expected)) if raw["forward_status"][i] == raw["backward_status"][i] == 1]
    need(both, "Same-image control has no successes")
    maximum_displacement = max(distance(raw["previous_xy"][i], expected[i]) for i in both)
    maximum_fb = max(float(derived["fb_error_px"][i]) for i in both)
    maximum_ncc = max(abs(float(derived["ncc"][i])-1) for i in both)
    passed = all(derived["finite_coordinates"][i] and derived["guard_inside_images"][i] and math.isfinite(derived["ncc"][i]) for i in both)
    passed = bool(passed and maximum_displacement <= 1e-3 and maximum_fb <= 1e-3 and maximum_ncc <= 1e-6)
    rebuilt = {"passed": passed, "selected_unique_points": len(expected), "both_status_points": len(both),
               "status_failures": len(expected)-len(both), "max_displacement_px": maximum_displacement,
               "max_fb_error_px": maximum_fb, "max_absolute_ncc_error": maximum_ncc, "image": image}
    audit.compare({k: saved[k] for k in rebuilt}, rebuilt, "same_image/summary", "same_image")
    return {**rebuilt, "reconstructed_execution_counts": dict(counters)}


def freeze(args):
    verify(args.main/"protocol.json", PROTOCOL_SHA)
    verify(args.candidates, CANDIDATE_SHA)
    verify(args.repo/REFERENCE, REFERENCE_SHA)
    protocol = read(args.main/"protocol.json")
    verify(args.repo/"scripts/run_local_support_r119.py", protocol["script_sha256"])
    write(args.output/"source-freeze.json", {
        "schema": "r119-independent-review-source-freeze-v1", "frozen_utc": utc(),
        "review_source_sha256": sha(__file__), "main_protocol_sha256": PROTOCOL_SHA,
        "main_source_sha256": protocol["script_sha256"], "candidate_sha256": CANDIDATE_SHA,
        "reference_manifest_sha256": REFERENCE_SHA,
        "main_local_LK_outcomes_inspected_before_this_freeze": False,
        "known_prior_results": "R118 cutoff results, candidate/pool audit and named-pair ORB audit were already known; main R119 source was read, but no R119 retained arrays, support outcomes or metrics were inspected.",
        "numeric_absolute_tolerance": NUMERIC_ABSOLUTE_TOLERANCE,
        "numeric_relative_tolerance": NUMERIC_RELATIVE_TOLERANCE,
        "variance_absolute_tolerance": VARIANCE_ABSOLUTE_TOLERANCE,
        "affine_initialization_tolerance": "At most one adjacent float32 representable step; zero initialization and all output geometry/identities exact",
        "decisions": "Literal frozen gates: FB<=1, NCC>=.8, ambiguity>2, both owner separations>=3, strict score>.10/.25, strict NMS IoU>.5, matching IoU>=.5",
        "comparison_scope": "All 1253 candidates, every retained point and both hypotheses, same-image control, all three full prediction/evaluation conditions, corners, pairs, extra identities/subtypes and named suppression traces",
        "shared_primitives": ["PIL RGB decode", "OpenCV RGB-to-gray conversion", "OpenCV float32 bilinear 9x9 sampler"],
        "project_scoring_or_support_code_imported": False, "limits": LIMITS})
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, args.output/Path(__file__).name)
    print(json.dumps({"status": "source_frozen_before_review", "source_sha256": sha(__file__),
                      "freeze_sha256": sha(args.output/"source-freeze.json")}, indent=2))


def run(args):
    source_freeze = read(args.output/"source-freeze.json")
    verify(__file__, source_freeze["review_source_sha256"])
    verify(args.output/Path(__file__).name, source_freeze["review_source_sha256"])
    verify(args.main/"protocol.json", PROTOCOL_SHA)
    verify(args.candidates, CANDIDATE_SHA)
    protocol, main_receipt = read(args.main/"protocol.json"), read(args.main/"receipt.json")
    bound = {}
    for relative, meta in main_receipt["files"].items():
        file = args.main/relative
        need(file.stat().st_size == meta["bytes"], "Main file size differs: " + relative)
        bound[relative] = verify(file, meta["sha256"])
    for group in ("registrations", "reference_files", "source_files", "provenance_files"):
        for relative, digest in protocol["inputs"][group].items():
            verify(args.repo/relative, digest)
    for image, digest in protocol["inputs"]["images"].items():
        verify(args.images/(image + ".png"), digest)
    verify(args.repo/"scripts/run_local_support_r119.py", protocol["script_sha256"])
    audit = Audit()
    audit.compare(main_receipt["protocol_sha256"], PROTOCOL_SHA, "receipt/protocol", "hashes", exact=True)
    audit.compare(main_receipt["source_sha256"], protocol["script_sha256"], "receipt/source", "hashes", exact=True)
    audit.compare(main_receipt["forbidden_model_modules"], [], "receipt/model_modules", "phase", exact=True)
    execution, seal = read(args.main/"execution-start.json"), read(args.main/"support-seal.json")
    need(protocol["frozen_utc"] <= execution["started_utc"] <= seal["sealed_utc"] <= main_receipt["completed_utc"], "Phase timestamps out of order")
    audit.compare({k: seal[k] for k in ("reference_labels_parsed", "reference_bytes_verified_only", "scorer_imported", "model_imports")},
                  {"reference_labels_parsed": False, "reference_bytes_verified_only": True, "scorer_imported": False, "model_imports": []}, "support_seal/phase", "phase", exact=True)
    verify(args.main/"support-records.json.gz", seal["support_records_sha256"])
    verify(args.main/"support-arrays.npz", seal["support_arrays_sha256"])
    verify(args.main/"same-image-check.json", seal["same_image_check_sha256"])
    audit.compare(seal["candidate_source_sha256"], CANDIDATE_SHA, "support_seal/candidate", "hashes", exact=True)
    write(args.output/"review-inputs.json", {"schema": "r119-independent-review-inputs-v1", "started_utc": utc(),
        "source_freeze_sha256": sha(args.output/"source-freeze.json"), "main_receipt_sha256": sha(args.main/"receipt.json"),
        "main_protocol_sha256": PROTOCOL_SHA, "verified_main_files": bound,
        "image_sha256": protocol["inputs"]["images"], "reference_files": protocol["inputs"]["reference_files"],
        "registration_files": protocol["inputs"]["registrations"], "main_artifacts_read_only": True})
    staged = read(args.candidates)
    saved_records = read(args.main/"support-records.json.gz")["records"]
    with np.load(args.main/"support-arrays.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    audit.compare(seal["arrays"], array_manifest(arrays), "support_seal/arrays", "hashes", exact=True)
    gray = {image: cv2.cvtColor(np.asarray(Image.open(args.images/(image + ".png")).convert("RGB")), cv2.COLOR_RGB2GRAY)
            for image in sorted(staged["images"])}
    records, coverage = review_support(args, staged, saved_records, arrays, gray, audit)
    audit.compare(seal["candidate_records"], len(records), "seal/candidates", "coverage", exact=True)
    audit.compare(seal["point_records"], coverage["point_records"], "seal/points", "coverage", exact=True)
    audit.compare(seal["support_status_counts"], dict(Counter(r["support_status"] for r in records)), "seal/support_counts", "coverage", exact=True)
    audit.compare(seal["feature_status_counts"], dict(Counter(r["feature_status"] for r in records)), "seal/feature_counts", "coverage", exact=True)
    same_image = review_same_image(args, staged, records, arrays, gray, audit)
    # Reference parsing and producer score inspection happen only after the full
    # independent support reconstruction above, without importing project code.
    gold, labels = references(args.repo)
    published = read(args.main/"outcomes.json.gz")
    need(set(published) == set(CONDITIONS), "Unexpected condition cohort")
    conditions = rebuild_conditions(staged, records, gold, audit, published)
    changes = changed_cases(conditions)
    scoring = read(args.main/"reference-scoring.json")
    audit.compare(scoring, {"started_after_support_seal": True, "support_seal_sha256": sha(args.main/"support-seal.json"),
                  "reference_sha256": REFERENCE_SHA, "label_receipts": labels, "changes_from_baseline": changes,
                  "baseline_high_predictions_and_matched_anchors_unchanged": True}, "reference_scoring", "score_phase")
    weak = [r for r in records if not r["high_native"]]
    support_summary = {"all_native_records": len(records), "weak_native_records": len(weak),
        "weak_supported": sum(r["supported"] for r in weak), "weak_admitted_before_NMS": sum(r["admitted_by_local_gate"] for r in weak),
        "status_counts_all": dict(Counter(r["support_status"] for r in records)),
        "status_counts_weak": dict(Counter(r["support_status"] for r in weak)),
        "feature_status_all": dict(Counter(r["feature_status"] for r in records)),
        "feature_status_weak": dict(Counter(r["feature_status"] for r in weak))}
    summary = read(args.main/"summary.json")
    audit.compare(summary["support"], support_summary, "summary/support", "aggregate")
    audit.compare(summary["conditions"], {k: v["measurement"] for k, v in conditions.items()}, "summary/conditions", "aggregate")
    audit.compare(summary["changes_from_baseline"], changes, "summary/changes", "aggregate")
    before, after = [{r["reference_id"]: r for r in conditions[name]["evaluation"]["cases"]} for name in ("baseline_025", "local_gate")]
    for identity, old in before.items():
        if old["detected"]:
            audit.compare(after[identity], old, "baseline_case_preserved/" + identity, "high_invariants", exact=True)
    traces = named_cases(conditions, records, gold)
    write(args.output/"independent-support-records.json.gz", {"records": records, "coverage": coverage, "same_image": same_image})
    write(args.output/"independent-outcomes.json.gz", conditions)
    write(args.output/"named-case-traces.json", {"traces": traces, "identity_limit": "Dense anchor IDs and algorithmic support do not verify physical cassette identity."})
    write(args.output/"independent-summary.json", {"conditions": {k: v["measurement"] for k, v in conditions.items()},
        "support": support_summary, "changes_from_baseline": changes, "coverage": coverage, "same_image": same_image})
    forbidden = [name for name in sys.modules if name.split(".")[0] in PROHIBITED_MODULES]
    need(not forbidden and not BLOCKED_CALLS, "Prohibited execution/import attempted")
    for relative, digest in bound.items():
        verify(args.main/relative, digest)
    receipt = {"schema": "r119-independent-review-receipt-v1", "completed_utc": utc(), **audit.receipt(),
        "review_source_sha256": sha(__file__), "source_freeze_sha256": sha(args.output/"source-freeze.json"),
        "main_receipt_sha256": sha(args.main/"receipt.json"), "main_artifacts_unchanged": True,
        "candidate_records_reviewed": len(records), "point_records_reviewed": coverage["point_records"],
        "condition_image_sets_reviewed": 60, "reference_case_records_reviewed": sum(len(c["evaluation"]["cases"]) for c in conditions.values()),
        "all_native_final_geometry_scores_keypoints_and_anchor_identities_exact": audit.groups.get("prediction_identity", {}).get("maximum_absolute_difference") == 0,
        "project_helper_imports": forbidden, "blocked_api_attempts": dict(BLOCKED_CALLS), "new_LK_calls": 0, "new_model_calls": 0,
        "limits": LIMITS, "outputs": {str(p.relative_to(args.output)): sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    write(args.output/"verification-receipt.json", receipt)
    print(json.dumps({"passed": receipt["passed"], "mismatch_count": receipt["mismatch_count"],
        "candidates": len(records), "points": coverage["point_records"],
        "conditions": {k: {x: v["measurement"]["detection"][x] for x in ("fn", "duplicate_fp", "other_fp")} for k, v in conditions.items()},
        "receipt_sha256": sha(args.output/"verification-receipt.json")}, indent=2))
    if audit.mismatch_count:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.freeze:
        freeze(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
