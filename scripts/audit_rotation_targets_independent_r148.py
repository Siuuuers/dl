#!/usr/bin/env python3
"""Independently verify R148 target geometry from authenticated F113 labels.

This auditor imports no project analysis helper, Ultralytics, OpenCV, Torch,
model, dataset, or image reader. It parses only the selected F label members,
uses analytic float64 rotation equations plus a separate float32 contract
replay, and verifies the complete native numerical ledger and its public
summaries. Geometry is checked within the fixed 0.001-pixel protocol tolerance;
discrete native-precision outcomes must match exactly. It cannot certify semantic target tightness or historical
training execution.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import zipfile

sys.dont_write_bytecode = True
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/rotation-targets-r148"
PROTOCOL_SHA256 = "93cd6ca3963e993a4ab93c7d6afc3729dfd635fba01a7d2c8b2657522fec6db3"
PREDICATES = ("width_gt_2", "height_gt_2", "area_ratio_gt_0p10", "aspect_lt_100")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    return digest(Path(path).read_bytes())


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(Path(path).read_text())


def equal(actual, expected, context):
    require(actual == expected, "Independent equality check failed: " + context)


def array_equal(actual, expected, context):
    require(np.array_equal(actual, expected), "Independent array check failed: " + context)


def max_error(actual, expected):
    require(np.shape(actual) == np.shape(expected), "Numerical shapes differ")
    delta = np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64))
    require(np.isfinite(delta).all(), "Nonfinite numerical comparison")
    return float(delta.max(initial=0))


def sorted_quantiles(values):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    result = {}
    for name, fraction in (("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1)):
        index = (len(ordered) - 1) * fraction
        lower, upper = math.floor(index), math.ceil(index)
        result[name] = ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])
    return result


def compare_quantiles(actual, expected, tolerance, context):
    require(actual is not None and expected is not None and set(actual) == set(expected),
            "Quantile fields differ: " + context)
    error = max(abs(actual[key] - expected[key]) for key in expected)
    require(error <= tolerance, "Quantile values differ: " + context)
    return error


def expected_conditions(protocol):
    config = protocol["conditions"]
    result = []
    stress = config["rectangular_stress_suite"]
    for angle in config["reported_clockwise_degrees"]:
        for scale in stress["scales"]:
            for tx in stress["x_center_fractions"]:
                for ty in stress["y_center_fractions"]:
                    result.append({
                        "id": f"R_cw{angle:+03d}_s{round(scale*100):03d}_x{round(tx*100):02d}_y{round(ty*100):02d}",
                        "clockwise_degrees": angle, "scale": scale,
                        "x_center_fraction": tx, "y_center_fraction": ty,
                        "canvas_width_height": stress["canvas_width_height"],
                        "suites": ["rectangular_stress"] + (["centered"] if (scale, tx, ty) == (1, .5, .5) else []),
                    })
    centered = config["centered_suite"]
    large = [shape for shape in centered["canvases_width_height"]
             if shape != stress["canvas_width_height"]]
    require(len(large) == 1, "Unexpected centered control canvas inventory")
    for angle in config["reported_clockwise_degrees"]:
        result.append({
            "id": f"L_cw{angle:+03d}_s100_x50_y50", "clockwise_degrees": angle,
            "scale": centered["scale"], "x_center_fraction": centered["x_center_fraction"],
            "y_center_fraction": centered["y_center_fraction"],
            "canvas_width_height": large[0], "suites": ["centered"],
        })
    equal(len(result), config["unique_native_condition_executions"], "condition count")
    equal(sum("centered" in row["suites"] for row in result), centered["conditions"], "centered count")
    equal(sum("rectangular_stress" in row["suites"] for row in result), stress["conditions"], "stress count")
    return result


def authenticate(args):
    protocol = read_json(args.protocol)
    equal(file_digest(args.protocol), PROTOCOL_SHA256, "approved R148 protocol hash")
    expected = protocol["authenticated_inputs"]
    sources = {
        "r144_inputs_zip_sha256": args.capsule,
        "r144_role_manifest_sha256": args.roles,
        "r144_protocol_sha256": ROOT / "docs/thesis/evidence/detector-holdout-r144/protocol.json",
        "source_parser_sha256": ROOT / "scripts/evaluate_pose.py",
    }
    actual = {name: file_digest(path) for name, path in sources.items()}
    for name, value in actual.items():
        equal(value, expected[name], name)
    native = {name: file_digest(args.native_root / name) for name in expected["native_sources"]}
    equal(native, expected["native_sources"], "authenticated native implementation sources")
    seal, results = read_json(args.seal), read_json(args.results)
    sealed = {
        "protocol.json": file_digest(args.protocol),
        "scripts/audit_rotation_targets_r148.py": file_digest(ROOT / "scripts/audit_rotation_targets_r148.py"),
        "tests/test_audit_rotation_targets_r148.py": file_digest(ROOT / "tests/test_audit_rotation_targets_r148.py"),
    }
    equal(seal["sealed_sha256"], sealed, "preanalysis file identities")
    equal(seal["source_target_analysis_started"], False, "recorded preanalysis declaration")
    equal(results["protocol_sha256"], PROTOCOL_SHA256, "results protocol binding")
    equal(results["preanalysis_seal_sha256"], file_digest(args.seal), "results seal binding")
    equal(results["sealed_sha256"], sealed, "results sealed files")
    equal(results["native_source_sha256"], native, "results native identity")
    equal(results["status"], "complete", "primary completion status")
    receipts = results["private_evidence_receipts"]
    for name in ("private-source-and-condition-ledger.json", "private-target-arrays.npz"):
        path = args.private_dir / name
        equal(receipts[name], {"sha256": file_digest(path), "bytes": path.stat().st_size}, "private evidence receipt")
    equal(results["measurement_notes"]["coordinate_tolerance_px"],
          protocol["verification"]["coordinate_absolute_tolerance_pixels"], "coordinate tolerance")
    return protocol, results, {**actual, "native_sources": native, "sealed_files": sealed}


def parse_source_rows(raw):
    rows, line_numbers = [], []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = [float(token) for token in line.split()]
        require(len(values) == 11 and all(math.isfinite(v) for v in values), "Invalid finite source row")
        require(values[0] == 0 and values[7] in (0, 2) and values[10] in (0, 2), "Invalid class/visibility")
        require(all(0 <= values[j] <= 1 for j in (1, 2, 3, 4, 5, 6, 8, 9)), "Invalid normalized coordinate")
        require(values[3] > 0 and values[4] > 0, "Nonpositive source extent")
        for offset in (5, 8):
            if values[offset + 2] == 0:
                require(values[offset] == values[offset + 1] == 0, "Noncanonical source unknown")
        if values[7] == values[10] == 2:
            require(values[5] <= values[8], "Source known endpoint order differs")
        rows.append(values)
        line_numbers.append(line_number)
    return np.asarray(rows, dtype=np.float32).reshape(-1, 11), line_numbers


def load_f_sources(protocol, capsule, roles_path):
    roles = read_json(roles_path)
    selected = sorted((r for r in roles["records"] if r["role"] == "detector_fit"), key=lambda r: r["id"])
    equal(len(selected), 113, "F metadata size")
    equal({r["id"] for r in selected}, set(roles["split"]["detector_fit"]), "F membership")
    normalized, photos, rows, labels = [], [], [], []
    cursor = 0
    with zipfile.ZipFile(capsule) as archive:
        names = archive.namelist()
        equal(len(names), len(set(names)), "unique capsule names")
        for index, record in enumerate(selected, 1):
            equal([record["width"], record["height"]], protocol["scope"]["source_size_width_height"], "source dimensions")
            relative = record["label_relative_path"]
            require(relative.startswith("labels/") and relative.endswith(".txt") and ".." not in Path(relative).parts,
                    "Invalid F label member path")
            raw = archive.read(relative)  # Deliberately never reads any image or non-F label member.
            equal(file_digest_bytes := digest(raw), record["label_sha256"], "selected F label hash")
            equal(len(raw), record["label_bytes"], "selected F label bytes")
            table, lines = parse_source_rows(raw)
            known = (table[:, [7, 10]] != 0).sum(axis=1)
            categories = {str(k): int(np.count_nonzero(known == k)) for k in (0, 1, 2)}
            equal(len(table), record["front_count"], "source photo target count")
            equal(categories, record["corner_counts"], "source photo availability census")
            anonymous = f"F{index:03d}"
            photos.append({"anonymous_id": anonymous, "source_id": record["id"],
                           "label_relative_path": relative, "label_sha256": file_digest_bytes,
                           "row_start": cursor, "row_stop": cursor + len(table), "front_count": len(table),
                           "source_known_categories": categories})
            rows.extend({"global_row": cursor + j, "source_id": record["id"], "anonymous_id": anonymous,
                         "source_line": line, "source_row": j} for j, line in enumerate(lines))
            labels.append(relative)
            normalized.append(table)
            cursor += len(table)
    normalized = np.concatenate(normalized, axis=0)
    known = normalized[:, [7, 10]] != 0
    census = {"photographs": len(photos), "empty_photographs": sum(p["front_count"] == 0 for p in photos),
              "fronts": len(normalized), "source_known_categories": {str(k): int(np.count_nonzero(known.sum(1) == k)) for k in (0, 1, 2)},
              "known_endpoints": int(known.sum()), "label_members_parsed": len(labels), "other_role_label_members_parsed": 0}
    for key in ("photographs", "empty_photographs", "fronts", "source_known_categories", "known_endpoints"):
        equal(census[key], protocol["scope"][key], "fixed source census " + key)
    # Match only native input quantization, independently of any native import.
    half = normalized[:, 3:5] * np.float32(.5)
    boxes = np.concatenate((normalized[:, 1:3] - half, normalized[:, 1:3] + half), axis=1)
    boxes *= np.asarray([1280, 720, 1280, 720], dtype=np.float32)
    points = normalized[:, 5:].reshape(-1, 2, 3).copy()
    points[..., :2] *= np.asarray([1280, 720], dtype=np.float32)
    return normalized, boxes, points, photos, rows, labels, census


def analytic_condition(condition, source_boxes, source_points):
    width, height = condition["canvas_width_height"]
    radians = math.radians(condition["clockwise_degrees"])
    cosine = math.cos(radians) * condition["scale"]
    sine = math.sin(radians) * condition["scale"]
    tx = condition["x_center_fraction"] * width - cosine * 640 + sine * 360
    ty = condition["y_center_fraction"] * height - sine * 640 - cosine * 360
    matrix = np.asarray([[cosine, -sine, tx], [sine, cosine, ty], [0, 0, 1]], dtype=np.float64)

    def transform(x, y):
        # Direct component equations, not native OpenCV or homogeneous matmul.
        return cosine * x - sine * y + tx, sine * x + cosine * y + ty

    source = source_boxes.astype(np.float64)
    x = np.stack((source[:, 0], source[:, 0], source[:, 2], source[:, 2]), axis=1)
    y = np.stack((source[:, 1], source[:, 3], source[:, 1], source[:, 3]), axis=1)
    x_new, y_new = transform(x, y)
    raw_boxes = np.column_stack((x_new.min(1), y_new.min(1), x_new.max(1), y_new.max(1)))
    raw_points = source_points.astype(np.float64).copy()
    raw_points[..., 0], raw_points[..., 1] = transform(source_points[..., 0].astype(np.float64),
                                                     source_points[..., 1].astype(np.float64))
    inside = ((raw_points[..., 0] >= 0) & (raw_points[..., 0] <= width)
              & (raw_points[..., 1] >= 0) & (raw_points[..., 1] <= height))
    raw_points[..., 2] *= inside
    clipped_boxes = np.maximum(raw_boxes, 0)
    clipped_boxes = np.minimum(clipped_boxes, [width, height, width, height])
    clipped_points = raw_points.copy()
    clipped_points[..., 0] = np.clip(clipped_points[..., 0], 0, width)
    clipped_points[..., 1] = np.clip(clipped_points[..., 1], 0, height)
    spans = clipped_boxes[:, 2:] - clipped_boxes[:, :2]
    old_spans = (source[:, 2:] - source[:, :2]) * condition["scale"]
    ratio = spans.prod(1) / (old_spans.prod(1) + 1e-16)
    aspect = np.maximum(spans[:, 0] / (spans[:, 1] + 1e-16), spans[:, 1] / (spans[:, 0] + 1e-16))
    predicates = np.column_stack((spans[:, 0] > 2, spans[:, 1] > 2, ratio > .1, aspect < 100))
    keep = predicates.all(1)
    x_order = (source_points[..., 2] != 0).all(1) & (raw_points[:, 0, 0] > raw_points[:, 1, 0])
    raw_spans = raw_boxes[:, 2:] - raw_boxes[:, :2]
    area_ratios = raw_spans.prod(1) / old_spans.prod(1)
    return {"matrix": matrix, "raw_boxes": raw_boxes, "raw_points": raw_points,
            "clipped_boxes": clipped_boxes, "clipped_points": clipped_points,
            "passed_predicates": predicates, "keep": keep, "raw_X_order_violations": x_order,
            "area_ratios": area_ratios}


def float32_contract_replay(condition, source_boxes, source_points):
    """Independent component arithmetic at the native precision, without native calls.

    The source contract stores each rotation coefficient and output-center
    translation as float32 before multiplying the center-shift matrix. This
    matters for strict predicates at a threshold; ideal float64 geometry is
    therefore retained as a separate comparison, not silently substituted.
    """
    width, height = condition["canvas_width_height"]
    angle = math.radians(condition["clockwise_degrees"])
    c = np.float32(condition["scale"] * math.cos(angle))
    s = np.float32(condition["scale"] * math.sin(angle))
    tx = np.float32(np.float32(-c * np.float32(640)) + np.float32(s * np.float32(360)))
    ty = np.float32(np.float32(-s * np.float32(640)) - np.float32(c * np.float32(360)))
    tx = np.float32(tx + np.float32(condition["x_center_fraction"] * width))
    ty = np.float32(ty + np.float32(condition["y_center_fraction"] * height))

    def transform(x, y):
        return (c * x - s * y) + tx, (s * x + c * y) + ty

    x = np.stack((source_boxes[:, 0], source_boxes[:, 0], source_boxes[:, 2], source_boxes[:, 2]), axis=1)
    y = np.stack((source_boxes[:, 1], source_boxes[:, 3], source_boxes[:, 1], source_boxes[:, 3]), axis=1)
    x_new, y_new = transform(x, y)
    raw_boxes = np.column_stack((x_new.min(1), y_new.min(1), x_new.max(1), y_new.max(1)))
    raw_points = source_points.copy()
    raw_points[..., 0], raw_points[..., 1] = transform(source_points[..., 0], source_points[..., 1])
    supported = ((raw_points[..., 0] >= 0) & (raw_points[..., 0] <= width)
                 & (raw_points[..., 1] >= 0) & (raw_points[..., 1] <= height))
    raw_points[..., 2] *= supported
    clipped_boxes = np.minimum(np.maximum(raw_boxes, np.float32(0)),
                               np.asarray([width, height, width, height], dtype=np.float32))
    clipped_points = raw_points.copy()
    clipped_points[..., 0] = np.clip(clipped_points[..., 0], 0, width)
    clipped_points[..., 1] = np.clip(clipped_points[..., 1], 0, height)
    scaled_source = source_boxes * np.float32(condition["scale"])
    before = scaled_source[:, 2:] - scaled_source[:, :2]
    after = clipped_boxes[:, 2:] - clipped_boxes[:, :2]
    area_ratio = (after[:, 0] * after[:, 1]) / (before[:, 0] * before[:, 1] + np.float32(1e-16))
    aspect_ratio = np.maximum(after[:, 0] / (after[:, 1] + np.float32(1e-16)),
                              after[:, 1] / (after[:, 0] + np.float32(1e-16)))
    predicates = np.column_stack((after[:, 0] > np.float32(2), after[:, 1] > np.float32(2),
                                 area_ratio > np.float32(.1), aspect_ratio < np.float32(100)))
    return {"raw_boxes": raw_boxes, "raw_points": raw_points, "clipped_boxes": clipped_boxes,
            "clipped_points": clipped_points, "passed_predicates": predicates, "keep": predicates.all(1),
            "raw_X_order_violations": (source_points[..., 2] != 0).all(1)
            & (raw_points[:, 0, 0] > raw_points[:, 1, 0])}


def overlap_pairs(boxes):
    # Scalar arithmetic over unordered local row pairs, independent of the primary broadcast implementation.
    result = set()
    boxes = np.asarray(boxes, dtype=np.float64)
    for left, right in itertools.combinations(range(len(boxes)), 2):
        a, b = boxes[left], boxes[right]
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        intersection = iw * ih
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        if union > 0 and intersection / union > .5:
            result.add((left, right))
    return result


def count_summaries(condition, analytic, source_points, photos, source_pairs, native_raw_boxes, source_boxes):
    keep, clipped_points = analytic["keep"], analytic["clipped_points"]
    source_known = source_points[..., 2] != 0
    after_canvas = clipped_points[..., 2] != 0
    lost_canvas = source_known & ~after_canvas
    lost_filter = after_canvas & ~keep[:, None]
    retained_known = after_canvas & keep[:, None]
    array_equal(lost_canvas.astype(int) + lost_filter.astype(int) + retained_known.astype(int),
                source_known.astype(int), "disjoint endpoint stage partition")
    source_category, canvas_category = source_known.sum(1), after_canvas.sum(1)
    transitions = {}
    for original in range(3):
        selected = source_category == original
        transitions[str(original)] = {str(final): int(np.count_nonzero(selected & keep & (canvas_category == final))) for final in range(3)}
        transitions[str(original)]["dropped"] = int(np.count_nonzero(selected & ~keep))
    target = {"source": len(keep), "retained": int(keep.sum()), "dropped": int((~keep).sum()),
              "invalid_retained_boxes": int(np.count_nonzero(~np.isfinite(analytic["clipped_boxes"][keep]).all(1)
                                                           | (np.diff(analytic["clipped_boxes"][keep].reshape(-1, 2, 2), axis=1) <= 0).any((1, 2))))}
    endpoint = {"source_known": int(source_known.sum()), "lost_to_canvas": int(lost_canvas.sum()),
                "canvas_surviving_lost_to_target_filter": int(lost_filter.sum()),
                "retained_known": int(retained_known.sum()), "unknown_to_known": int((after_canvas & ~source_known).sum())}
    failed = {name: int(np.count_nonzero(~analytic["passed_predicates"][:, i])) for i, name in enumerate(PREDICATES)}
    original_area = (source_boxes[:, 2:].astype(np.float64) - source_boxes[:, :2].astype(np.float64)).prod(1)
    native_spans = native_raw_boxes[:, 2:].astype(np.float64) - native_raw_boxes[:, :2].astype(np.float64)
    verified_native_ratios = native_spans.prod(1) / (original_area * condition["scale"] ** 2)
    photo_rows, median_ratios, overlap_total = [], [], Counter()
    for index, photo in enumerate(photos):
        lo, hi = photo["row_start"], photo["row_stop"]
        sl = slice(lo, hi)
        if lo != hi:
            median_ratios.append(sorted_quantiles(verified_native_ratios[sl])["median"])
        row = {"photograph": photo["anonymous_id"], "source_fronts": hi - lo,
               "retained_fronts": int(keep[sl].sum()), "dropped_fronts": int((~keep[sl]).sum()),
               "canvas_lost_endpoints": int(lost_canvas[sl].sum()), "filter_lost_endpoints": int(lost_filter[sl].sum()),
               "retained_known_endpoints": int(retained_known[sl].sum()),
               "raw_X_order_violations": int(analytic["raw_X_order_violations"][sl].sum())}
        if "centered" in condition["suites"]:
            original = source_pairs[index]
            clipped = overlap_pairs(analytic["clipped_boxes"][sl])
            retained = {(a, b) for a, b in clipped if keep[lo + a] and keep[lo + b]}
            counts = {"source_pairs": len(original), "clipped_before_filter_pairs": len(clipped),
                      "retained_pairs": len(retained), "retained_gained_pairs": len(retained - original),
                      "retained_lost_pairs": len(original - retained)}
            row["target_IoU_gt_0p5_pairs"] = counts
            overlap_total.update(counts)
        photo_rows.append(row)
    summary = {"target_counts": target, "endpoint_counts": endpoint,
               "failed_filter_predicates_overlapping": failed,
               "source_to_result_known_category_transitions": transitions,
               "raw_both_known_X_order_violations": int(analytic["raw_X_order_violations"].sum()),
               "photograph_counts": {"with_dropped_fronts": sum(row["dropped_fronts"] > 0 for row in photo_rows),
                                     "with_canvas_lost_endpoints": sum(row["canvas_lost_endpoints"] > 0 for row in photo_rows),
                                     "with_filter_lost_endpoints": sum(row["filter_lost_endpoints"] > 0 for row in photo_rows)}}
    if "centered" in condition["suites"]:
        summary["target_IoU_gt_0p5_pairs"] = dict(overlap_total)
        summary["per_photograph"] = photo_rows
    return summary, photo_rows, sorted_quantiles(verified_native_ratios), sorted_quantiles(median_ratios), verified_native_ratios


def audit(args):
    protocol, results, hashes = authenticate(args)
    conditions = expected_conditions(protocol)
    private = read_json(args.private_dir / "private-source-and-condition-ledger.json")
    source = load_f_sources(protocol, args.capsule, args.roles)
    normalized, source_boxes, source_points, photos, rows, labels, census = source
    for key, expected in (("photographs", photos), ("rows", rows), ("label_members_read", labels),
                          ("census", census), ("conditions", conditions)):
        equal(private[key], expected, "private " + key)
    equal(results["source_census"], census, "public source census")
    equal(len(results["conditions"]), len(conditions), "public condition inventory")
    tolerance = protocol["verification"]["coordinate_absolute_tolerance_pixels"]
    source_pairs = [overlap_pairs(source_boxes[p["row_start"]:p["row_stop"]]) for p in photos]
    maximum_errors = {key: 0.0 for key in ("matrix", "raw_boxes", "raw_points", "clipped_boxes", "clipped_points")}
    ratio_error, ratio_allowance, summary_error = 0.0, 0.0, 0.0
    checked_reports, all_photo_rows, tie_counts, precision_boundaries = [], [], [], []
    precision_errors = {key: 0.0 for key in ("raw_boxes", "raw_points", "clipped_boxes", "clipped_points")}
    with np.load(args.private_dir / "private-target-arrays.npz", allow_pickle=False) as archive:
        expected_names = {"source_normalized_rows", "source_boxes", "source_points", "raw_boxes", "raw_points",
                          "clipped_boxes", "clipped_points", "keep", "passed_predicates", "raw_X_order_violations",
                          "area_ratios", "matrix"}
        equal(set(archive.files), expected_names, "private numerical fields")
        ledger = {name: archive[name] for name in expected_names}
        array_equal(ledger["source_normalized_rows"], normalized, "independently parsed float32 rows")
        array_equal(ledger["source_boxes"], source_boxes, "independent source box conversion")
        array_equal(ledger["source_points"], source_points, "independent source point conversion")
        for index, condition in enumerate(conditions):
            report = results["conditions"][index]
            for key, value in condition.items():
                equal(report[key], value, "condition binding " + key)
            analytic = analytic_condition(condition, source_boxes, source_points)
            precision = float32_contract_replay(condition, source_boxes, source_points)
            for key in maximum_errors:
                error = max_error(ledger[key][index], analytic[key])
                require(error <= tolerance, f"Analytic coordinate mismatch in {key}, condition {index}")
                maximum_errors[key] = max(maximum_errors[key], error)
            for key in precision_errors:
                error = max_error(ledger[key][index], precision[key])
                require(error <= tolerance, f"Independent float32 geometry mismatch in {key}, condition {index}")
                precision_errors[key] = max(precision_errors[key], error)
            array_equal(report["native_matrix_float32"], ledger["matrix"][index], "public matrix")
            for key in ("keep", "passed_predicates", "raw_X_order_violations"):
                array_equal(ledger[key][index], precision[key], f"exact float32 discrete {key}, condition {index}")
            changed_targets, changed_predicates = np.where(precision["passed_predicates"] != analytic["passed_predicates"])
            for target, predicate in zip(changed_targets, changed_predicates):
                precision_boundaries.append({"condition": condition["id"], "predicate": PREDICATES[predicate],
                                             "photograph": rows[target]["anonymous_id"],
                                             "row_in_photograph_zero_based": rows[target]["source_row"],
                                             "ideal_float64_passed": bool(analytic["passed_predicates"][target, predicate]),
                                             "independent_float32_passed": bool(precision["passed_predicates"][target, predicate]),
                                             "changed_retention": bool(precision["keep"][target] != analytic["keep"][target]),
                                             "native_minus_ideal_retained": int(precision["keep"][target]) - int(analytic["keep"][target])})
            for key in ("raw_points", "clipped_points"):
                array_equal(ledger[key][index, ..., 2], analytic[key][..., 2], "exact availability " + key)
                array_equal(ledger[key][index, ..., 2], precision[key][..., 2], "exact float32 availability " + key)
            array_equal(analytic["raw_X_order_violations"], precision["raw_X_order_violations"], "ideal and float32 raw X order")
            source_both = (source_points[..., 2] != 0).all(1)
            native_raw_ties = source_both & (ledger["raw_points"][index, :, 0, 0] == ledger["raw_points"][index, :, 1, 0])
            analytic_raw_ties = source_both & (analytic["raw_points"][:, 0, 0] == analytic["raw_points"][:, 1, 0])
            array_equal(native_raw_ties, analytic_raw_ties, "exact raw endpoint X ties")
            surviving_both = (analytic["clipped_points"][..., 2] != 0).all(1)
            known_clip_ties = surviving_both & (analytic["clipped_points"][:, 0, 0] == analytic["clipped_points"][:, 1, 0])
            native_clip_ties = surviving_both & (ledger["clipped_points"][index, :, 0, 0] == ledger["clipped_points"][index, :, 1, 0])
            array_equal(native_clip_ties, known_clip_ties, "exact canvas-known endpoint X ties")
            tie_counts.append({"condition": condition["id"], "raw_source_both_known_ties": int(analytic_raw_ties.sum()),
                               "canvas_surviving_both_known_ties": int(known_clip_ties.sum()),
                               "retained_both_known_ties": int((known_clip_ties & precision["keep"]).sum())})
            # Use independently reproduced native-precision decisions for counts;
            # use ideal analytic geometry for centered overlap verification.
            counted = {**analytic, "keep": precision["keep"], "passed_predicates": precision["passed_predicates"]}
            summary, photo_rows, quantiles, photo_quantiles, native_ratios = count_summaries(
                condition, counted, source_points, photos, source_pairs, ledger["raw_boxes"][index], source_boxes)
            for key, expected in summary.items():
                equal(report[key], expected, "condition summary " + key)
            equal(private["per_condition_photograph_metrics"][index], photo_rows, "all-condition photograph counts")
            equal(report["native_staged_parity"]["exact_retained_row_identities"], True, "recorded native identity parity")
            equal(report["native_staged_parity"]["exact_visibility"], True, "recorded native visibility parity")
            require(report["native_staged_parity"]["box_max_abs_error_px"] <= tolerance
                    and report["native_staged_parity"]["point_max_abs_error_px"] <= tolerance, "Recorded native stage errors exceed protocol")
            require(max_error(ledger["area_ratios"][index], native_ratios) <= 1e-12, "Stored ratio calculation differs")
            summary_error = max(summary_error, compare_quantiles(report["unclipped_enclosure_area_over_scaled_source_area"],
                                                                 quantiles, 1e-12, "target ratios"))
            summary_error = max(summary_error, compare_quantiles(report["equal_photograph_distribution_of_within_photo_median_area_ratios"],
                                                                 photo_quantiles, 1e-12, "equal photograph ratios"))
            # Propagate the prespecified pixel tolerance through width*height.
            spans = analytic["raw_boxes"][:, 2:] - analytic["raw_boxes"][:, :2]
            denominator = (source_boxes[:, 2:].astype(float) - source_boxes[:, :2].astype(float)).prod(1) * condition["scale"] ** 2
            allowances = (2 * tolerance * spans.sum(1) + 4 * tolerance**2) / denominator
            errors = np.abs(native_ratios - analytic["area_ratios"])
            require(np.all(errors <= allowances), "Analytic ratio exceeds coordinate-derived error bound")
            ratio_error = max(ratio_error, float(errors.max(initial=0)))
            ratio_allowance = max(ratio_allowance, float(allowances.max(initial=0)))
            checked_reports.append(summary)
            all_photo_rows.append(photo_rows)
    stress_expected = []
    for angle in protocol["conditions"]["reported_clockwise_degrees"]:
        selected = [i for i, c in enumerate(conditions) if c["clockwise_degrees"] == angle and "rectangular_stress" in c["suites"]]
        per_photo = []
        fields = ("source_fronts", "retained_fronts", "dropped_fronts", "canvas_lost_endpoints",
                  "filter_lost_endpoints", "retained_known_endpoints", "raw_X_order_violations")
        for j, photo in enumerate(photos):
            per_photo.append({"photograph": photo["anonymous_id"],
                              **{field: sum(all_photo_rows[i][j][field] for i in selected) for field in fields}})
        stress_expected.append({"clockwise_degrees": angle, "conditions": len(selected),
                                "target_occurrences": sum(checked_reports[i]["target_counts"]["source"] for i in selected),
                                "retained_target_occurrences": sum(checked_reports[i]["target_counts"]["retained"] for i in selected),
                                "dropped_target_occurrences": sum(checked_reports[i]["target_counts"]["dropped"] for i in selected),
                                "known_endpoint_occurrences": sum(checked_reports[i]["endpoint_counts"]["source_known"] for i in selected),
                                "canvas_lost_endpoint_occurrences": sum(checked_reports[i]["endpoint_counts"]["lost_to_canvas"] for i in selected),
                                "filter_lost_endpoint_occurrences": sum(checked_reports[i]["endpoint_counts"]["canvas_surviving_lost_to_target_filter"] for i in selected),
                                "per_photograph_occurrence_totals": per_photo})
    equal(results["stress_occurrence_totals_by_angle"], stress_expected, "complete stress occurrence summaries")
    expected_execution = {"unique_conditions": 196, "get_params_calls": 196, "uniform_draws": 1568,
                          "apply_instances_calls": 196, "staged_apply_bboxes_calls": 196,
                          "staged_apply_keypoints_calls": 196, "staged_box_candidates_calls": 196,
                          "centered_suite_memberships": 14, "stress_suite_memberships": 189}
    equal(results["execution_counts"], expected_execution, "recorded execution count accounting")
    require(not any(name in sys.modules for name in ("ultralytics", "torch", "cv2", "PIL")), "Forbidden runtime imported")
    return {
        "schema": "r148-independent-target-audit-v1", "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(), "auditor_sha256": file_digest(__file__),
        "protocol_sha256": PROTOCOL_SHA256, "results_sha256": file_digest(args.results),
        "preanalysis_seal_sha256": file_digest(args.seal), "authenticated_inputs": hashes,
        "private_evidence_receipts": results["private_evidence_receipts"], "independent_source_census": census,
        "verification_counts": {"unique_conditions": len(conditions), "target_condition_records": len(conditions) * len(source_boxes),
                                "point_condition_records": len(conditions) * len(source_boxes) * 2,
                                "per_photograph_condition_summaries": len(conditions) * len(photos),
                                "centered_photograph_overlap_summaries": 14 * len(photos),
                                "stress_angle_occurrence_summaries": len(stress_expected),
                                "exact_keep_masks": True, "exact_individual_filter_predicates": True,
                                "exact_known_endpoint_flags": True, "exact_stage_separated_endpoint_counts": True,
                                "exact_source_to_result_category_transitions": True, "exact_raw_X_order_flags": True},
        "maximum_absolute_errors": {"coordinate_tolerance_pixels": tolerance,
                                    "analytic_geometry_pixels": maximum_errors,
                                    "independent_float32_geometry_pixels": precision_errors,
                                    "analytic_area_ratio": ratio_error,
                                    "maximum_area_ratio_allowance_from_coordinate_tolerance": ratio_allowance,
                                    "ratio_quantile_reaggregation": summary_error},
        "ideal_float64_vs_native_precision_filter_boundaries": {
            "explanation": "Strict filter predicates can change at a threshold after float32 rounding. All native decisions are independently reproduced with float32 contract arithmetic; ideal float64 differences are preserved here.",
            "predicate_occurrences": len(precision_boundaries),
            "retention_occurrences": sum(row["changed_retention"] for row in precision_boundaries),
            "native_minus_ideal_retained_target_occurrences": sum(row["native_minus_ideal_retained"] for row in precision_boundaries),
            "details": precision_boundaries,
        },
        "supplementary_endpoint_X_tie_check": {
            "purpose": "The sealed primary X-order metric counts strict reversals. This independent supplementary check separately counts exact ties without repairing slots.",
            "raw_source_both_known_tie_occurrences": sum(row["raw_source_both_known_ties"] for row in tie_counts),
            "canvas_surviving_both_known_tie_occurrences": sum(row["canvas_surviving_both_known_ties"] for row in tie_counts),
            "retained_both_known_tie_occurrences": sum(row["retained_both_known_ties"] for row in tie_counts),
            "per_condition": tie_counts,
        },
        "verification_method": {
            "source": "Fresh TXT parser; authenticate and open only the 113 selected F label members. Match native float32 input conversion independently.",
            "geometry": "Float64 analytic clockwise rotation component equations and a separate float32 contract replay; independent four-corner enclosure, inclusive clipping and native-contract filter equations.",
            "discrete": "All per-target keep decisions and individual predicates agree exactly with the independent float32 replay. Availability/order flags agree with both ideal float64 and float32 calculations. Every per-photo count agrees exactly.",
            "overlaps": "Independent scalar unordered-pair IoU on analytic geometry for all 14 centered conditions and 113 photograph identities.",
            "ratios": "Analytic target ratios must satisfy a bound propagated from the fixed pixel tolerance; quantiles are separately recomputed from the verified native float32 geometry by manual sorted interpolation.",
            "imports": "Python standard library and NumPy only; primary analyzer and native computational functions are not imported.",
        },
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "scope": {"source_label_files_parsed": 113, "other_role_label_files_parsed": 0, "source_images_read": 0,
                  "models_loaded": 0, "detector_forwards": 0, "training_updates": 0},
        "limitations": [
            "Both implementations use the same authenticated source annotations and the same declared native transformation contract.",
            "The source and point semantics are not independently reannotated; no image is inspected and no rotated silhouette tightness is certified.",
            "The audit verifies recorded file identities and the preanalysis declaration, not an external timestamp or a complete historical training replay.",
            "Condition totals describe the completed ledger, not previous invocations that may have stopped at an input or import-path guard.",
            "Native canvas availability includes x=width and y=height; it is not substituted for a half-open original-source support diagnostic used in prior experiments.",
            "Float64 analytic geometry is compared with recorded float32 native geometry within 0.001 pixels; this is arithmetic tolerance, unrelated to the user's five-pixel diagnostic checkpoint.",
            "The deterministic stress grid describes conditional outcomes, not event probabilities, training exposure frequencies, detection accuracy, or generalization.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=EVIDENCE / "protocol.json")
    parser.add_argument("--capsule", type=Path, default=ROOT / "docs/thesis/evidence/detector-holdout-r144/inputs.zip")
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--seal", type=Path, default=EVIDENCE / "preanalysis-seal.json")
    parser.add_argument("--results", type=Path, default=EVIDENCE / "results.json")
    parser.add_argument("--output", type=Path, default=EVIDENCE / "independent-audit.json")
    args = parser.parse_args()
    result = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json_bytes(result))
    print(json.dumps({"status": result["status"], "verification_counts": result["verification_counts"],
                      "maximum_absolute_errors": result["maximum_absolute_errors"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
