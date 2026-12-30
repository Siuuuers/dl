#!/usr/bin/env python3
"""Audit pinned native affine target mechanics; never construct a detector.

Only authenticated detector_fit labels are parsed. Coordinates and source
identities stay in the private ledger; published results contain aggregates and
anonymous photograph IDs. The stress grid is not a training-exposure estimate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform
from unittest.mock import patch
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/rotation-targets-r148"
PROTOCOL_PATH = EVIDENCE / "protocol.json"
PROTOCOL_SHA256 = "93cd6ca3963e993a4ab93c7d6afc3729dfd635fba01a7d2c8b2657522fec6db3"
WIDTH, HEIGHT = 1280, 720
ANGLES = (-20, -10, -5, 0, 5, 10, 20)
TOLERANCE = 0.001


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value))


def fixed_protocol():
    raw = PROTOCOL_PATH.read_bytes()
    need(sha(raw) == PROTOCOL_SHA256, "Fixed R148 protocol differs")
    return json.loads(raw)


def load_native(native_root):
    """Authenticate source before native import; no model/dataset is created."""
    native_root = Path(native_root).resolve()
    expected = fixed_protocol()["authenticated_inputs"]["native_sources"]
    for relative, digest in expected.items():
        need(sha((native_root / relative).read_bytes()) == digest,
             f"Native source differs: {relative}")
    from ultralytics.data import augment
    from ultralytics.utils.instance import Instances
    need(Path(augment.__file__).resolve() == native_root / "data/augment.py",
         "Imported native augment path differs from authenticated path")
    need(importlib.metadata.version("ultralytics") == "8.4.182", "Native version differs")
    return augment, Instances


def conditions():
    result = []
    for angle, scale, tx, ty in itertools.product(ANGLES, (.85, 1., 1.15), (.45, .5, .55), (.45, .5, .55)):
        centered = scale == 1 and tx == ty == .5
        result.append({"id": f"R_cw{angle:+03d}_s{round(scale*100):03d}_x{round(tx*100):02d}_y{round(ty*100):02d}",
                       "clockwise_degrees": angle, "scale": scale, "x_center_fraction": tx,
                       "y_center_fraction": ty, "canvas_width_height": [1280, 736],
                       "suites": ["rectangular_stress"] + (["centered"] if centered else [])})
    for angle in ANGLES:
        result.append({"id": f"L_cw{angle:+03d}_s100_x50_y50", "clockwise_degrees": angle,
                       "scale": 1., "x_center_fraction": .5, "y_center_fraction": .5,
                       "canvas_width_height": [1472, 1472], "suites": ["centered"]})
    need(len(result) == 196 and len({r["id"] for r in result}) == 196, "Condition inventory differs")
    return result


def native_params(augment, condition):
    """Obtain the actual float32 native matrix, forcing only its eight draws."""
    rp = augment.RandomPerspective(degrees=20, translate=.05, scale=.15,
                                   shear=0, perspective=0, size=(1280, 1280), preserve_obb=False)
    width, height = condition["canvas_width_height"]
    draws = [0., 0., -condition["clockwise_degrees"], condition["scale"], 0., 0.,
             condition["x_center_fraction"], condition["y_center_fraction"]]
    with patch.object(augment.random, "uniform", side_effect=draws) as uniform:
        params = rp.get_params({"img": np.zeros((HEIGHT, WIDTH, 3), np.uint8),
                                "rect_shape": (height, width)})
    expected_bounds = [(0, 0), (0, 0), (-20, 20), (.85, 1.15), (0, 0), (0, 0), (.45, .55), (.45, .55)]
    need(uniform.call_count == 8, "Native random draw count differs")
    need([call.args for call in uniform.call_args_list] == expected_bounds, "Native random draw bounds/order differ")
    need(params["M"].dtype == np.float32 and params["size"] == (width, height), "Native parameter shape/dtype differs")
    return rp, params


def make_instances(Instances, normalized_rows):
    return Instances(normalized_rows[:, 1:5].copy(),
                     segments=np.zeros((0, 1000, 2), np.float32),
                     keypoints=normalized_rows[:, 5:].reshape(-1, 2, 3).copy(),
                     bbox_format="xywh", normalized=True)


def pixel_instances(Instances, normalized_rows):
    instance = make_instances(Instances, normalized_rows)
    instance.convert_bbox(format="xyxy")
    instance.denormalize(WIDTH, HEIGHT)
    return instance


def read_sources(capsule_path, roles_path, Instances):
    """Read only the 113 fit label members, after authenticating all inputs."""
    expected = fixed_protocol()["authenticated_inputs"]
    need(sha(Path(capsule_path).read_bytes()) == expected["r144_inputs_zip_sha256"], "R144 capsule differs")
    need(sha(Path(roles_path).read_bytes()) == expected["r144_role_manifest_sha256"], "R144 role manifest differs")
    need(sha((ROOT / "docs/thesis/evidence/detector-holdout-r144/protocol.json").read_bytes())
         == expected["r144_protocol_sha256"], "R144 protocol differs")
    need(sha((ROOT / "scripts/evaluate_pose.py").read_bytes()) == expected["source_parser_sha256"], "Source parser differs")
    from evaluate_pose import parse_pose_labels
    roles = json.loads(Path(roles_path).read_text())
    records = sorted((r for r in roles["records"] if r["role"] == "detector_fit"), key=lambda r: r["id"])
    need(len(records) == 113 and {r["id"] for r in records} == set(roles["split"]["detector_fit"]),
         "F source membership differs")
    rows, photos, row_records, label_reads = [], [], [], []
    cursor = 0
    with zipfile.ZipFile(capsule_path) as archive:
        need(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate archive names")
        for index, record in enumerate(records, 1):
            need((record["width"], record["height"]) == (WIDTH, HEIGHT), "Source dimensions differ")
            raw = archive.read(record["label_relative_path"])
            label_reads.append(record["label_relative_path"])
            need(len(raw) == record["label_bytes"] and sha(raw) == record["label_sha256"], "Selected label hash differs")
            gold = parse_pose_labels(raw.decode(), WIDTH, HEIGHT, record["id"])
            counts = Counter(sum(p[2] == 2 for p in g["keypoints"]) for g in gold)
            need(len(gold) == record["front_count"]
                 and all(counts[k] == record["corner_counts"][str(k)] for k in (0, 1, 2)), "Selected label census differs")
            line_rows = [(line_no, [float(v) for v in line.split()])
                         for line_no, line in enumerate(raw.decode().splitlines(), 1) if line.strip()]
            normalized = np.array([values for _, values in line_rows], dtype=np.float32).reshape(-1, 11)
            rows.append(normalized)
            photos.append({"anonymous_id": f"F{index:03d}", "source_id": record["id"],
                           "label_relative_path": record["label_relative_path"], "label_sha256": record["label_sha256"],
                           "row_start": cursor, "row_stop": cursor + len(gold),
                           "front_count": len(gold), "source_known_categories": {str(k): counts[k] for k in (0, 1, 2)}})
            row_records.extend({"global_row": cursor + j, "source_id": record["id"],
                                "anonymous_id": f"F{index:03d}", "source_line": line_no,
                                "source_row": j} for j, (line_no, _) in enumerate(line_rows))
            cursor += len(gold)
    normalized_rows = np.concatenate(rows, axis=0)
    known = normalized_rows[:, 5:].reshape(-1, 2, 3)[..., 2] != 0
    census = {"photographs": len(photos), "empty_photographs": sum(p["front_count"] == 0 for p in photos),
              "fronts": len(normalized_rows), "source_known_categories": {str(k): int((known.sum(1) == k).sum()) for k in (0, 1, 2)},
              "known_endpoints": int(known.sum()), "label_members_parsed": len(label_reads), "other_role_label_members_parsed": 0}
    scope = fixed_protocol()["scope"]
    need(all(census[k] == scope[k] for k in ("photographs", "empty_photographs", "fronts", "source_known_categories", "known_endpoints")),
         "Fixed F113 census differs")
    pixel = pixel_instances(Instances, normalized_rows)
    private = {"schema": "r148-private-source-ledger-v1", "photographs": photos, "rows": row_records,
               "label_members_read": label_reads, "census": census}
    return normalized_rows, pixel.bboxes.copy(), pixel.keypoints.copy(), photos, private, census


def filter_predicates(source_boxes, clipped_boxes, scale):
    """Separate the native predicates, using its float32 scaled source boxes."""
    scaled = source_boxes.copy()
    scaled[:, [0, 2]] *= scale
    scaled[:, [1, 3]] *= scale
    w1, h1 = scaled[:, 2] - scaled[:, 0], scaled[:, 3] - scaled[:, 1]
    w2, h2 = clipped_boxes[:, 2] - clipped_boxes[:, 0], clipped_boxes[:, 3] - clipped_boxes[:, 1]
    aspect = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
    return scaled, np.stack((w2 > 2, h2 > 2, w2 * h2 / (w1 * h1 + 1e-16) > .1, aspect < 100), axis=1)


def max_error(left, right):
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)), initial=0))


def target_overlap_pairs(boxes):
    """Unordered within-photograph pairs only; no predicted detections."""
    if len(boxes) < 2:
        return set()
    low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    extent = np.maximum(high - low, 0)
    intersection = extent[..., 0] * extent[..., 1]
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    union = area[:, None] + area[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    return set(zip(*np.where(np.triu(iou > .5, k=1))))


def quantiles(values):
    if not len(values):
        return None
    return {key: float(value) for key, value in zip(("min", "q25", "median", "q75", "max"),
                                                   np.quantile(values, [0, .25, .5, .75, 1]))}


def run_condition(augment, Instances, condition, normalized_rows, source_boxes, source_points, photos):
    rp, params = native_params(augment, condition)
    matrix, size = params["M"], params["size"]
    source_known = source_points[..., 2] != 0
    # Stage outputs are copied because apply_keypoints/Instances.clip can mutate visibility.
    raw_boxes = rp.apply_bboxes(source_boxes.copy(), matrix)
    raw_points = rp.apply_keypoints(source_points.copy(), matrix, size)
    before_filter = Instances(raw_boxes.copy(), segments=np.zeros((0, 1000, 2), np.float32),
                              keypoints=raw_points.copy(), bbox_format="xyxy", normalized=False)
    before_filter.clip(*size, preserve_obb=False)
    clipped_boxes, clipped_points = before_filter.bboxes.copy(), before_filter.keypoints.copy()
    scaled, predicates = filter_predicates(source_boxes, clipped_boxes, params["scale"])
    keep = rp.box_candidates(scaled.T, clipped_boxes.T, area_thr=.1)
    need(np.array_equal(keep, predicates.all(axis=1)), "Separated filter predicates differ from native")
    # cls is a passive identity carrier in this geometry-only call; the method only slices it.
    # These IDs are never used as training classes or sent to any detector/loss.
    native = rp.apply_instances({"cls": np.arange(len(source_boxes), dtype=np.float32)[:, None],
                                 "instances": make_instances(Instances, normalized_rows)}, params)
    retained_rows = native["cls"].reshape(-1).astype(np.int64)
    need(np.array_equal(retained_rows, np.flatnonzero(keep)), "Native retained row identities differ")
    box_error = max_error(native["instances"].bboxes, clipped_boxes[keep])
    point_error = max_error(native["instances"].keypoints[..., :2], clipped_points[keep, :, :2])
    need(box_error <= TOLERANCE and point_error <= TOLERANCE, "Staged/native coordinate parity failed")
    need(np.array_equal(native["instances"].keypoints[..., 2], clipped_points[keep, :, 2]), "Native visibility parity failed")
    canvas_known = clipped_points[..., 2] != 0
    canvas_lost = source_known & ~canvas_known
    filter_lost = canvas_known & ~keep[:, None]
    final_known = canvas_known & keep[:, None]
    need(not np.any(canvas_known & ~source_known), "An unknown endpoint became known")
    need(np.array_equal(source_known, canvas_lost | filter_lost | final_known), "Endpoint stages do not partition source known points")
    source_category = source_known.sum(1)
    result_category = canvas_known.sum(1)
    transitions = {str(k): {str(j): int(((source_category == k) & keep & (result_category == j)).sum()) for j in (0, 1, 2)}
                   | {"dropped": int(((source_category == k) & ~keep).sum())} for k in (0, 1, 2)}
    x_order = (source_category == 2) & (raw_points[:, 0, 0] > raw_points[:, 1, 0])
    enclosure_area = np.prod(raw_boxes[:, 2:].astype(np.float64) - raw_boxes[:, :2].astype(np.float64), axis=1)
    source_area = np.prod(source_boxes[:, 2:].astype(np.float64) - source_boxes[:, :2].astype(np.float64), axis=1)
    area_ratios = enclosure_area / (source_area * condition["scale"] ** 2)
    photo_medians, photo_rows = [], []
    overlap_totals = Counter()
    for photo in photos:
        start, stop = photo["row_start"], photo["row_stop"]
        sl = slice(start, stop)
        if stop > start:
            photo_medians.append(float(np.median(area_ratios[sl])))
        row = {"photograph": photo["anonymous_id"], "source_fronts": stop - start,
               "retained_fronts": int(keep[sl].sum()), "dropped_fronts": int((~keep[sl]).sum()),
               "canvas_lost_endpoints": int(canvas_lost[sl].sum()), "filter_lost_endpoints": int(filter_lost[sl].sum()),
               "retained_known_endpoints": int(final_known[sl].sum()), "raw_X_order_violations": int(x_order[sl].sum())}
        if "centered" in condition["suites"]:
            original_pairs = target_overlap_pairs(source_boxes[sl])
            clipped_pairs = target_overlap_pairs(clipped_boxes[sl])
            kept_pairs = {pair for pair in clipped_pairs if keep[start + pair[0]] and keep[start + pair[1]]}
            overlap = {"source_pairs": len(original_pairs), "clipped_before_filter_pairs": len(clipped_pairs),
                       "retained_pairs": len(kept_pairs), "retained_gained_pairs": len(kept_pairs - original_pairs),
                       "retained_lost_pairs": len(original_pairs - kept_pairs)}
            overlap_totals.update(overlap)
            row["target_IoU_gt_0p5_pairs"] = overlap
        photo_rows.append(row)
    retained_boxes = clipped_boxes[keep]
    invalid = (~np.isfinite(retained_boxes).all(1)
               | (retained_boxes[:, 2] <= retained_boxes[:, 0]) | (retained_boxes[:, 3] <= retained_boxes[:, 1])
               | (retained_boxes[:, :2] < 0).any(1)
               | (retained_boxes[:, [0, 2]] > size[0]).any(1) | (retained_boxes[:, [1, 3]] > size[1]).any(1))
    report = {**condition, "native_matrix_float32": matrix.tolist(),
              "target_counts": {"source": len(source_boxes), "retained": int(keep.sum()), "dropped": int((~keep).sum()),
                                "invalid_retained_boxes": int(invalid.sum())},
              "failed_filter_predicates_overlapping": {name: int((~predicates[:, index]).sum())
                  for index, name in enumerate(("width_gt_2", "height_gt_2", "area_ratio_gt_0p10", "aspect_lt_100"))},
              "endpoint_counts": {"source_known": int(source_known.sum()), "lost_to_canvas": int(canvas_lost.sum()),
                                  "canvas_surviving_lost_to_target_filter": int(filter_lost.sum()),
                                  "retained_known": int(final_known.sum()), "unknown_to_known": int((canvas_known & ~source_known).sum())},
              "source_to_result_known_category_transitions": transitions,
              "raw_both_known_X_order_violations": int(x_order.sum()),
              "unclipped_enclosure_area_over_scaled_source_area": quantiles(area_ratios),
              "equal_photograph_distribution_of_within_photo_median_area_ratios": quantiles(photo_medians),
              "photograph_counts": {"with_dropped_fronts": sum(r["dropped_fronts"] > 0 for r in photo_rows),
                                    "with_canvas_lost_endpoints": sum(r["canvas_lost_endpoints"] > 0 for r in photo_rows),
                                    "with_filter_lost_endpoints": sum(r["filter_lost_endpoints"] > 0 for r in photo_rows)},
              "native_staged_parity": {"box_max_abs_error_px": box_error, "point_max_abs_error_px": point_error,
                                       "exact_retained_row_identities": True, "exact_visibility": True}}
    if "centered" in condition["suites"]:
        report["target_IoU_gt_0p5_pairs"] = dict(overlap_totals)
        report["per_photograph"] = photo_rows
    arrays = {"raw_boxes": raw_boxes, "raw_points": raw_points, "clipped_boxes": clipped_boxes,
              "clipped_points": clipped_points, "keep": keep, "passed_predicates": predicates,
              "raw_X_order_violations": x_order, "area_ratios": area_ratios, "matrix": matrix}
    return report, arrays, photo_rows


def verify_seal(seal_path):
    seal = json.loads(Path(seal_path).read_text())
    expected = {"protocol.json": sha(PROTOCOL_PATH.read_bytes()),
                "scripts/audit_rotation_targets_r148.py": sha(Path(__file__).read_bytes()),
                "tests/test_audit_rotation_targets_r148.py": sha((ROOT / "tests/test_audit_rotation_targets_r148.py").read_bytes())}
    need(seal["sealed_sha256"] == expected, "Preanalysis sealed files differ")
    need(expected["protocol.json"] == PROTOCOL_SHA256, "Protocol differs from analyzer constant")
    need(seal["source_target_analysis_started"] is False, "Seal does not describe preanalysis state")
    return seal


def run(args):
    seal = verify_seal(args.seal)
    augment, Instances = load_native(args.native_root)
    normalized, source_boxes, source_points, photos, private, census = read_sources(args.capsule, args.roles, Instances)
    fixed = conditions()
    reports, arrays, photo_tables = [], [], []
    for condition in fixed:
        report, ledger, photo_table = run_condition(augment, Instances, condition, normalized,
                                                   source_boxes, source_points, photos)
        reports.append(report)
        arrays.append(ledger)
        photo_tables.append(photo_table)
    private_dir = Path(args.private_output)
    private_dir.mkdir(parents=True, exist_ok=True)
    private["conditions"] = fixed
    private["per_condition_photograph_metrics"] = photo_tables
    private["numerical_ledger_array_notes"] = {
        "raw_points": "Post-native transform and outside visibility masking, before coordinate clipping; raw coordinates remain available.",
        "clipped_points": "Native canvas clipping and masking before whole-target filtering.",
        "keep": "Native box_candidates result, identical to apply_instances retained row identities.",
        "passed_predicates": "Columns: width>2, height>2, area_ratio>.10, aspect<100. Failures overlap.",
        "matrix": "One actual native float32 matrix per unique condition.",
        "array_axes": "Condition index follows conditions; target row index follows rows. This is numerical batching only."}
    private_path = private_dir / "private-source-and-condition-ledger.json"
    write_json(private_path, private)
    ledger_path = private_dir / "private-target-arrays.npz"
    np.savez_compressed(ledger_path, source_normalized_rows=normalized, source_boxes=source_boxes,
                        source_points=source_points, **{key: np.stack([a[key] for a in arrays]) for key in arrays[0]})
    stress = []
    for angle in ANGLES:
        selected = [(report, table) for report, table in zip(reports, photo_tables)
                    if report["clockwise_degrees"] == angle and "rectangular_stress" in report["suites"]]
        field_names = ("source_fronts", "retained_fronts", "dropped_fronts", "canvas_lost_endpoints",
                       "filter_lost_endpoints", "retained_known_endpoints", "raw_X_order_violations")
        per_photo = [{"photograph": photo["anonymous_id"],
                      **{field: sum(table[j][field] for _, table in selected) for field in field_names}}
                     for j, photo in enumerate(photos)]
        stress.append({"clockwise_degrees": angle, "conditions": len(selected),
                       "target_occurrences": sum(r["target_counts"]["source"] for r, _ in selected),
                       "retained_target_occurrences": sum(r["target_counts"]["retained"] for r, _ in selected),
                       "dropped_target_occurrences": sum(r["target_counts"]["dropped"] for r, _ in selected),
                       "known_endpoint_occurrences": sum(r["endpoint_counts"]["source_known"] for r, _ in selected),
                       "canvas_lost_endpoint_occurrences": sum(r["endpoint_counts"]["lost_to_canvas"] for r, _ in selected),
                       "filter_lost_endpoint_occurrences": sum(r["endpoint_counts"]["canvas_surviving_lost_to_target_filter"] for r, _ in selected),
                       "per_photograph_occurrence_totals": per_photo})
    result = {"schema": "rotation-target-audit-r148-results-v1", "status": "complete",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": PROTOCOL_SHA256, "preanalysis_seal_sha256": sha(Path(args.seal).read_bytes()),
              "sealed_sha256": seal["sealed_sha256"], "source_census": census,
              "native_source_sha256": fixed_protocol()["authenticated_inputs"]["native_sources"],
              "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                          "ultralytics": importlib.metadata.version("ultralytics"),
                          "torch": importlib.metadata.version("torch"), "platform": platform.platform()},
              "execution_counts": {"unique_conditions": len(fixed), "get_params_calls": len(fixed),
                                   "uniform_draws": 8 * len(fixed), "apply_instances_calls": len(fixed),
                                   "staged_apply_bboxes_calls": len(fixed), "staged_apply_keypoints_calls": len(fixed),
                                   "staged_box_candidates_calls": len(fixed),
                                   "centered_suite_memberships": sum("centered" in c["suites"] for c in fixed),
                                   "stress_suite_memberships": sum("rectangular_stress" in c["suites"] for c in fixed)},
              "conditions": reports, "stress_occurrence_totals_by_angle": stress,
              "private_evidence_receipts": {
                  private_path.name: {"sha256": sha(private_path.read_bytes()), "bytes": private_path.stat().st_size},
                  ledger_path.name: {"sha256": sha(ledger_path.read_bytes()), "bytes": ledger_path.stat().st_size}},
              "interpretation_limits": fixed_protocol()["interpretation_limits"],
              "measurement_notes": {"native_condition_calls": "Excludes focused fixture calls; counts full-source unique-condition executions only.",
                  "stress_occurrences": "Each target/endpoint repeats across 27 fixed draws per angle; no event probability or training frequency is estimated.",
                  "source_conversion": "Validated text is cast to float32 normalized xywh/keypoints and converted/denormalized by native Instances, with no prior LetterBox.",
                  "target_overlap": "Within-photo IoU>0.50 target-box pairs; not outputs of a detector and not false positives.",
                  "five_pixels": "An existing secondary accuracy diagnostic, not the arithmetic verification tolerance.",
                  "coordinate_tolerance_px": TOLERANCE}}
    write_json(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule", type=Path, default=ROOT / "docs/thesis/evidence/detector-holdout-r144/inputs.zip")
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--seal", type=Path, default=EVIDENCE / "preanalysis-seal.json")
    parser.add_argument("--output", type=Path, default=EVIDENCE / "results.json")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "source_census": result["source_census"],
                      "execution_counts": result["execution_counts"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
