#!/usr/bin/env python3
"""Authenticate cached R146 views and report fixed endpoint/box-proxy diagnostics.

No model, image or dense-array numerical runtime is imported. Native arrays are
verified as artifact bytes; measurements use the authenticated native/final
records. Detailed identities and coordinates are written only outside Git.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path, PurePosixPath
import statistics

from orientation_sensitivity_r146 import (ANGLES, PAIR_RADII, ROOT, affine_for, canonical,
    inverse_predictions, need, score_ordered_pairs, score_proxy_boxes, select_panel,
    sha, transform_gold)

HEADS = ("one2many", "one2one")
VIEWS = ("original", *(f"canvas_{a}" for a in ANGLES))
STAGES = ("native", "final")
BINDINGS = ("protocol_sha256", "source_seal_sha256", "model_sha256", "role_manifest_sha256",
            "native_diagnostic_sha256", "new_sources_sha256", "panel_sha256")


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def checked(path, digest):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path.read_bytes()) == digest,
         "Artifact identity differs: " + path.name)
    return path


def authenticate(args):
    protocol = read_json(checked(args.protocol, args.protocol_sha256))
    need(protocol["schema"] == "r146-frozen-orientation-sensitivity-protocol-v1"
         and protocol["views"]["canvas_clockwise_degrees"] == list(ANGLES)
         and protocol["views"]["canvas_width_height"] == [1472, 1472]
         and protocol["primary_endpoint_metric"]["radii_original_pixels"] == list(PAIR_RADII)
         and protocol["inference"]["confidence_strictly_greater_than"] == .25
         and protocol["secondary_enclosure_proxy"]["matching_iou"] == .5,
         "Fixed diagnostic protocol differs")
    seal = read_json(args.source_seal)
    need(seal["protocol_sha256"] == args.protocol_sha256, "Seal/protocol binding differs")
    required = {"scripts/orientation_sensitivity_r146.py", "scripts/run_orientation_sensitivity_r146.py",
                "scripts/analyze_orientation_sensitivity_r146.py", "scripts/pose_scoring.py"}
    need(required <= set(seal["files_sha256"]), "Source seal omits an analyzed implementation")
    for relative, digest in seal["files_sha256"].items():
        need(not PurePosixPath(relative).is_absolute() and ".." not in PurePosixPath(relative).parts,
             "Unsafe implementation path")
        checked(ROOT / relative, digest)
    panel_manifest, panel, gold = select_panel(args.capsule, args.roles)
    need(panel_manifest["totals"] == {"photographs": 8, "occupied_photographs": 6,
         "empty_photographs": 2, "fronts": 146, "known_endpoints": 278,
         "corner_counts": {"0": 4, "1": 6, "2": 136}}, "Fixed panel denominators differ")
    run = args.run_directory.resolve()
    receipt = read_json(run / "receipt.json")
    need(receipt["schema"] == "r146-frozen-view-receipt-v1" and receipt["status"] == "complete"
         and receipt["failure"] is None and receipt["parity_passed"] is True
         and receipt["model_deserializations"] == 1 and receipt["actual_model_forwards"] == 49
         and receipt["study_forwards"] == 48 and receipt["model_state_unchanged"] is True,
         "Required frozen-view execution is incomplete or differs")
    for key in ("optimizer_updates", "helper_fits", "threshold_searches", "DEV_forwards",
                "C_transformed_forwards", "study_label_files_parsed"):
        need(receipt[key] == 0, "Execution phase boundary differs: " + key)
    need(receipt["model_state_before_sha256"] == receipt["model_state_after_sha256"]
         == protocol["inputs"]["loaded_FP32_state_sha256"], "Frozen state binding differs")
    expected = {"protocol_sha256": args.protocol_sha256,
                "source_seal_sha256": sha(args.source_seal.read_bytes()),
                "model_sha256": protocol["inputs"]["model_sha256"],
                "role_manifest_sha256": protocol["inputs"]["roles_sha256"],
                "native_diagnostic_sha256": protocol["inputs"]["native_diagnostic_sha256"],
                "new_sources_sha256": seal["files_sha256"], "panel_sha256": sha(canonical(panel))}
    need(all(receipt[key] == value for key, value in expected.items()), "Execution input binding differs")
    inventory = receipt["output_inventory"]
    for relative, entry in inventory.items():
        need(not PurePosixPath(relative).is_absolute() and ".." not in PurePosixPath(relative).parts
             and "\\" not in relative, "Unsafe execution inventory path")
        path = checked(run / relative, entry["sha256"])
        need(path.stat().st_size == entry["bytes"], "Execution inventory byte count differs")
    actual = {p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()}
    need(actual == set(inventory) | {"receipt.json"}, "Unrecorded execution file or missing artifact")
    plan, predictions, traces = (read_json(run / name) for name in
                                 ("plan.json", "predictions.json.gz", "traces.json"))
    need(plan["schema"] == "r146-frozen-view-plan-v1"
         and predictions["schema"] == "r146-frozen-view-predictions-v1",
         "Execution payload schemas differ")
    for value in (plan, predictions):
        need(all(value[key] == expected[key] for key in BINDINGS), "Execution payload binding differs")
    need(plan["panel"] == panel and plan["views"] == list(VIEWS)
         and plan["planned_model_forwards"] == 49
         and predictions["model_state_sha256"] == protocol["inputs"]["loaded_FP32_state_sha256"]
         and predictions["raw_keypoints_clamped"] is False
         and predictions["study_label_files_parsed"] == 0
         and predictions["reference_specific_angle_selection"] is False,
         "Panel, view or raw-coordinate contract differs")
    need(len(traces) == 49 and [t["forward_number"] for t in traces] == list(range(1, 50)),
         "Recorded forward sequence differs")
    need(receipt["forward_input_shapes"] == [t["input_shape"] for t in traces],
         "Receipt/trace forward input shapes differ")
    need(traces[0]["view"] == "parity_original" and read_json(run / "parity.json")["passed"] is True,
         "Original-view parity gate differs")
    trace_map = {(t["image_id"], t["view"]): t for t in traces[1:]}
    need(len(trace_map) == 48 and set(predictions["images"]) == {r["id"] for r in panel},
         "Completed study membership differs")
    for record in panel:
        frames = predictions["images"][record["id"]]
        need(set(frames) == set(VIEWS), "A planned view is missing or an extra view was added")
        for view in VIEWS:
            frame, trace = frames[view], trace_map[record["id"], view]
            original = view == "original"
            matrix = [[1., 0., 0.], [0., 1., 0.]] if original else affine_for(int(view.split("_")[1]))
            expected_shape, candidates = ([1, 3, 736, 1280], 19320) if original else ([1, 3, 1472, 1472], 44436)
            need(frame["view"] == view and frame["source_to_view_affine"] == matrix
                 and trace["source_to_view_affine"] == matrix and trace["input_shape"] == expected_shape
                 and frame["raw_keypoints_clamped"] is False,
                 "View geometry, input shape or raw-point contract differs")
            dense_path = "dense/" + trace["dense_arrays_file"]
            need(frame["dense_arrays_file"] == dense_path
                 and inventory[dense_path]["sha256"] == trace["dense_arrays_sha256"],
                 "Dense-array artifact binding differs")
            for head in HEADS:
                h, ht = frame[head], trace["heads"][head]
                need(ht["decoded_shape"] == [1, 11, candidates]
                     and h["native_anchor_ids"] == ht["native_anchor_ids"]
                     and h["final_anchor_ids"] == ht["final_anchor_ids"], "Head trace/record binding differs")
                for records_key, anchors_key, number_key in (
                        ("native_predictions", "native_anchor_ids", "native_outputs_above_025"),
                        ("predictions", "final_anchor_ids", "final_outputs")):
                    rows, anchors = h[records_key], h[anchors_key]
                    need(len(rows) == len(anchors) == len(set(anchors)) == ht[number_key]
                         and len(rows) <= 300 and all(isinstance(a, int) and 0 <= a < candidates for a in anchors)
                         and all(row["confidence"] > .25 for row in rows), "Fixed native output contract differs")
                retained = h["suppression"]["retained_native_prediction_indices"]
                need(h["predictions"] == [h["native_predictions"][i] for i in retained]
                     and h["final_anchor_ids"] == [h["native_anchor_ids"][i] for i in retained],
                     "Final outputs are not the recorded native subset")
    authentication = {**expected, "receipt_sha256": sha((run / "receipt.json").read_bytes()),
        "predictions_sha256": sha((run / "predictions.json.gz").read_bytes()),
        "traces_sha256": sha((run / "traces.json").read_bytes()),
        "verified_execution_files": len(inventory), "verified_study_views": 48,
        "analysis_source_sha256": sha(Path(__file__).read_bytes()),
        "dense_array_scope": "All stored NPZ bytes verified by hash; no numerical dense-array scoring in this analyzer.",
        "model_scope": "Execution receipt and immutable model/state bindings; no model deserialization in cached analysis."}
    return authentication, panel_manifest, panel, gold, predictions["images"], receipt


def invalid_box_reason(row):
    box = row.get("bbox_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return "missing_or_wrong_box_shape"
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
        return "nonfinite_box"
    if box[2] <= box[0] or box[3] <= box[1]:
        return "nonpositive_box_extent"
    return None


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo])


def error_summary(errors):
    return {"count": len(errors), "median_px": quantile(errors, .5),
            "p95_px": quantile(errors, .95), "mean_px": statistics.mean(errors) if errors else None}


def valid_original_point(point):
    return len(point) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in point) \
        and point[2] >= .5 and 0 <= point[0] < 1280 and 0 <= point[1] < 720


def original_support_corners(gold, inverse_records, proxy_matches):
    """Corner availability/errors under proxy owners, using ORIGINAL raw-point support."""
    errors, pairs, points = [], [], []
    known = sum(p[2] == 2 for row in gold for p in row["keypoints"])
    complete = sum(all(p[2] == 2 for p in row["keypoints"]) for row in gold)
    for match in proxy_matches:
        gi, pi = match["gold_index"], match["prediction_index"]
        slot_errors = {}
        for slot, (g, p) in enumerate(zip(gold[gi]["keypoints"], inverse_records[pi]["keypoints"])):
            if g[2] == 2 and valid_original_point(p):
                error = math.hypot(p[0] - g[0], p[1] - g[1])
                errors.append(error); slot_errors[slot] = error
                points.append({"gold_index": gi, "slot": slot, "prediction_index": pi, "error_px": error})
        if all(p[2] == 2 for p in gold[gi]["keypoints"]):
            available = len(slot_errors) == 2
            pairs.append({"gold_index": gi, "prediction_index": pi, "available": available,
                          "within5": available and max(slot_errors.values()) <= 5,
                          "within10": available and max(slot_errors.values()) <= 10})
    public = {"visible_endpoints": known, "returned_endpoints": len(errors),
              "missing_endpoints": known - len(errors), "conditional_error": error_summary(errors),
              "complete_pairs": {"eligible": complete, "available": sum(p["available"] for p in pairs),
                                 "within5": sum(p["within5"] for p in pairs),
                                 "within10": sum(p["within10"] for p in pairs)},
              "ownership_basis": "Secondary enclosure-proxy box matching; raw points inverse-mapped and checked in original image bounds."}
    return public, {"errors_px": errors, "endpoints": points, "pairs": pairs}


def safe_numbers(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: safe_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_numbers(v) for v in value]
    return value


def score_snapshot(gold, records, anchors, matrix, view, head):
    need(len(records) == len(anchors), "Prediction/anchor length differs")
    tagged = [{**deepcopy(row), "prediction_id": f"{view}/{head}/A{anchor}"}
              for row, anchor in zip(records, anchors)]
    invalid = [{"prediction_index": i, "prediction_id": row["prediction_id"],
                "reason": invalid_box_reason(row), "bbox_xyxy": safe_numbers(row.get("bbox_xyxy"))}
               for i, row in enumerate(tagged) if invalid_box_reason(row)]
    invalid_indices = {r["prediction_index"] for r in invalid}
    # Point metrics must remain usable even when a box is malformed. Do not pass
    # invalid boxes through inverse geometry or silently discard their points.
    point_records = [{k: v for k, v in row.items() if k != "bbox_xyxy"} for row in tagged]
    inverse = inverse_predictions(point_records, matrix)
    pairs = {str(radius): score_ordered_pairs(gold, inverse, radius) for radius in PAIR_RADII}
    public_pairs = {}
    for radius, measured in pairs.items():
        public_pairs[radius] = {k: v for k, v in measured.items()
                                if k not in ("matches", "missing_gold_indices", "final_outputs")}
        public_pairs[radius]["outputs_above_fixed_confidence"] = measured["final_outputs"]
        public_pairs[radius]["matched_pairs_on_invalid_box_outputs"] = sum(
            m["prediction_index"] in invalid_indices for m in measured["matches"])
        public_pairs[radius]["conditional_matched_pair_endpoint_errors"] = error_summary(
            [e for m in measured["matches"] for e in m["endpoint_errors_px"]])
    need(pairs["10"]["matched_complete_pairs"] >= pairs["5"]["matched_complete_pairs"],
         "Maximum-cardinality coverage is not monotone across nested radii")
    valid_indices = [i for i in range(len(tagged)) if i not in invalid_indices]
    valid = [tagged[i] for i in valid_indices]
    proxy_gold = transform_gold(gold, matrix)
    width, height = (1280, 720) if view == "original" else (1472, 1472)
    proxy_score = score_proxy_boxes(proxy_gold, valid, width, height)["score"]
    proxy_matches = [{**row, "prediction_index": valid_indices[row["prediction_index"]]}
                     for row in proxy_score["matches"]]
    support, support_detail = original_support_corners(gold, inverse, proxy_matches)
    proxy = {"reference_proxies": len(gold), "total_outputs": len(tagged),
             "valid_box_outputs": len(valid), "invalid_box_outputs": len(invalid),
             "matched_reference_proxies": proxy_score["tp"],
             "missed_reference_proxies": proxy_score["fn"],
             "unmatched_valid_box_outputs": proxy_score["fp"],
             "duplicate_valid_box_outputs": proxy_score["duplicate_fp"],
             "other_unmatched_valid_box_outputs": proxy_score["other_fp"],
             "unmatched_or_invalid_outputs": proxy_score["fp"] + len(invalid),
             "original_support_corners_under_proxy_owners": support,
             "interpretation": "Transformed source-box enclosure proxy. Invalid boxes are counted separately; this is not physical visible-front recognition truth."}
    public = {"pairs": public_pairs, "proxy_boxes": proxy}
    private = {"pairs": pairs, "invalid_boxes": invalid,
               "inverse_raw_point_records": safe_numbers(inverse),
               "proxy_box_matches": proxy_matches,
               "proxy_box_score_canvas_coordinate_diagnostics": proxy_score,
               "proxy_owned_original_corner_details": support_detail}
    return public, private


def pair_change(before, after):
    first = {m["gold_index"] for m in before["matches"]}
    second = {m["gold_index"] for m in after["matches"]}
    return {"before_matched": len(first), "after_matched": len(second),
            "net_change": len(second) - len(first),
            "gained_complete_pairs": len(second - first), "lost_complete_pairs": len(first - second),
            "retained_complete_pairs": len(first & second)}, {
                "gained_gold_indices": sorted(second - first), "lost_gold_indices": sorted(first - second),
                "retained_gold_indices": sorted(first & second)}


def aggregate_snapshots(public_snapshots, private_snapshots, occupied_flags):
    output_pairs = {}
    for radius in ("5", "10"):
        values = [s["pairs"][radius] for s in public_snapshots]
        total = sum(s["complete_reference_pairs"] for s in values)
        matched = sum(s["matched_complete_pairs"] for s in values)
        occupied = [s["coverage"] for s, occupied in zip(values, occupied_flags) if occupied]
        need(all(v is not None for v in occupied), "Occupied panel photograph has no complete pairs")
        key_sums = ("outputs_above_fixed_confidence", "eligible_output_pairs", "unassociated_output_pairs_not_false_positives",
                    "ineligible_output_pairs", "graph_edges", "predictions_with_multiple_reference_edges",
                    "references_with_multiple_prediction_edges", "matched_pairs_on_invalid_box_outputs")
        errors = [error for s in private_snapshots for m in s["pairs"][radius]["matches"]
                  for error in m["endpoint_errors_px"]]
        output_pairs[radius] = {"radius_px": int(radius), "complete_reference_pairs": total,
            "matched_complete_pairs": matched, "missing_complete_pairs": total - matched,
            "pooled_coverage": matched / total if total else None,
            "occupied_photograph_count": len(occupied),
            "unweighted_mean_occupied_photo_coverage": statistics.mean(occupied) if occupied else None,
            **{k: sum(s[k] for s in values) for k in key_sums},
            "conditional_matched_pair_endpoint_errors": error_summary(errors),
            "error_interpretation": "Conditional on matching within the stated radius; not an unconditional corner-error distribution."}
    proxies = [s["proxy_boxes"] for s in public_snapshots]
    proxy_keys = ("reference_proxies", "total_outputs", "valid_box_outputs", "invalid_box_outputs",
                  "matched_reference_proxies", "missed_reference_proxies", "unmatched_valid_box_outputs",
                  "duplicate_valid_box_outputs", "other_unmatched_valid_box_outputs", "unmatched_or_invalid_outputs")
    proxy = {k: sum(s[k] for s in proxies) for k in proxy_keys}
    supports = [s["original_support_corners_under_proxy_owners"] for s in proxies]
    errors = [e for s in private_snapshots for e in s["proxy_owned_original_corner_details"]["errors_px"]]
    proxy["original_support_corners_under_proxy_owners"] = {
        **{k: sum(s[k] for s in supports) for k in ("visible_endpoints", "returned_endpoints", "missing_endpoints")},
        "conditional_error": error_summary(errors),
        "complete_pairs": {k: sum(s["complete_pairs"][k] for s in supports)
                           for k in ("eligible", "available", "within5", "within10")},
        "ownership_basis": "Enclosure-proxy box matches, followed by original-bound raw-point support checks."}
    proxy["empty_photo_outputs"] = sum(s["total_outputs"] for s, occupied in zip(proxies, occupied_flags) if not occupied)
    return {"pairs": output_pairs, "proxy_boxes": proxy}


def analyze(panel, gold_by_id, frames):
    public_photos, private_photos = [], []
    for record in panel:
        identity = record["id"]
        gold = gold_by_id[identity]
        pub = {"panel_label": record["panel_label"], "panel_stratum": record["panel_stratum"],
               "empty": record["empty"], "fronts": len(gold),
               "complete_reference_pairs": sum(all(p[2] == 2 for p in g["keypoints"]) for g in gold),
               "views": {}}
        private = {"image_id": identity, "panel_label": record["panel_label"], "gold": gold, "views": {}}
        for view in VIEWS:
            frame = frames[identity][view]
            pub["views"][view], private["views"][view] = {}, {}
            for head in HEADS:
                pub["views"][view][head], private["views"][view][head] = {}, {}
                for stage, rows_key, ids_key in (("native", "native_predictions", "native_anchor_ids"),
                                                 ("final", "predictions", "final_anchor_ids")):
                    public_score, private_score = score_snapshot(gold, frame[head][rows_key],
                        frame[head][ids_key], frame["source_to_view_affine"], view, head)
                    pub["views"][view][head][stage] = public_score
                    private["views"][view][head][stage] = private_score
                for radius in ("5", "10"):
                    need(pub["views"][view][head]["native"]["pairs"][radius]["matched_complete_pairs"]
                         >= pub["views"][view][head]["final"]["pairs"][radius]["matched_complete_pairs"],
                         "Final subset increased maximum-cardinality pair coverage")
        pub["changes_from_canvas_zero"], private["changes_from_canvas_zero"] = {}, {}
        for view in VIEWS:
            pub["changes_from_canvas_zero"][view], private["changes_from_canvas_zero"][view] = {}, {}
            for head in HEADS:
                pub["changes_from_canvas_zero"][view][head], private["changes_from_canvas_zero"][view][head] = {}, {}
                for stage in STAGES:
                    changes, private_changes = {}, {}
                    for radius in ("5", "10"):
                        a = private["views"]["canvas_0"][head][stage]["pairs"][radius]
                        b = private["views"][view][head][stage]["pairs"][radius]
                        changes[radius], private_changes[radius] = pair_change(a, b)
                        denominator = pub["complete_reference_pairs"]
                        changes[radius]["coverage_change"] = changes[radius]["net_change"] / denominator if denominator else None
                    pub["changes_from_canvas_zero"][view][head][stage] = changes
                    private["changes_from_canvas_zero"][view][head][stage] = private_changes
        public_photos.append(pub); private_photos.append(private)
    occupied = [not p["empty"] for p in public_photos]
    aggregate, changes = {}, {}
    for view in VIEWS:
        aggregate[view], changes[view] = {}, {}
        for head in HEADS:
            aggregate[view][head], changes[view][head] = {}, {}
            for stage in STAGES:
                aggregate[view][head][stage] = aggregate_snapshots(
                    [p["views"][view][head][stage] for p in public_photos],
                    [p["views"][view][head][stage] for p in private_photos], occupied)
                changes[view][head][stage] = {}
                for radius in ("5", "10"):
                    values = [p["changes_from_canvas_zero"][view][head][stage][radius] for p in public_photos]
                    fields = ("before_matched", "after_matched", "net_change", "gained_complete_pairs",
                              "lost_complete_pairs", "retained_complete_pairs")
                    denominator = sum(p["complete_reference_pairs"] for p in public_photos)
                    changes[view][head][stage][radius] = {
                        **{k: sum(v[k] for v in values) for k in fields},
                        "pooled_coverage_change": sum(v["net_change"] for v in values) / denominator,
                        "unweighted_mean_occupied_photo_coverage_change": statistics.mean(
                            v["coverage_change"] for v, flag in zip(values, occupied) if flag)}
    differential = {}
    for stage in STAGES:
        differential[stage] = {}
        for radius in ("5", "10"):
            rows = []
            for p in public_photos:
                if p["empty"]:
                    continue
                net = {}
                for head in HEADS:
                    c = lambda view: p["views"][view][head][stage]["pairs"][radius]["matched_complete_pairs"]
                    net[head] = c("canvas_-20") + c("canvas_20") - 2 * c("canvas_0")
                numerator = net["one2one"] - net["one2many"]
                rows.append({"panel_label": p["panel_label"], "complete_reference_pairs": p["complete_reference_pairs"],
                             "difference_numerator": numerator,
                             "primary_minus_alternate_change": numerator / (2 * p["complete_reference_pairs"])})
            differential[stage][radius] = {"anonymous_photographs": rows,
                "unweighted_mean_photo_difference": statistics.mean(r["primary_minus_alternate_change"] for r in rows),
                "pooled_difference": sum(r["difference_numerator"] for r in rows)
                                     / (2 * sum(r["complete_reference_pairs"] for r in rows)),
                "occupied_photo_direction_counts": {
                    "primary_loses_more": sum(r["difference_numerator"] < 0 for r in rows),
                    "equal": sum(r["difference_numerator"] == 0 for r in rows),
                    "alternate_loses_more": sum(r["difference_numerator"] > 0 for r in rows)}}
    public = {"controls": aggregate, "changes_from_canvas_zero": changes,
              "anonymous_photographs": public_photos, "symmetric_20_degree_head_contrast": differential,
              "contrast_definition": "Per photo/head: mean(pair coverage at -20,+20) minus canvas0 coverage; then primary change minus alternate change. Negative means primary loses more. Descriptive only.",
              "metric_interpretation": "Fixed two-known-pair coverage with box-independent maximum matching. Unassociated pairs are not detection extras. Enclosure box counts and proxy-owned corners remain separately labeled diagnostic proxies."}
    return public, {"photographs": private_photos}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--source-seal", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--capsule", type=Path, default=ROOT / "docs/thesis/evidence/detector-holdout-r144/inputs.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists() and not args.private_output.exists(), "Existing analysis output preserved")
    need(not args.private_output.resolve().is_relative_to(ROOT), "Private detail must remain outside Git")
    auth, panel_manifest, panel, gold, frames, receipt = authenticate(args)
    public, private = analyze(panel, gold, frames)
    private_raw = gzip.compress(canonical(private), mtime=0)
    public.update(schema="r146-cached-orientation-analysis-v1", status="complete", authentication=auth,
        panel=panel_manifest, private_detail_sha256=sha(private_raw),
        execution={k: receipt[k] for k in ("actual_model_forwards", "study_forwards", "model_deserializations",
                   "optimizer_updates", "helper_fits", "threshold_searches", "DEV_forwards", "C_transformed_forwards",
                   "model_state_unchanged", "runtime", "elapsed_seconds")},
        cached_analysis_work={"new_model_forwards": 0, "model_deserializations": 0, "source_label_files_read": 8,
                              "source_images_read": 0, "helper_fits": 0, "threshold_searches": 0, "DEV_scoring": 0},
        limits=["F photographs are detector-in-sample; transformed views and same-video sources are not independent observations.",
                "Source-family balance does not estimate representative production accuracy.",
                "Unknown endpoint pairs remain outside the pair denominator; all source fronts remain in the box proxy.",
                "Pair-error summaries are conditional and truncated by their matching radius.",
                "Original-versus-canvas-zero includes context, padding and feature-grid phase changes.",
                "Rotation response includes spatial repositioning and interpolation; no pure causal orientation claim.",
                "No best-view selection, fusion, training-setting choice or model promotion follows automatically."])
    for path, data in ((args.private_output, private_raw), (args.output, canonical(public))):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        if path == args.private_output:
            path.chmod(0o600)
    print(json.dumps({"status": "complete", "source_photographs": 8, "views_per_photograph": 6,
                      "complete_pair_denominator": 136, "new_analysis_forwards": 0}))


if __name__ == "__main__":
    main()
