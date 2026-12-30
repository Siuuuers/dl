#!/usr/bin/env python3
"""Validate private R149 review ledgers and export aggregate evidence only.

This script reads JSON, not camera pixels, labels, predictions, or models. It
checks recorded inspection coverage and recomputes descriptive arithmetic; it
does not make or infer visual judgments. The public objects are constructed
from an explicit allowlist rather than by deleting fields from private data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any


PROTOCOL_SHA256 = "8d8521c21651dcb8681b70bcc697b0bffabd96fd61b314c71cde413804c73b17"
VIEWS = ("cw_minus20", "canvas_zero", "cw_plus20")
ALL_VIEWS = ("original",) + VIEWS
SIDES = ("left", "top", "right", "bottom")
# The ledgers round derived arithmetic to six decimals. This checks that
# serialization, not whether any annotation is accurate enough for training.
DERIVED_SERIALIZATION_TOLERANCE = 1e-5
# The frozen source-label policy permits this decimal-serialization overhang.
# It is used only for original-source extent checks, never as a visual gate.
SOURCE_SERIALIZATION_TOLERANCE = 1e-4
STATUS = {
    "eligible_approximate_proxy": "eligible_approximate_proxy",
    "eligible_as_explicit_approximate_proxy": "eligible_approximate_proxy",
    "eligible_empty_view": "eligible_empty_view",
    "held": "held",
    "hold": "held",
}
CATEGORY_VALUES = {
    "source_ownership_issue": {
        "none_definite_found", "no_competing_physical_ownership_detected",
    },
    "proxy_contains_supported_visible_extent": {
        "no_definite_exclusion_at_inspected_resolution",
        "supported_at_review_resolution",
        "supported_front_containment_with_soft_edge_uncertainty",
        "consistent_at_review_resolution_not_exact_containment_certification",
    },
    "endpoint_correspondence": {
        "both_known_junctions_follow_same_front",
        "same_front_both_known_slots_preserved",
        "same_front_known_slots_preserved_unknown_slots_unchanged",
        "both_unknown_slots_unchanged_no_corner_inference",
    },
    "proxy_approximation": {
        "axis_aligned_enclosure_of_rotated_source_box",
        "inherited_source_box_translated_without_resizing",
        "source_box_plus_rotation_enclosure", "source_box_approximation",
    },
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: Any, context: str) -> float:
    require(type(value) in (int, float) and math.isfinite(value),
            f"{context}: expected a finite number")
    return float(value)


def integer(value: Any, context: str) -> int:
    require(type(value) is int and value >= 0, f"{context}: expected a nonnegative integer")
    return value


def vector(value: Any, length: int, context: str) -> list:
    require(isinstance(value, list) and len(value) == length,
            f"{context}: wrong vector length")
    return value


def unique(items: list, key: str, context: str) -> dict:
    result = {}
    for item in items:
        name = item[key]
        require(name not in result, f"{context}: duplicate {key}")
        result[name] = item
    return result


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> tuple[dict, str]:
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("Nonfinite JSON constant")

    raw = path.read_bytes()
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)

    def check(value):
        if isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif type(value) is float:
            require(math.isfinite(value), "Nonfinite JSON number")

    check(result)
    require(isinstance(result, dict), "Expected a JSON object")
    return result, sha256(raw)


def flags(view: dict) -> list[int]:
    result = []
    for point in vector(view["keypoints"], 2, "keypoints"):
        x, y, flag = vector(point, 3, "keypoint")
        finite(x, "point x")
        finite(y, "point y")
        require(type(flag) is int and flag in (0, 2), "Unknown keypoint flag")
        if flag == 0:
            require(x == y == 0, "R149 unknown slot must retain the canonical zero state")
        result.append(flag)
    return result


def box(value: Any, context: str) -> list[float]:
    result = [finite(x, context) for x in vector(value, 4, context)]
    require(result[0] < result[2] and result[1] < result[3], f"{context}: empty box")
    return result


def validate_panel(protocol: dict, layout: dict, receipt: dict, protocol_hash: str) -> dict:
    require(layout["protocol_sha256"] == receipt["protocol_sha256"] == protocol_hash,
            "Panel/render protocol hash mismatch")
    counts = protocol["panel"]["per_photo_front_counts"]
    photos = unique(layout["photographs"], "panel_label", "render metadata")
    expected = {f"P{i + 1:02d}" for i in range(len(counts))}
    require(set(photos) == expected, "Render metadata does not cover the declared panel")
    require(protocol["views"]["clockwise_angles_degrees"] == [-20, 0, 20],
            "Unexpected R149 views")
    census = Counter()
    for number, n in enumerate(counts, 1):
        name = f"P{number:02d}"
        photo = photos[name]
        require(photo["source_fronts"] == n, f"{name}: source count mismatch")
        rows = unique(photo["target_records"], "row_zero_based", f"{name} target metadata")
        require(set(rows) == set(range(n)), f"{name}: source row coverage mismatch")
        known = 0
        selected = {0, (n - 1) // 2, n - 1} if n else set()
        for row_id, row in rows.items():
            integer(row_id, "source row index")
            row_views = unique(row["views"], "view", "target metadata views")
            require(set(row_views) == set(ALL_VIEWS), "Target metadata view coverage mismatch")
            original_flags = flags(row_views["original"])
            k = original_flags.count(2)
            census[f"fronts_with_{k}_known_corners"] += 1
            known += k
            if k < 2:
                selected.add(row_id)
            for view, target in row_views.items():
                require(flags(target) == original_flags, "Metadata changed a known/unknown slot")
                target_box = box(target["bbox_xyxy"], "metadata box")
                size = protocol["views"]["source_size_width_height" if view == "original"
                                         else "canvas_size_width_height"]
                require(target["raster_size_width_height"] == size, "Unexpected raster size")
                tolerance = SOURCE_SERIALIZATION_TOLERANCE if view == "original" else 0
                require(-tolerance <= target_box[0] < target_box[2] <= size[0] + tolerance
                        and -tolerance <= target_box[1] < target_box[3] <= size[1] + tolerance,
                        "Metadata target outside its raster")
            row["_views"] = row_views
            row["_known_flags"] = original_flags
        require(photo["source_known_endpoints"] == known, "Metadata known-endpoint count mismatch")
        photo["_rows"] = rows
        photo["_selected_rows"] = selected
        census["source_fronts"] += n
        census["known_source_endpoints"] += known
        census["occupied_photographs" if n else "empty_photographs"] += 1
    require(census["source_fronts"] == protocol["panel"]["fronts"], "Protocol front total mismatch")
    require(census["fronts_with_2_known_corners"] == protocol["panel"]["complete_known_pairs"],
            "Protocol complete-pair total mismatch")
    require(census["fronts_with_0_known_corners"] + census["fronts_with_1_known_corners"]
            == protocol["panel"]["incomplete_fronts"], "Protocol incomplete-front total mismatch")
    panel_totals = layout["source_panel"]["totals"]
    require(panel_totals == receipt["source_panel"]["totals"], "Panel receipt totals differ")
    for key, value in {"fronts": census["source_fronts"],
                       "known_endpoints": census["known_source_endpoints"],
                       "photographs": len(photos),
                       "occupied_photographs": census["occupied_photographs"],
                       "empty_photographs": census["empty_photographs"]}.items():
        require(panel_totals[key] == value, "Panel totals do not reproduce")
    require(panel_totals["corner_counts"] == {
        str(k): census[f"fronts_with_{k}_known_corners"] for k in range(3)},
        "Panel corner-category counts do not reproduce")
    actual = receipt["counts"]
    expected_counts = {"source_images_decoded": len(photos), "source_labels_parsed": len(photos),
                       "source_targets": census["source_fronts"],
                       "target_view_cells": 4 * census["source_fronts"],
                       "raster_views": 4 * len(photos), "other_role_labels_parsed": 0,
                       "detector_forwards": 0, "training_updates": 0}
    for key, value in expected_counts.items():
        require(actual[key] == value, f"Render count mismatch: {key}")
    rendered = unique(receipt["per_photo_render_counts"], "panel_label", "render counts")
    require(set(rendered) == set(photos), "Per-photo render count coverage mismatch")
    for name, photo in photos.items():
        n = photo["source_fronts"]
        require(rendered[name]["fronts"] == rendered[name]["details"] == n
                and rendered[name]["target_view_cells"] == 4 * n
                and rendered[name]["sheets"] == (n + 3) // 4,
                "Per-photo render counts do not reproduce")
    require(actual["single_target_detail_sheets"] == sum(p["details"] for p in rendered.values())
            and actual["four_target_contact_sheets"] == sum(p["sheets"] for p in rendered.values())
            and actual["overview_pages"] == 2 * len(photos), "Render display totals differ")
    return photos


def validate_quantitative(q: dict, target: dict, key: tuple, known: int) -> dict:
    nominal = q.get("nominal_visible_xyxy", q.get("nominal_visible_front_xyxy"))
    nominal = vector(nominal, 4, "nominal visible extrema")
    intervals = vector(q["plausible_boundary_intervals_xyxy"], 4, "boundary intervals")
    proxy = box(target["bbox_xyxy"], "proxy box")
    if "proxy_xyxy" in q:
        require(all(abs(a - b) <= 1e-8 for a, b in zip(box(q["proxy_xyxy"], "recorded proxy"), proxy)),
                "Quantitative proxy differs from metadata")
    displacements = vector(q["nominal_minus_proxy_xyxy"], 4, "recorded displacement")
    observed, widths = [], []
    for i, (value, interval, reported) in enumerate(zip(nominal, intervals, displacements)):
        if value is None:
            require(interval is None and reported is None, "Unsupported boundary was filled or imputed")
            observed.append(None)
            widths.append(None)
            continue
        value = finite(value, "nominal boundary")
        lo, hi = [finite(x, "plausible boundary interval")
                  for x in vector(interval, 2, "boundary interval")]
        require(0 <= lo <= value <= hi <= target["raster_size_width_height"][i % 2],
                "Plausible interval is invalid or does not enclose its nominal reading")
        require(abs(finite(reported, "recorded displacement") - (value - proxy[i]))
                <= DERIVED_SERIALIZATION_TOLERANCE, "Recorded displacement does not reproduce")
        observed.append(value - proxy[i])
        widths.append(hi - lo)
    for lo, hi in [(0, 2), (1, 3)]:
        if nominal[lo] is not None and nominal[hi] is not None:
            require(nominal[lo] < nominal[hi], "Nominal supported bounds are reversed")
    complete = all(value is not None for value in nominal)
    if "all_four_boundaries_supported_as_approximate_visible_extrema" in q:
        require(q["all_four_boundaries_supported_as_approximate_visible_extrema"] is complete,
                "Recorded boundary-support flag differs from nullable fields")
    if "unsupported_coordinate_count" in q:
        require(q["unsupported_coordinate_count"] == nominal.count(None), "Unsupported count differs")
    require(q.get("threshold_used") is None, "A visual acceptance threshold was introduced")
    derived = {name: None for name in (
        "nominal_iou_with_proxy", "nominal_width_over_proxy_width", "nominal_height_over_proxy_height",
        "proxy_width_over_nominal_width", "proxy_height_over_nominal_height", "proxy_area_over_nominal_area")}
    if complete:
        x1, y1, x2, y2 = nominal
        w, h = x2 - x1, y2 - y1
        pw, ph = proxy[2] - proxy[0], proxy[3] - proxy[1]
        overlap = max(0, min(x2, proxy[2]) - max(x1, proxy[0])) * max(0, min(y2, proxy[3]) - max(y1, proxy[1]))
        derived.update(nominal_iou_with_proxy=overlap / (w * h + pw * ph - overlap),
                       nominal_width_over_proxy_width=w / pw, nominal_height_over_proxy_height=h / ph,
                       proxy_width_over_nominal_width=pw / w, proxy_height_over_nominal_height=ph / h,
                       proxy_area_over_nominal_area=pw * ph / (w * h))
    for field, expected in derived.items():
        if field in q:
            if expected is None:
                require(q[field] is None, "Metric was reported for a partially unsupported rectangle")
            else:
                require(abs(finite(q[field], field) - expected) <= DERIVED_SERIALIZATION_TOLERANCE,
                        f"Recorded derived metric does not reproduce: {field}")
    return {"key": key, "known": known, "complete": complete,
            "displacements": observed, "interval_widths": widths, "metrics": derived}


def normalize_reviews(ledgers: list[dict], photos: dict, protocol_hash: str) -> tuple[dict, list, dict]:
    reviewed, quantities = {}, {}
    categories = {field: Counter() for field in CATEGORY_VALUES}
    for ledger in ledgers:
        require(ledger["schema"] == "r149-private-visual-review-v1"
                and ledger["protocol_sha256"] == protocol_hash, "Review schema/protocol mismatch")
        top_quant = {}
        for q in ledger.get("quantitative_records", []):
            key = (q["photo"], q["row_zero_based"], q["view"])
            require(key not in top_quant, "Duplicate top-level quantitative record")
            top_quant[key] = q
        consumed_top_quant = set()
        for photo in ledger["photos"]:
            name = photo.get("photo", photo.get("panel_label"))
            require(name in photos and name not in reviewed, "Unknown or multiply reviewed panel photograph")
            meta = photos[name]
            require(photo["source_fronts"] == meta["source_fronts"], "Review source-front count differs")
            require(photo.get("source_id_private", photo.get("source_id")) == meta["source_id"],
                    "Review source identity differs from authenticated render metadata")
            for field in ("source_image_file", "image_sha256", "decoded_rgb_sha256", "label_sha256"):
                if field in photo:
                    require(photo[field] == meta[field], "Review source hash/name mismatch")
            if "rows" in photo:
                require(photo["inspection_completed"] is True
                        and photo["unmarked_original_inspected_before_overlays"] is True
                        and photo["all_three_full_resolution_raw_canvas_rasters_inspected"] is True
                        and photo["all_three_full_resolution_marked_canvas_rasters_inspected"] is True,
                        "Required original/full-canvas inspection statement is absent")
                rows = unique(photo["rows"], "row_zero_based", "review rows")
                stated_status = photo["whole_view_status"]
                require(set(stated_status) == set(VIEWS), "Whole-view judgment coverage differs")
                statuses = {v: STATUS[stated_status[v]] for v in VIEWS}
                issue_counts = {"definite_omissions_found": photo["definite_omissions_found"],
                                "definite_duplicates_found": photo["definite_duplicate_identities_found"],
                                "competing_ownership_found": photo["unresolved_competing_front_ownership_found"]}
            else:
                require(photo["original_raw_inspected_before_overlays"] is True
                        and len(photo["full_canvas_raw_and_proxy_rasters_inspected"]) == len(VIEWS)
                        and set(photo["full_canvas_raw_and_proxy_rasters_inspected"]) == set(VIEWS),
                        "Required original/full-canvas inspection statement is absent")
                rows = unique(photo["records"], "row_zero_based", "review rows")
                holds = photo["hold_views"]
                require(len(holds) == len(set(holds)) and set(holds) <= set(VIEWS), "Invalid held-view inventory")
                statuses = {v: "held" if v in holds else STATUS[photo["photo_training_status"]] for v in VIEWS}
                issue_counts = {k: photo["original_full_frame_sweep"][k]
                                for k in ("definite_omissions_found", "definite_duplicates_found", "competing_ownership_found")}
                require(set(photo["fixed_quantitative_rows_zero_based"]) == meta["_selected_rows"]
                        and len(photo["fixed_quantitative_rows_zero_based"]) == len(meta["_selected_rows"]),
                        "Declared quantitative rows differ from the fixed metadata selection")
                require(photo["known_endpoints"] == meta["source_known_endpoints"], "Review endpoint total differs")
            for value in issue_counts.values():
                integer(value, "review finding count")
            require(set(rows) == set(meta["_rows"]), "Review rows do not cover every source target exactly once")
            if not rows:
                require(all(s in ("eligible_empty_view", "held") for s in statuses.values()),
                        "Empty photograph lacks an explicit empty-view judgment")
            for row_id, row in rows.items():
                original_flags = meta["_rows"][row_id]["_known_flags"]
                known = original_flags.count(2)
                require(row["source_identity_support"] == "supported", "Source identity not supported by reviewer")
                if "source_known_flags" in row:
                    require(row["source_known_flags"] == original_flags, "Review source flags differ")
                else:
                    require(row["inspection_completed"] is True and row["known_endpoint_count"] == known
                            and row["unknown_slots"] == [i for i, flag in enumerate(original_flags) if flag == 0],
                            "Review known/unknown source slots differ")
                row_views = unique(row.get("view_judgments", row.get("views")), "view", "review row views")
                require(set(row_views) == set(VIEWS), "Review row/view coverage differs")
                for view, judgment in row_views.items():
                    require(judgment["inspection_completed"] is True
                            and judgment["transformed_identity_support"] == "supported",
                            "Transformed inspection/identity judgment is absent")
                    require(STATUS[judgment["training_view_status"]] == statuses[view],
                            "Row and whole-photo training-view judgments disagree")
                    for field, allowed in CATEGORY_VALUES.items():
                        value = judgment[field]
                        require(value in allowed, f"Unrecognized review category: {field}")
                        categories[field][value] += 1
                    if known == 0:
                        require(judgment["endpoint_correspondence"] == "both_unknown_slots_unchanged_no_corner_inference",
                                "Unknown endpoints were described as observed")
                    if "proxy_bbox_xyxy" in judgment:
                        recorded = box(judgment["proxy_bbox_xyxy"], "recorded proxy")
                        expected = meta["_rows"][row_id]["_views"][view]["bbox_xyxy"]
                        require(all(abs(a - b) <= 1e-8 for a, b in zip(recorded, expected)),
                                "Review proxy box differs from render metadata")
                    key = (name, row_id, view)
                    nested = judgment.get("quantitative_review")
                    require(not (nested is not None and key in top_quant), "Quantitative record supplied twice")
                    q = top_quant.get(key, nested)
                    if key in top_quant:
                        consumed_top_quant.add(key)
                    require((q is not None) == (row_id in meta["_selected_rows"]),
                            "Quantitative sample membership differs from the fixed subset")
                    if q is not None:
                        require(key not in quantities, "Duplicate quantitative row/view")
                        quantities[key] = validate_quantitative(q, meta["_rows"][row_id]["_views"][view], key, known)
            reviewed[name] = {"statuses": statuses, "issues": issue_counts}
        require(consumed_top_quant == set(top_quant), "Unmatched quantitative records remain")
    require(set(reviewed) == set(photos), "Not every panel photograph has one review ledger")
    expected_quant = {(name, row, view) for name, photo in photos.items()
                      for row in photo["_selected_rows"] for view in VIEWS}
    require(set(quantities) == expected_quant, "Quantitative row/view coverage is not exact")
    return reviewed, [quantities[key] for key in sorted(quantities)], categories


def distribution(values: list[float]) -> dict:
    values = sorted(values)
    result = {"n": len(values)}
    if not values:
        return dict(result, min=None, q25=None, median=None, q75=None, max=None)

    def quantile(p):
        index = (len(values) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)

    return dict(result, min=round(values[0], 6), q25=round(quantile(.25), 6),
                median=round(statistics.median(values), 6), q75=round(quantile(.75), 6),
                max=round(values[-1], 6))


def quantitative_summary(records: list[dict]) -> dict:
    complete = [r for r in records if r["complete"]]
    observed = [v for r in records for v in r["displacements"] if v is not None]
    widths = [v for r in records for v in r["interval_widths"] if v is not None]
    side_summary = {}
    for index, side in enumerate(SIDES):
        numbers = [r["displacements"][index] for r in records if r["displacements"][index] is not None]
        spans = [r["interval_widths"][index] for r in records if r["interval_widths"][index] is not None]
        side_summary[side] = {"supported_fields": len(numbers), "unsupported_fields": len(records) - len(numbers),
                              "signed_displacement_px": distribution(numbers),
                              "absolute_displacement_px": distribution([abs(v) for v in numbers]),
                              "plausible_interval_width_px": distribution(spans)}
    return {
        "source_fronts_represented": len({r["key"][:2] for r in records}),
        "target_view_records": len(records), "complete_boundary_boxes": len(complete),
        "partial_boundary_boxes": len(records) - len(complete),
        "fully_unsupported_boxes": sum(all(v is None for v in r["displacements"]) for r in records),
        "fully_unsupported_source_fronts_represented": len({r["key"][:2] for r in records
                                                           if all(v is None for v in r["displacements"])}),
        "boundary_fields": 4 * len(records), "supported_boundary_fields": len(observed),
        "unsupported_boundary_fields": 4 * len(records) - len(observed),
        "known_corner_categories_over_target_view_records": {
            str(k): sum(r["known"] == k for r in records) for k in range(3)},
        "signed_boundary_displacement_px": distribution(observed),
        "absolute_boundary_displacement_px": distribution([abs(v) for v in observed]),
        "plausible_interval_width_px": distribution(widths), "per_boundary": side_summary,
        "complete_box_source_fronts_represented": len({r["key"][:2] for r in complete}),
        "complete_box_metrics": {field: distribution([r["metrics"][field] for r in complete])
                                 for field in ("nominal_iou_with_proxy", "proxy_width_over_nominal_width",
                                               "proxy_height_over_nominal_height", "proxy_area_over_nominal_area")},
    }


def mechanical_support(result: dict) -> dict:
    require(result["status"] == "complete", "R148 mechanical audit is not complete")
    census = result["source_census"]
    require(census["photographs"] == 113 and census["fronts"] == 3131 and census["known_endpoints"] == 5676
            and census["other_role_label_members_parsed"] == 0, "Unexpected R148 F-source scope")
    conditions = [c for c in result["conditions"] if c["canvas_width_height"] == [1472, 1472]
                  and c["scale"] == 1 and c["x_center_fraction"] == c["y_center_fraction"] == .5]
    angles = [c["clockwise_degrees"] for c in conditions]
    require(len(angles) == 7 and set(angles) == {-20, -10, -5, 0, 5, 10, 20},
            "R148 centered no-crop condition coverage differs")
    for condition in conditions:
        targets, points, parity = (condition[k] for k in ("target_counts", "endpoint_counts", "native_staged_parity"))
        require(targets["source"] == targets["retained"] == census["fronts"]
                and targets["dropped"] == targets["invalid_retained_boxes"] == 0
                and points["source_known"] == points["retained_known"] == census["known_endpoints"]
                and points["lost_to_canvas"] == points["canvas_surviving_lost_to_target_filter"] == points["unknown_to_known"] == 0
                and parity["exact_retained_row_identities"] is True and parity["exact_visibility"] is True
                and parity["box_max_abs_error_px"] == parity["point_max_abs_error_px"] == 0
                and condition["raw_both_known_X_order_violations"] == 0,
                "R148 no-crop mechanical support does not reproduce")
    return {"record": "R148", "source_photographs": 113, "source_fronts": 3131,
            "source_known_endpoints": 5676, "centered_canvas_conditions": len(conditions),
            "clockwise_degrees": sorted(angles), "targets_and_known_endpoints_retained_in_every_condition": True,
            "unknown_to_known_transitions": 0, "exact_staged_identity_and_visibility_parity": True,
            "scope": "Mechanical support over all F labels; no camera-pixel or semantic target certification."}


def aggregate(protocol: dict, layout: dict, receipt: dict, ledgers: list[dict],
              r148: dict, protocol_hash: str, qualify_exploratory_all_f: bool = False) -> tuple[dict, dict]:
    photos = validate_panel(protocol, layout, receipt, protocol_hash)
    reviewed, quantities, categories = normalize_reviews(ledgers, photos, protocol_hash)
    mechanical = mechanical_support(r148)
    n = sum(p["source_fronts"] for p in photos.values())
    known = sum(p["source_known_endpoints"] for p in photos.values())
    source_corner_counts = Counter(row["_known_flags"].count(2) for p in photos.values() for row in p["_rows"].values())
    held = sum(s == "held" for p in reviewed.values() for s in p["statuses"].values())
    issues = {key: sum(p["issues"][key] for p in reviewed.values()) for key in (
        "definite_omissions_found", "definite_duplicates_found", "competing_ownership_found")}
    require(not any(issues.values()) or held > 0, "Reported semantic findings require an explicit whole-view hold")
    public_counts = []
    for name, photo in sorted(photos.items()):
        sample = [q for q in quantities if q["key"][0] == name]
        public_counts.append({"photograph": name, "source_fronts": photo["source_fronts"],
                              "known_source_endpoints": photo["source_known_endpoints"],
                              "fronts_with_two_known_corners": sum(r["_known_flags"].count(2) == 2 for r in photo["_rows"].values()),
                              "fronts_with_fewer_than_two_known_corners": sum(r["_known_flags"].count(2) < 2 for r in photo["_rows"].values()),
                              "transformed_target_view_cells_reviewed": 3 * photo["source_fronts"],
                              "quantitative_source_fronts": len(photo["_selected_rows"]),
                              "quantitative_target_view_records": len(sample),
                              "complete_boundary_boxes": sum(q["complete"] for q in sample),
                              "unsupported_boundary_fields": sum(v is None for q in sample for v in q["displacements"]),
                              "training_view_statuses": reviewed[name]["statuses"],
                              "reported_findings": reviewed[name]["issues"]})
    results = {
        "schema": "r149-public-rotation-visual-results-v1", "status": "complete",
        "coverage": {"all_expected_cells_exactly_once": True, "fixed_quantitative_subset_exact": True,
                     "photographs": len(photos), "occupied_photographs": sum(p["source_fronts"] > 0 for p in photos.values()),
                     "empty_photographs": sum(p["source_fronts"] == 0 for p in photos.values()),
                     "original_target_cells": n, "transformed_target_view_cells": 3 * n,
                     "all_target_view_cells_including_original": 4 * n,
                     "known_source_endpoints": known, "unknown_source_endpoint_slots": 2 * n - known,
                     "known_transformed_endpoint_correspondences": 3 * known,
                     "unknown_transformed_endpoint_slots": 3 * (2 * n - known),
                     "source_corner_count_distribution": {str(k): source_corner_counts[k] for k in range(3)},
                     "original_full_frame_inspection_statements": len(photos),
                     "full_canvas_raw_and_marked_inspection_statements": 3 * len(photos),
                     "empty_canvas_views_reviewed": 3 * sum(p["source_fronts"] == 0 for p in photos.values()),
                     "held_whole_photo_views": held, "eligible_whole_photo_views": 3 * len(photos) - held},
        "reported_visual_findings": issues,
        "recorded_category_counts": {field: dict(sorted(counts.items())) for field, counts in categories.items()},
        "per_photo_counts": public_counts,
        "quantitative": {
            "selection": "Fixed first, middle and last source rows plus every incomplete-corner row, in all three canvas views.",
            "displacement_definition": "Nominal visible boundary minus proxy boundary; positive is rightward or downward.",
            "quantile_method": "Linear interpolation at (n-1)*p; pooled target/view observations remain dependent.",
            "complete_box_metric_denominator": "Only records with all four visually supported nominal boundaries.",
            "boundary_metric_denominator": "Each individually supported boundary, including boundaries in partial records; null is excluded, never replaced by zero.",
            "all_views": quantitative_summary(quantities),
            "per_view": {view: quantitative_summary([q for q in quantities if q["key"][2] == view]) for view in VIEWS},
            "tolerance_gate": None,
        },
        "qualification": {
            "qualified_for_exploratory_all_F": bool(qualify_exploratory_all_f and held == 0 and not any(issues.values())),
            "decision_requested_explicitly": bool(qualify_exploratory_all_f),
            "scope": "Exploratory sampled-review extrapolation to F113, supported separately by R148 all-F mechanical checks.",
            "all_F_visual_certification": False, "exact_visible_front_box_certification": False,
            "accepted_annotation_release": False, "recognition_improvement_measured": False,
            "training_executed": False, "inference_interface_changed": False,
            "basis": "Recorded assistant visual judgments over the fixed panel and the separate completed R148 mechanical audit; no numerical accuracy gate.",
            "r148_mechanical_support": mechanical,
        },
        "methodological_limits": [
            "Assistant review, not independent human adjudication or measured inter-rater agreement.",
            "Manual boundary readings are subjective and followed proxy-sheet inspection; they are anchored, not blind independent annotations.",
            "Plausible boundary intervals describe visual uncertainty; they are not confidence intervals or corrected training labels.",
            "The reused F panel is not a random error-rate sample, unseen validation set or independent recording collection.",
            "Synthetic rotations do not add new recording contexts. Multiple views and neighboring fronts are dependent observations.",
            "Inherited source-box slack, rotation enclosure slack and soft boundary uncertainty remain; no exact containment claim is made.",
            "Known-corner correspondence does not recertify the accuracy of the original endpoint locations. Unknown slots remain unknown.",
            "No five-pixel, IoU, area or boundary-displacement criterion was used to accept views.",
            "Aggregation verifies recorded inspection coverage and arithmetic. It does not reinspect pixels or infer visual judgments from metadata.",
            "Unsupported tight numerical boundaries do not alone establish a missing or wrongly owned front. Eligibility uses the explicit visual identity and ownership judgments; conditional IoU cannot certify partial or all-null cases.",
            "Exploratory all-F qualification extrapolates beyond the eight visually reviewed photographs; it does not certify every F113 transformed target.",
        ],
    }
    public_receipt = {
        "schema": "r149-public-render-receipt-v1", "status": "complete",
        "render_stage_status": "rendered-unreviewed", "visual_review_reported_separately": True,
        "protocol_sha256": protocol_hash, "renderer_sha256": receipt["renderer_sha256"],
        "source_authentication": {key: receipt["source_authentication"][key] for key in (
            "capsule_sha256", "panel_manifest_sha256", "r146_geometry_helper_sha256", "roles_sha256", "source_parser_sha256")},
        "source_panel_identity_sha256": receipt["source_panel"]["panel_identity_sha256"],
        "runtime": {key: receipt["runtime"][key] for key in ("Pillow", "numpy", "opencv")},
        "counts": {key: receipt["counts"][key] for key in (
            "source_images_decoded", "source_labels_parsed", "other_role_labels_parsed", "source_targets",
            "target_view_cells", "raster_views", "four_target_contact_sheets", "single_target_detail_sheets",
            "overview_pages", "detector_forwards", "training_updates")},
        "per_photo_counts": [{"photograph": name, "source_fronts": p["source_fronts"],
                              "target_view_cells": 4 * p["source_fronts"],
                              "contact_sheets": (p["source_fronts"] + 3) // 4,
                              "detail_sheets": p["source_fronts"]} for name, p in sorted(photos.items())],
        "views": [{"name": "original", "clockwise_degrees": None},
                  *[{"name": v, "clockwise_degrees": a} for v, a in zip(VIEWS, (-20, 0, 20))]],
        "canvas_size_width_height": [1472, 1472], "scale": 1, "resize": False,
        "raster_interpolation": "OpenCV INTER_LINEAR", "border_rgb": [114, 114, 114],
        "inspection_display": "Integer nearest-neighbor enlargement with raw companions; reduced overviews are navigation only.",
        "limits": ["Source hashes and rendering arithmetic do not establish visual annotation correctness.",
                   "Image files, filenames, coordinates, private review notes and local paths are intentionally absent."],
    }
    for value in [public_receipt["renderer_sha256"], public_receipt["source_panel_identity_sha256"],
                  *public_receipt["source_authentication"].values()]:
        require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
                "Malformed public provenance digest")
    for value in public_receipt["runtime"].values():
        require(isinstance(value, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+(?:[a-zA-Z0-9.+-]*)", value) is not None,
                "Malformed runtime version")
    for value in public_receipt["counts"].values():
        integer(value, "render receipt count")
    return results, public_receipt


def check_public_privacy(public: dict, layout: dict, ledgers: list[dict]) -> None:
    forbidden = set()

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"source_id", "source_id_private", "source_image_file"} and isinstance(item, str):
                    forbidden.add(item)
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str) and value.startswith("/"):
            forbidden.add(value)

    collect(layout)
    collect(ledgers)
    serialized = json_bytes(public).decode()
    require(all(token not in serialized for token in forbidden), "Private identifier/path leaked to public export")
    require(not re.search(r'"(?:row_zero_based|source_id|source_image_file|keypoints|bbox_xyxy|nominal_visible_front_xyxy|nominal_visible_xyxy|path)"', serialized),
            "Private field leaked to public export")
    require(not re.search(r"(?:/workspace/|/home/|frame_[0-9]|new_[0-9]|old_[0-9]|\.png\b|\.jpg\b)", serialized),
            "Private image/path token leaked to public export")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--render-receipt", type=Path, required=True)
    parser.add_argument("--review", type=Path, action="append", required=True)
    parser.add_argument("--r148-results", type=Path, required=True)
    parser.add_argument("--eligibility-cross-review", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--private-receipt", type=Path, required=True)
    parser.add_argument("--qualify-exploratory-all-f", action="store_true",
                        help="Record the already-authorized research decision; never a numerical tolerance gate.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    private_path = args.private_receipt.resolve()
    require(not private_path.is_relative_to(repo) and not private_path.is_relative_to(args.output_dir.resolve()),
            "Private aggregation receipt must be outside the repository and public output directory")
    paths = [("protocol", args.protocol), ("private_layout", args.layout),
             ("private_render_receipt", args.render_receipt), ("r148_results", args.r148_results)]
    paths += [(f"private_review_{i + 1}", path) for i, path in enumerate(args.review)]
    if args.eligibility_cross_review:
        paths.append(("private_eligibility_cross_review", args.eligibility_cross_review))
    documents, input_receipts = {}, []
    for role, path in paths:
        document, digest = read_json(path)
        documents[role] = document
        input_receipts.append({"role": role, "path": str(path.resolve()), "sha256": digest})
    hashes = {item["role"]: item["sha256"] for item in input_receipts}
    require(hashes["protocol"] == PROTOCOL_SHA256, "Protocol differs from the approved R149 declaration")
    ledgers = [documents[f"private_review_{i + 1}"] for i in range(len(args.review))]
    for ledger in ledgers:
        if "render_receipt_sha256" in ledger:
            require(ledger["render_receipt_sha256"] == hashes["private_render_receipt"], "Review render receipt hash mismatch")
    results, receipt = aggregate(documents["protocol"], documents["private_layout"],
                                 documents["private_render_receipt"], ledgers, documents["r148_results"],
                                 PROTOCOL_SHA256, args.qualify_exploratory_all_f)
    analyzer_hash = sha256(Path(__file__).read_bytes())
    provenance = {"protocol_sha256": PROTOCOL_SHA256, "analyzer_sha256": analyzer_hash,
                  "private_layout_sha256": hashes["private_layout"],
                  "private_render_receipt_sha256": hashes["private_render_receipt"],
                  "r148_results_sha256": hashes["r148_results"],
                  "review_ledger_sha256": sorted(hashes[f"private_review_{i + 1}"] for i in range(len(args.review)))}
    if args.eligibility_cross_review:
        cross = documents["private_eligibility_cross_review"]
        require(cross["schema"] == "r149-eligibility-cross-review-v1"
                and cross["protocol_sha256"] == PROTOCOL_SHA256
                and cross["reviewed_ledger_sha256"] in provenance["review_ledger_sha256"],
                "Cross-review does not bind a supplied final review ledger")
        finding = cross["finding"]
        require(finding["positive_hold_trigger_found"] is False
                and finding["whole_photo_hold_recommended"] is False,
                "Cross-review hold finding needs reconciliation before publication")
        provenance["eligibility_cross_review_sha256"] = hashes["private_eligibility_cross_review"]
        results["qualification"]["eligibility_cross_review"] = {
            "targeted_case_count": 1, "positive_hold_trigger_found": False,
            "whole_photo_hold_recommended": False,
            "scope": "Targeted assistant second reading of one all-null-boundary case; not a repeated full-panel audit or independent human adjudication.",
        }
    receipt["provenance"] = provenance
    receipt_bytes = json_bytes(receipt)
    results["provenance"] = dict(provenance, public_render_receipt_sha256=sha256(receipt_bytes))
    for value in (results, receipt):
        check_public_privacy(value, documents["private_layout"], ledgers)
    result_bytes = json_bytes(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_bytes(result_bytes)
    (args.output_dir / "render-receipt.json").write_bytes(receipt_bytes)
    private_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.write_bytes(json_bytes({
        "schema": "r149-private-aggregation-receipt-v1", "status": "complete",
        "analyzer_sha256": analyzer_hash, "inputs": input_receipts,
        "outputs": [{"path": str((args.output_dir / name).resolve()), "sha256": sha256(data), "bytes": len(data)}
                    for name, data in (("results.json", result_bytes), ("render-receipt.json", receipt_bytes))],
        "coverage": results["coverage"], "qualify_exploratory_all_f_requested": args.qualify_exploratory_all_f,
        "aggregation_reads_camera_pixels": False, "aggregation_infers_visual_judgments": False,
    }))
    print(json.dumps({"status": "complete", "results_sha256": sha256(result_bytes),
                      "public_render_receipt_sha256": sha256(receipt_bytes),
                      "coverage": results["coverage"],
                      "quantitative_records": results["quantitative"]["all_views"]["target_view_records"],
                      "complete_boundary_boxes": results["quantitative"]["all_views"]["complete_boundary_boxes"],
                      "unsupported_boundary_fields": results["quantitative"]["all_views"]["unsupported_boundary_fields"]}, indent=2))


if __name__ == "__main__":
    main()
