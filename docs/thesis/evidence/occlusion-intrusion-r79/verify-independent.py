#!/usr/bin/env python3
"""Independent scalar/cell-partition verification of the R79 cached probe.

This verifier does not import, execute, or call the producer. It reads the frozen
R74 cache and independently reconstructs every reported anchor and aggregate.
Rectangle coverage is integrated over disjoint elementary cells, rather than
the producer's outside strips and interval-union sweep. Finite differences use
a separate scalar loss function, not the analytic-gradient implementation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

import numpy as np


SIGN_TOL = 1e-12
ARCHIVE_SHA = "25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a"
ARCHIVE_BYTES = 114172522
MEMBERS = ("assigned-boxes.json.gz", "targets.json.gz", "case-anchors.json.gz", "images.json")
MAX_ERRORS = defaultdict(float)
COMPARE_COUNTS = Counter()


def read_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def digest(path):
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def check(expected, observed, path="root"):
    """Compare structure and classification exactly; floats by declared scale."""
    if isinstance(expected, dict):
        assert set(expected) == set(observed), (path, set(expected) ^ set(observed))
        for key in expected:
            check(expected[key], observed[key], path + "/" + key)
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(observed), (path, len(expected), len(observed))
        for i, (a, b) in enumerate(zip(expected, observed)):
            check(a, b, path + "/" + str(i))
    elif isinstance(expected, float):
        assert isinstance(observed, (int, float)) and math.isfinite(observed), (path, observed)
        field = next((part for part in reversed(path.split("/")) if not part.isdigit()), path)
        if any(word in path for word in ("gradient", "correction", "projection", "repulsion_loss", "diagnostic_weight")):
            absolute = 2e-13
        elif "area" in path:
            absolute = 2e-8
        else:
            absolute = 5e-11
        error = abs(expected - observed)
        MAX_ERRORS[field] = max(MAX_ERRORS[field], error)
        COMPARE_COUNTS["floating_values"] += 1
        assert math.isclose(expected, observed, rel_tol=2e-12, abs_tol=absolute), (path, expected, observed, error)
    else:
        COMPARE_COUNTS["exact_values"] += 1
        assert expected == observed, (path, expected, observed)


def rect_area(r):
    return max(r[2] - r[0], 0.0) * max(r[3] - r[1], 0.0)


def common_area(a, b):
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return x * y


def jaccard(a, b):
    overlap = common_area(a, b)
    return overlap / (rect_area(a) + rect_area(b) - overlap)


def cell_intrusion(pred, owner, others):
    """Integrate covered elementary rectangles; never count overlaps twice."""
    extra = rect_area(pred) - common_area(pred, owner)
    clipped = [(max(pred[0], b[0]), max(pred[1], b[1]), min(pred[2], b[2]), min(pred[3], b[3]))
               for b in others if common_area(pred, b) > 0]
    if not clipped:
        return extra, 0.0
    xs = {pred[0], pred[2]}
    ys = {pred[1], pred[3]}
    for box in clipped + [owner]:
        xs.update(x for x in (box[0], box[2]) if pred[0] < x < pred[2])
        ys.update(y for y in (box[1], box[3]) if pred[1] < y < pred[3])
    xs, ys = sorted(xs), sorted(ys)
    areas = []
    for left, right in zip(xs[:-1], xs[1:]):
        mx = (left + right) / 2
        for top, bottom in zip(ys[:-1], ys[1:]):
            my = (top + bottom) / 2
            if owner[0] < mx < owner[2] and owner[1] < my < owner[3]:
                continue
            if any(b[0] < mx < b[2] and b[1] < my < b[3] for b in clipped):
                areas.append((right - left) * (bottom - top))
    covered = math.fsum(areas)
    assert -2e-8 <= covered <= extra + 2e-8
    return extra, min(extra, max(0.0, covered))


def scalar_loss(pred, other):
    x = min(1.0, common_area(pred, other) / rect_area(other))
    return -math.log1p(-x) if x <= 0.5 else 2 * x - 1 + math.log(2)


def scalar_derivative(pred, other):
    """Four independent moving-boundary derivatives of rectangle intersection."""
    overlap_x = min(pred[2], other[2]) - max(pred[0], other[0])
    overlap_y = min(pred[3], other[3]) - max(pred[1], other[1])
    if overlap_x <= 0 or overlap_y <= 0:
        return [0.0] * 4
    intersection_over_gt = overlap_x * overlap_y / rect_area(other)
    slope = 1 / (1 - intersection_over_gt) if intersection_over_gt <= 0.5 else 2.0
    deriv = []
    for i in range(4):
        active = pred[i] > other[i] if i < 2 else pred[i] < other[i]
        boundary_fraction = 0.5 if pred[i] == other[i] else float(active)
        span = overlap_y if i % 2 == 0 else overlap_x
        deriv.append(((-1) if i < 2 else 1) * boundary_fraction * span * slope / rect_area(other))
    return deriv


def central_difference(pred, other, step=1e-4):
    deriv = []
    for axis in range(4):
        minus, plus = list(pred), list(pred)
        minus[axis] -= step
        plus[axis] += step
        deriv.append((scalar_loss(plus, other) - scalar_loss(minus, other)) / (2 * step))
    return deriv


def norm(xs):
    return math.sqrt(math.fsum(x * x for x in xs))


def sign(x):
    return 0 if x == 0 else (1 if x > 0 else -1)


def select_other(pred, targets, owner_id):
    choices = [(jaccard(pred, t["bbox_xyxy_input_px"]), t["target_id"], t)
               for t in targets if t["target_id"] != owner_id]
    if not choices:
        return None, False
    choices.sort(key=lambda x: (-x[0], x[1]))
    first = choices[0]
    return first[2], first[0] > 0 and sum(x[0] == first[0] for x in choices) > 1


def reconstruct(row, by_image, target_map, image_map, fd_stats):
    identity = (row["split"], row["image_id"])
    pred = row["pred_bbox_xyxy_input_px"]
    assert len(pred) == 4 and all(math.isfinite(x) for x in pred) and rect_area(pred) > 0
    out = {k: row.get(k) for k in ("split", "image_id", "anchor_index", "foreground", "owner_target_id", "known_corners", "known_corner_side", "q", "p", "stride_px")}
    out["pred_bbox_xyxy_input_px"] = pred
    if not row["foreground"]:
        assert row["owner_target_id"] is None and row["q"] == 0
        out.update(treatment_domain="unassigned-no-owner", weighted_gradient_xyxy=[0.0] * 4, gradient_l2=0.0)
        return out, [0.0] * 4
    target = target_map[identity + (row["owner_target_id"],)]
    owner = target["bbox_xyxy_input_px"]
    assert owner == row["target_bbox_xyxy_input_px"]
    assert row["known_corners"] == target["known_corners"]
    assert row["known_corner_side"] == target["known_corner_side"]
    assert row["anchor_index"] in target["surviving_anchor_indices"]
    normalizer = image_map[identity]["normalizer"]
    assert normalizer == row["target_scores_sum"] and normalizer >= 1
    assert math.isfinite(row["q"]) and row["q"] >= 0
    weight = row["q"] / normalizer
    alternatives = [t["bbox_xyxy_input_px"] for t in by_image[identity] if t["target_id"] != row["owner_target_id"]]
    extra, covered = cell_intrusion(pred, owner, alternatives)
    other_target, tied = select_other(pred, by_image[identity], row["owner_target_id"])
    other = other_target["bbox_xyxy_input_px"] if other_target else None
    loss, iog, owner_iog = 0.0, None, None
    unit = [0.0] * 4
    equal, contact, strict = False, False, False
    if other is not None:
        loss = scalar_loss(pred, other)
        iog = common_area(pred, other) / rect_area(other)
        owner_iog = common_area(owner, other) / rect_area(other)
        unit = scalar_derivative(pred, other)
        equal = any(pred[i] == other[i] for i in range(4))
        widths = [min(pred[i + 2], other[i + 2]) - max(pred[i], other[i]) for i in (0, 1)]
        contact = (widths[0] == 0 and widths[1] >= 0) or (widths[1] == 0 and widths[0] >= 0)
        strict = pred[0] < other[0] and pred[1] < other[1] and pred[2] > other[2] and pred[3] > other[3]
        distances = [abs(pred[i] - other[j]) for i in range(4) for j in range(4) if i % 2 == j % 2]
        if min(distances) > 1e-3:
            fd = central_difference(pred, other)
            for a, b in zip(unit, fd):
                fd_stats["max_abs_error"] = max(fd_stats["max_abs_error"], abs(a - b))
                assert abs(a - b) <= 1e-8 + 1e-5 * abs(a), (identity, row["anchor_index"], unit, fd)
            fd_stats["rows"] += 1
        else:
            fd_stats["excluded_near_kinks"] += 1
    gradient = [u * weight for u in unit]
    errors = [p - o for p, o in zip(pred, owner)]
    correction = [g * sign(e) for g, e in zip(gradient, errors)]
    error_norm = norm(errors)
    known, opposite = None, None
    if row["known_corners"] == 1:
        assert row["known_corner_side"] in ("left", "right")
        i = 0 if row["known_corner_side"] == "left" else 2
        known, opposite = correction[i], correction[2 - i]
    ratio = (pred[2] - pred[0]) / (owner[2] - owner[0])
    out.update({
        "treatment_domain": "assigned-positive-weight" if weight > 0 else "assigned-zero-weight",
        "owner_bbox_xyxy_input_px": owner, "owner_edge_error_px": errors,
        "normalizer": normalizer, "diagnostic_weight": weight,
        "width_ratio": ratio, "overwide": ratio > 1.5,
        "extra_area": extra, "other_annotated_extra_area": covered,
        "unannotated_extra_area": extra - covered,
        "other_annotated_extra_fraction": covered / extra if extra > 0 else None,
        "selected_other_id": other_target["target_id"] if other_target else None,
        "selected_other_bbox_xyxy_input_px": other,
        "selected_other_iog": iog, "owner_selected_other_iog": owner_iog,
        "unit_repulsion_loss": loss, "weighted_repulsion_loss": weight * loss,
        "unit_gradient_l2": norm(unit), "strict_nonowner_containment": strict,
        "weighted_gradient_xyxy": gradient, "gradient_l2": norm(gradient),
        "corrective_projection": math.fsum(g * e / error_norm for g, e in zip(gradient, errors)) if error_norm else 0.0,
        "edge_correction": correction, "opposite_side_correction": opposite,
        "known_side_correction": known,
        "nearly_aligned_abs_gradient_sum": math.fsum(abs(g) for g, e in zip(gradient, errors) if abs(e) <= 1),
        "equal_edge": equal, "contact": contact, "positive_selection_tie": tied,
    })
    return out, unit


def describe(xs):
    xs = [float(x) for x in xs if x is not None]
    return {"n": len(xs), "mean": statistics.mean(xs) if xs else None,
            "median": statistics.median(xs) if xs else None,
            "min": min(xs) if xs else None, "max": max(xs) if xs else None}


def signs(xs):
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "positive": sum(x > SIGN_TOL for x in xs),
            "negative": sum(x < -SIGN_TOL for x in xs), "zero": sum(abs(x) <= SIGN_TOL for x in xs)}


def aggregate(batch):
    fg = [r for r in batch if r["foreground"]]
    out = {
        "records": len(batch), "images": len({(r["split"], r["image_id"]) for r in batch}),
        "eligible_foregrounds": len(fg), "unassigned": len(batch) - len(fg),
        "positive_weight": sum(r["q"] > 0 for r in fg),
        "owners": len({(r["split"], r["image_id"], r["owner_target_id"]) for r in fg}),
    }
    predicates = {
        "overwide": lambda r: r["width_ratio"] > 1.5,
        "positive_other_overlap": lambda r: r["selected_other_iog"] is not None and r["selected_other_iog"] > 0,
        "positive_extra_area_in_other_boxes": lambda r: r["other_annotated_extra_area"] > SIGN_TOL,
        "positive_other_loss_zero_gradient": lambda r: r["selected_other_iog"] is not None and r["selected_other_iog"] > 0 and r["gradient_l2"] <= SIGN_TOL,
        "positive_other_loss_exact_zero_unit_gradient": lambda r: r["selected_other_iog"] is not None and r["selected_other_iog"] > 0 and r["unit_gradient_l2"] == 0,
        "strict_nonowner_containment": lambda r: r["strict_nonowner_containment"],
        "nonzero_weighted_gradient": lambda r: r["gradient_l2"] > SIGN_TOL,
        "intrinsic_owner_other_overlap": lambda r: r["owner_selected_other_iog"] is not None and r["owner_selected_other_iog"] > 0,
        "selected_iog_exceeds_owner_iog": lambda r: r["selected_other_iog"] is not None and r["selected_other_iog"] > r["owner_selected_other_iog"] + SIGN_TOL,
        "equal_edge": lambda r: r["equal_edge"], "contact": lambda r: r["contact"],
        "positive_selection_tie": lambda r: r["positive_selection_tie"],
    }
    for name, predicate in predicates.items():
        out[name] = sum(predicate(r) for r in fg)
    for name in ("corrective_projection", "opposite_side_correction", "known_side_correction"):
        out[name] = signs(r[name] for r in fg)
    for name, field in (("width_ratio", "width_ratio"), ("extra_fraction_inside_other_boxes", "other_annotated_extra_fraction"), ("nearly_aligned_gradient", "nearly_aligned_abs_gradient_sum")):
        out[name] = describe(r[field] for r in fg)
    return out


def independent_fixtures():
    cases = {
        "separated": ([0, 0, 10, 10], [12, 0, 22, 10], [0, 0, 0, 0]),
        "partial_overlap": ([0, 0, 12, 10], [10, 1, 20, 9], [0, 0, 0.125, 0]),
        "strict_containment": ([0, 0, 20, 20], [5, 5, 10, 10], [0, 0, 0, 0]),
        "contact_convention": ([0, 0, 10, 10], [10, 0, 20, 10], [0, 0, 0, 0]),
        "equality_symmetric_half": ([0, 0, 10, 10], [0, 1, 20, 9], [-0.05, 0, 0.1, 0]),
        "legitimate_overlap_at_correct_owner": ([1, 1, 11, 11], [9, 0, 19, 12], [0, -0.02, 0.1, 0.02]),
    }
    result = {}
    for name, (pred, other, expected) in cases.items():
        got = scalar_derivative(pred, other)
        assert all(math.isclose(a, b, abs_tol=1e-15) for a, b in zip(expected, got))
        result[name] = {"unit_loss": scalar_loss(pred, other), "unit_gradient": got}
    assert scalar_loss(*cases["strict_containment"][:2]) > 0
    assert cell_intrusion([0, 0, 20, 10], [0, 0, 10, 10], [[8, 0, 15, 10], [12, 0, 18, 10]]) == (100, 80)
    # Selection resolves target-ID order independently of input enumeration.
    choices = [{"target_id": name, "bbox_xyxy_input_px": box} for name, box in
               (("owner", [0, 0, 10, 10]), ("z-other", [8, 0, 15, 10]), ("a-other", [8, 0, 15, 10]))]
    selected, tied = select_other([0, 0, 20, 10], choices, "owner")
    assert selected["target_id"] == "a-other" and tied
    assert select_other([0, 0, 20, 10], choices[:1], "owner") == (None, False)
    # Positive projection is the negative derivative of owner error under descent.
    pred, owner, other = [0, 0, 12, 10], [0, 0, 10, 10], [10, 1, 20, 9]
    g = scalar_derivative(pred, other)
    error = [p - o for p, o in zip(pred, owner)]
    projection = math.fsum(a * b / norm(error) for a, b in zip(g, error))
    rate = (norm([e - 1e-5 * d for e, d in zip(error, g)]) - norm([e + 1e-5 * d for e, d in zip(error, g)])) / 2e-5
    assert math.isclose(rate, -projection, abs_tol=1e-10)
    return {"cases": result, "cell_union_no_double_count": True, "lexicographic_selection_tie": True,
            "single_target_has_no_nonowner": True, "descent_projection_sign": True,
            "contact_zero_is_declared_convention_not_unique_derivative": True}


def opposite_zero_audit(rows, unit_by_key):
    out = {"records": len(rows), "weighted_correction_zero_at_1e-12": 0,
           "exact_zero_unweighted_opposite_gradient": 0, "exact_zero_unweighted_correction": 0,
           "already_aligned_opposite_edge": 0, "tiny_nonzero_weighted_corrections": []}
    for r in rows:
        i = 2 if r["known_corner_side"] == "left" else 0
        g = unit_by_key[(r["split"], r["image_id"], r["anchor_index"])][i]
        e = r["owner_edge_error_px"][i]
        weighted = r["opposite_side_correction"]
        out["weighted_correction_zero_at_1e-12"] += abs(weighted) <= SIGN_TOL
        out["exact_zero_unweighted_opposite_gradient"] += g == 0
        out["exact_zero_unweighted_correction"] += g * sign(e) == 0
        out["already_aligned_opposite_edge"] += e == 0
        if 0 < abs(weighted) <= SIGN_TOL:
            out["tiny_nonzero_weighted_corrections"].append({"image_id": r["image_id"], "anchor_index": r["anchor_index"], "q": r["q"], "unit_opposite_gradient": g, "weighted_correction": weighted})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = repo / "docs/thesis/evidence/occlusion-intrusion-r79"
    producer = repo / "scripts/analyze_occlusion_intrusion_r79.py"
    manifest = read_json(out / "input-manifest.json")
    validation = read_json(out / "validation.json")
    historical = read_json(repo / "docs/thesis/evidence/current-assignment-r74/package-validation.json")["files"]
    protocol = read_json(out / "protocol.json")
    before = {name: digest(out / name) for name in validation["outputs"]}
    before["validation.json"] = digest(out / "validation.json")
    before["producer_script"] = digest(producer)
    assert before["producer_script"]["sha256"] == validation["script_sha256"]
    assert before["protocol.json"]["sha256"] == validation["protocol_sha256"]
    for name, record in validation["outputs"].items():
        assert before[name] == record, ("producer_output_hash", name)
    archive_receipt = digest(args.archive)
    assert archive_receipt == {"bytes": ARCHIVE_BYTES, "sha256": ARCHIVE_SHA}
    assert protocol["source_archive_sha256"] == ARCHIVE_SHA
    inputs, input_hashes = {}, {}
    with zipfile.ZipFile(args.archive) as archive:
        for name in MEMBERS:
            raw = archive.read(name)
            record = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            assert record == {key: historical[name][key] for key in ("bytes", "sha256")}
            assert record == manifest["members"][name] == validation["inputs"][name]
            assert digest(args.inputs / name) == record
            input_hashes[name] = record
            inputs[name] = read_json(args.inputs / name)
    source = inputs["assigned-boxes.json.gz"]
    targets = [t for t in inputs["targets.json.gz"] if t["branch"] == "one2many"]
    images = [t for t in inputs["images.json"] if t["branch"] == "one2many"]
    cases = inputs["case-anchors.json.gz"]
    target_map = {(t["split"], t["image_id"], t["target_id"]): t for t in targets}
    image_map = {(t["split"], t["image_id"]): t for t in images}
    by_image = defaultdict(list)
    for t in targets:
        by_image[t["split"], t["image_id"]].append(t)
    assert len(target_map) == len(targets) == 4442 and len(image_map) == len(images) == 157
    rows_out = read_json(out / "assigned-records.json.gz")["rows"]
    assert len(source) == len(rows_out) == 44086
    rows, unit_map, source_map, row_map = [], {}, {}, {}
    fd = {"rows": 0, "excluded_near_kinks": 0, "max_abs_error": 0.0}
    for i, (original, actual) in enumerate(zip(source, rows_out)):
        key = (original["split"], original["image_id"], original["anchor_index"])
        assert key not in source_map
        expected, unit = reconstruct(original, by_image, target_map, image_map, fd)
        check(expected, actual, "assigned")
        rows.append(expected)
        source_map[key], row_map[key], unit_map[key] = original, expected, unit
        if (i + 1) % 10000 == 0:
            print(json.dumps({"verified_anchors": i + 1}), flush=True)
    assert fd["rows"] == validation["finite_difference_rows"]
    assert fd["excluded_near_kinks"] == validation["finite_difference_skipped_kinks"]
    cases_out = read_json(out / "case-records.json")["rows"]
    assert len(cases) == len(cases_out) == 81
    verified_cases = []
    owner_mismatches = []
    for original, actual in zip(cases, cases_out):
        key = (original["split"], original["image_id"], original["anchor_index"])
        if original["foreground"]:
            stored = source_map[key]
            for field in ("owner_target_id", "q", "p", "target_bbox_xyxy_input_px", "pred_bbox_xyxy_input_px", "known_corners", "known_corner_side"):
                assert original[field] == stored[field]
            expected = dict(row_map[key])
        else:
            assert key not in source_map
            expected, unit = reconstruct(original, by_image, target_map, image_map, fd)
        for field in ("case_id", "case_kind", "anchor_role", "saved_status", "descriptive_reference_id", "descriptive_known_corners", "descriptive_known_corner_side", "descriptive_reference_bbox_xyxy_input_px"):
            expected[field] = original.get(field)
        expected["owner_equals_descriptive_reference"] = (original["owner_target_id"] == original["descriptive_reference_id"]) if original["foreground"] else None
        if expected["owner_equals_descriptive_reference"] is False:
            owner_mismatches.append({key: expected[key] for key in ("case_id", "anchor_role", "owner_target_id", "descriptive_reference_id")})
        check(expected, actual, "cases")
        verified_cases.append(expected)
    summary = read_json(out / "summary.json")
    expected_groups = {}
    for split in ("training", "development"):
        batch = [r for r in rows if r["split"] == split]
        expected_groups[split] = {"all": aggregate(batch), "overwide": aggregate([r for r in batch if r["overwide"]])}
        for k in (0, 1, 2):
            subset = [r for r in batch if r["known_corners"] == k]
            expected_groups[split][f"known_{k}"] = aggregate(subset)
            expected_groups[split][f"known_{k}_overwide"] = aggregate([r for r in subset if r["overwide"]])
    check(expected_groups, summary["groups"], "summary/groups")
    cg = defaultdict(list)
    for r in verified_cases:
        cg["/".join((r["case_kind"], r["anchor_role"], str(r["saved_status"])))].append(r)
    check({key: aggregate(batch) for key, batch in cg.items()}, summary["case_groups"], "summary/case_groups")
    assert summary["case_owner_differs_descriptive"] == len(owner_mismatches) == 3
    assert summary["case_owner_matches_descriptive"] == sum(r["owner_equals_descriptive_reference"] is True for r in verified_cases) == 60
    target_rows = read_json(out / "target-records.json.gz")["rows"]
    owned, imaged = defaultdict(list), defaultdict(list)
    for row in rows:
        owned[row["split"], row["image_id"], row["owner_target_id"]].append(row)
        imaged[row["split"], row["image_id"]].append(row)
    assert set(owned) == set(target_map), "All actual targets must remain represented"
    expected_targets = [{"split": key[0], "image_id": key[1], "target_id": key[2], "known_corners": target_map[key]["known_corners"], **aggregate(owned[key])} for key in sorted(owned)]
    check(expected_targets, target_rows, "target_aggregates")
    expected_images = []
    for key in sorted(image_map):
        assert len(imaged[key]) == image_map[key]["native_foreground"]
        assert len(by_image[key]) == image_map[key]["source_targets"]
        expected_images.append({"split": key[0], "image_id": key[1], **aggregate(imaged[key])})
    check(expected_images, read_json(out / "per-image.json"), "image_aggregates")
    counts = {"assigned_records": len(rows), "case_records": len(verified_cases), "target_records": len(owned), "image_records": len(image_map)}
    check(counts, summary["counts"], "counts")
    coverage = {}
    for split in ("training", "development"):
        batch = [r for r in rows if r["split"] == split]
        photos = [r for r in images if r["split"] == split]
        refs = [r for r in targets if r["split"] == split]
        coverage[split] = {"anchors": len(batch), "references": len(refs), "images_in_cache": len(photos),
                           "images_with_assignments": sum(r["native_foreground"] > 0 for r in photos),
                           "empty_images": [r["image_id"] for r in photos if r["native_foreground"] == 0],
                           "q_exact_zero": sum(r["q"] == 0 for r in batch),
                           "q_min": min(r["q"] for r in batch),
                           "positive_iog_exact_zero_unit_gradient": sum(r["selected_other_iog"] > 0 and r["unit_gradient_l2"] == 0 for r in batch),
                           "positive_iog_small_nonzero_weighted_gradient": sum(r["selected_other_iog"] > 0 and r["unit_gradient_l2"] > 0 and r["gradient_l2"] <= SIGN_TOL for r in batch)}
    zero_groups = {
        "training_overwide_one_known": [r for r in rows if r["split"] == "training" and r["known_corners"] == 1 and r["overwide"]],
        "selected_one_known_other_extras": [r for r in verified_cases if r["foreground"] and r["case_kind"] == "unmatched" and r["saved_status"] == "other_extra" and r["known_corners"] == 1],
        "assigned_one_known_geometry_misses": [r for r in verified_cases if r["foreground"] and r["case_kind"] == "miss" and r["saved_status"] == "no_iou_eligible_decoded_box" and r["known_corners"] == 1],
    }
    fixtures = independent_fixtures()
    after = {name: digest(out / name) for name in validation["outputs"]}
    after["validation.json"] = digest(out / "validation.json")
    after["producer_script"] = digest(producer)
    assert before == after, "Producer artifacts changed during verification"
    receipt = {
        "schema": "occlusion-intrusion-r79-independent-validation-v1", "status": "passed",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "verifier": {"filename": Path(__file__).name, **digest(Path(__file__))},
        "independence": {"producer_imported_or_executed": False,
                         "geometry": "All anchor areas recomputed by disjoint elementary-cell coverage, without outside strips or interval-union sweep",
                         "loss_and_derivative": "Independent scalar loss and moving-boundary derivatives; finite differences call the scalar loss only",
                         "aggregation": "All group, target, image and case aggregates recomputed from independently reconstructed rows",
                         "no_model_inference_or_training": True},
        "source_archive": archive_receipt, "source_members": input_hashes,
        "checked_artifacts": after, "stable_during_validation": True,
        "counts": counts, "coverage": coverage,
        "owner_validation": {"all_assigned_owners_exact": len(rows), "all_target_surviving_anchor_memberships_checked": len(rows),
                             "all_case_selectors": len(verified_cases), "assigned_case_selectors": sum(r["foreground"] for r in verified_cases),
                             "unassigned_case_selectors_excluded": sum(not r["foreground"] for r in verified_cases),
                             "actual_owner_differs_from_descriptive_reference": owner_mismatches,
                             "greatest_overlap_reference_never_substituted_for_owner": True},
        "finite_difference": {**fd, "step_px": 1e-4, "nondifferentiability_exclusion_distance_px": 1e-3,
                              "absolute_tolerance": 1e-8, "relative_tolerance": 1e-5},
        "comparison": {"counts": dict(COMPARE_COUNTS), "max_abs_error_by_field": dict(sorted(MAX_ERRORS.items())),
                       "relative_tolerance": 2e-12, "gradient_loss_projection_absolute_tolerance": 2e-13,
                       "area_absolute_tolerance": 2e-8, "other_absolute_tolerance": 5e-11,
                       "discrete_counts_and_threshold_categories": "exact"},
        "synthetic_checks": fixtures,
        "opposite_edge_exact_zero_audit": {name: opposite_zero_audit(batch, unit_map) for name, batch in zero_groups.items()},
        "scientific_scope_checks": {
            "sigma": 0.5, "overwide_ratio_cutoff_strict": 1.5, "sign_classification_tolerance": SIGN_TOL,
            "selected_nonowner": "greatest IoU to decoded box, lexicographic ID ties, held fixed; explicit adaptation of proposal-selected RepGT",
            "known_side": "uses actual owner corner availability; does not claim a keypoint is on the box edge",
            "projection": "positive g dot normalized owner error means infinitesimal descent decreases owner box error",
            "containment": "positive loss and exact zero edge gradient possible when prediction strictly contains the selected nonowner",
            "tiny_weights": "reported separately from exact unweighted zero gradients",
            "repbox": "not tested; paper's RepBox excludes same-owner pairs",
            "development": "counterfactual assignment diagnostic, not training exposure",
            "checkpoint": protocol["source_checkpoint"],
            "limitations": ["does not evaluate a trained Repulsion Loss model", "does not establish pixel ownership from rectangle overlap", "does not establish deployment benefit or a same-owner duplicate-removal result", "anchor rows are dependent observations, not independent captures"]
        },
    }
    (out / "independent-validation.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "counts": counts, "coverage": coverage, "finite_difference": fd,
                      "opposite_edge_exact_zero_audit": receipt["opposite_edge_exact_zero_audit"]}, indent=2))


if __name__ == "__main__":
    main()
