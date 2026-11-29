#!/usr/bin/env python3
"""Replay a fixed cross-target intrusion/edge-gradient probe from R74 caches.

No model imports, image forwards, reassignment, annotation changes or optimization.
The protocol is a decoded-box adaptation, not the original two-stage RepGT loss.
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
import zipfile

import numpy as np


ARCHIVE_SHA = "25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a"
ARCHIVE_BYTES = 114172522
TOL = 1e-12
FD_STEP = 1e-4
FD_MARGIN = 1e-3


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(value)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def valid_box(box):
    a = np.asarray(box, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all() or not (a[2] > a[0] and a[3] > a[1]):
        raise ValueError(f"Invalid box: {box!r}")
    return a


def area(box) -> float:
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def intersection(a, b):
    return np.array([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def overlap_arrays(pred, boxes):
    if not len(boxes):
        return np.zeros(0), np.zeros(0)
    wh = np.maximum(np.minimum(pred[2:], boxes[:, 2:]) - np.maximum(pred[:2], boxes[:, :2]), 0)
    inter = wh[:, 0] * wh[:, 1]
    sizes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter, inter / (area(pred) + sizes - inter)


def union_area(rectangles) -> float:
    rects = [r for r in rectangles if area(r) > 0]
    if not rects:
        return 0.0
    xs = sorted({float(r[i]) for r in rects for i in (0, 2)})
    total = 0.0
    for left, right in zip(xs, xs[1:]):
        spans = sorted((float(r[1]), float(r[3])) for r in rects if r[0] < right and r[2] > left)
        length = 0.0
        if spans:
            start, end = spans[0]
            for lo, hi in spans[1:]:
                if lo > end:
                    length += end - start
                    start, end = lo, hi
                else:
                    end = max(end, hi)
            length += end - start
        total += (right - left) * length
    return total


def outside_strips(pred, owner):
    cut = intersection(pred, owner)
    if area(cut) == 0:
        return [pred]
    x0, y0, x1, y1 = pred
    a, b, c, d = cut
    candidates = [[x0, y0, a, y1], [c, y0, x1, y1], [a, y0, c, b], [a, d, c, y1]]
    return [np.asarray(r) for r in candidates if area(r) > 0]


def intrusion_area(pred, owner, other_boxes):
    strips = outside_strips(pred, owner)
    extra = math.fsum(area(s) for s in strips)
    covered = math.fsum(union_area([intersection(s, b) for b in other_boxes]) for s in strips)
    if covered < -1e-8 or covered > extra + 1e-8:
        raise AssertionError((extra, covered))
    return extra, max(0.0, min(extra, covered))


def smooth_ln(x):
    if not (0 <= x <= 1 + 1e-14):
        raise ValueError(x)
    x = min(float(x), 1.0)
    if x <= 0.5:
        return -math.log1p(-x), 1.0 / (1.0 - x)
    return 2.0 * (x - 0.5) + math.log(2.0), 2.0


def loss_gradient(pred, other):
    """Analytic fixed-nonowner loss and gradient, with declared boundary conventions."""
    inter = intersection(pred, other)
    width = inter[2] - inter[0]
    height = inter[3] - inter[1]
    equality = bool(np.any(pred == other))
    contact = bool((width == 0 and height >= 0) or (height == 0 and width >= 0))
    gradient = np.zeros(4, dtype=np.float64)
    if width <= 0 or height <= 0:
        return 0.0, 0.0, gradient, equality, contact
    other_area = area(other)
    iog = float(width * height / other_area)
    value, factor = smooth_ln(iog)
    lower = np.where(pred[:2] > other[:2], 1.0, np.where(pred[:2] == other[:2], 0.5, 0.0))
    upper = np.where(pred[2:] < other[2:], 1.0, np.where(pred[2:] == other[2:], 0.5, 0.0))
    gradient[:] = [-lower[0] * height, -lower[1] * width, upper[0] * height, upper[1] * width]
    gradient *= factor / other_area
    return value, iog, gradient, equality, contact


def smooth_for_fd(pred, other):
    # Any predicted edge close to either same-axis other edge may be a kink.
    return all(abs(pred[i] - other[j]) > FD_MARGIN for i in range(4) for j in range(4) if i % 2 == j % 2)


def finite_gradient(pred, other):
    out = np.zeros(4)
    for i in range(4):
        left = pred.copy()
        right = pred.copy()
        left[i] -= FD_STEP
        right[i] += FD_STEP
        out[i] = (loss_gradient(right, other)[0] - loss_gradient(left, other)[0]) / (2 * FD_STEP)
    return out


def choose_other(pred, boxes, owner_index):
    indices = [i for i in range(len(boxes)) if i != owner_index]
    if not indices:
        return None, False
    _, ious = overlap_arrays(pred, boxes[indices])
    maximum = float(ious.max())
    chosen = indices[int(ious.argmax())]
    tie = maximum > 0 and int(np.sum(ious == maximum)) > 1
    return chosen, bool(tie)


def foreground_domain(row):
    if not row["foreground"]:
        assert row["owner_target_id"] is None and row["q"] == 0
        return False
    assert row["owner_target_id"] is not None
    return True


def fixtures():
    cases = [
        ([0, 0, 10, 10], [12, 0, 22, 10], "separated"),
        ([0, 0, 12, 10], [10, 1, 20, 9], "partial_overlap"),
        ([0, 0, 20, 20], [5, 5, 10, 10], "enclosed_nonowner"),
        ([0, 0, 10, 10], [10, 0, 20, 10], "contact"),
        ([0, 0, 10, 10], [0, 1, 20, 9], "equal_edge"),
        ([1, 1, 11, 11], [9, 0, 19, 12], "correct_owner_with_legitimate_overlap"),
    ]
    values = {}
    for pred, other, name in cases:
        pred, other = valid_box(pred), valid_box(other)
        value, iog, gradient, equal, contact = loss_gradient(pred, other)
        if smooth_for_fd(pred, other):
            assert np.allclose(gradient, finite_gradient(pred, other), atol=1e-8, rtol=1e-5), name
        if name == "enclosed_nonowner":
            assert iog == 1 and np.array_equal(gradient, np.zeros(4))
        if name in ("separated", "contact"):
            assert iog == 0 and np.array_equal(gradient, np.zeros(4))
        if name == "equal_edge":
            assert np.allclose(gradient, [-0.05, 0, 0.1, 0], atol=1e-15, rtol=0)
        values[name] = {"loss": value, "iog": iog, "gradient": gradient.tolist(), "equal_edge": equal, "contact": contact}
    # A true owner overlapping another box can still receive nonzero repulsion.
    assert np.linalg.norm(values["correct_owner_with_legitimate_overlap"]["gradient"]) > 0
    a = valid_box([0, 0, 20, 10]); own = valid_box([0, 0, 10, 10])
    others = np.asarray([[8, 0, 15, 10], [12, 0, 18, 10]])
    extra, covered = intrusion_area(a, own, others)
    assert extra == 100 and covered == 80
    assert choose_other(a, np.array([own]), 0) == (None, False)
    j, tied = choose_other(a, np.array([own, others[0], others[0]]), 0)
    assert j == 1 and tied
    assert not foreground_domain({"foreground": False, "owner_target_id": None, "q": 0})
    return {"status": "passed", "geometry_cases": values, "union_no_double_count": True, "single_target": True, "deterministic_tie": True, "unassigned_excluded": True}


def stats(values):
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(xs), "mean": float(np.mean(xs)), "median": float(np.median(xs)), "min": min(xs), "max": max(xs)}


def sign_counts(values):
    vals = [v for v in values if v is not None]
    return {"n": len(vals), "positive": sum(v > TOL for v in vals), "negative": sum(v < -TOL for v in vals), "zero": sum(abs(v) <= TOL for v in vals)}


def summarize(rows):
    eligible = [r for r in rows if r["foreground"]]
    return {
        "records": len(rows), "images": len({(r["split"], r["image_id"]) for r in rows}),
        "eligible_foregrounds": len(eligible), "unassigned": len(rows) - len(eligible),
        "positive_weight": sum(r["q"] > 0 for r in eligible),
        "owners": len({(r["split"], r["image_id"], r["owner_target_id"]) for r in eligible}),
        "overwide": sum(r["overwide"] for r in eligible),
        "positive_other_overlap": sum(r["selected_other_iog"] is not None and r["selected_other_iog"] > 0 for r in eligible),
        "positive_extra_area_in_other_boxes": sum(r["other_annotated_extra_area"] > TOL for r in eligible),
        "positive_other_loss_zero_gradient": sum(r["selected_other_iog"] is not None and r["selected_other_iog"] > 0 and r["gradient_l2"] <= TOL for r in eligible),
        "positive_other_loss_exact_zero_unit_gradient": sum(r["selected_other_iog"] is not None and r["selected_other_iog"] > 0 and r["unit_gradient_l2"] == 0 for r in eligible),
        "strict_nonowner_containment": sum(r["strict_nonowner_containment"] for r in eligible),
        "nonzero_weighted_gradient": sum(r["gradient_l2"] > TOL for r in eligible),
        "intrinsic_owner_other_overlap": sum(r["owner_selected_other_iog"] is not None and r["owner_selected_other_iog"] > 0 for r in eligible),
        "selected_iog_exceeds_owner_iog": sum(r["selected_other_iog"] is not None and r["selected_other_iog"] > r["owner_selected_other_iog"] + TOL for r in eligible),
        "corrective_projection": sign_counts(r["corrective_projection"] for r in eligible),
        "opposite_side_correction": sign_counts(r["opposite_side_correction"] for r in eligible),
        "known_side_correction": sign_counts(r["known_side_correction"] for r in eligible),
        "width_ratio": stats(r["width_ratio"] for r in eligible),
        "extra_fraction_inside_other_boxes": stats(r["other_annotated_extra_fraction"] for r in eligible),
        "nearly_aligned_gradient": stats(r["nearly_aligned_abs_gradient_sum"] for r in eligible),
        "equal_edge": sum(r["equal_edge"] for r in eligible),
        "contact": sum(r["contact"] for r in eligible),
        "positive_selection_tie": sum(r["positive_selection_tie"] for r in eligible),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = args.output or repo / "docs/thesis/evidence/occlusion-intrusion-r79"
    protocol_path = out / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol_sha = sha(protocol_path)
    assert protocol["status"] == "specified-before-new-calculation"
    assert protocol["source_archive_sha256"] == ARCHIVE_SHA
    assert args.archive.stat().st_size == ARCHIVE_BYTES and sha(args.archive) == ARCHIVE_SHA
    historical = json.loads((repo / "docs/thesis/evidence/current-assignment-r74/package-validation.json").read_text())["files"]
    names = ["assigned-boxes.json.gz", "targets.json.gz", "case-anchors.json.gz", "images.json"]
    data, inputs = {}, {}
    with zipfile.ZipFile(args.archive) as archive:
        for name in names:
            raw = archive.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            assert len(raw) == historical[name]["bytes"] and digest == historical[name]["sha256"]
            data[name] = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
            inputs[name] = {"bytes": len(raw), "sha256": digest}
    assigned = data["assigned-boxes.json.gz"]
    cases = data["case-anchors.json.gz"]
    images = [r for r in data["images.json"] if r["branch"] == "one2many"]
    targets = [r for r in data["targets.json.gz"] if r["branch"] == "one2many"]
    assert len(assigned) == 44086 and len(targets) == 4442 and len(images) == 157 and len(cases) == 81
    # Reuse actual targets as stored, do not replace with independently rounded label reconstruction.
    target_groups = defaultdict(list)
    for r in targets:
        target_groups[r["split"], r["image_id"]].append(r)
    geometry = {}
    for key, group in target_groups.items():
        ordered = sorted(group, key=lambda r: r["target_id"])
        geometry[key] = (ordered, np.asarray([valid_box(r["bbox_xyxy_input_px"]) for r in ordered]), {r["target_id"]: i for i, r in enumerate(ordered)})
    image_map = {(r["split"], r["image_id"]): r for r in images}
    cache_lookup = {(r["split"], r["image_id"], r["anchor_index"]): r for r in assigned}
    assert len(cache_lookup) == len(assigned)
    checks = {"fixtures": fixtures(), "owner_exact_checks": 0, "finite_difference_rows": 0, "finite_difference_skipped_kinks": 0, "finite_difference_max_abs_error": 0.0, "case_cache_exact_checks": 0}

    def calculate(row):
        key = row["split"], row["image_id"]
        group, boxes, lookup = geometry[key]
        pred = valid_box(row["pred_bbox_xyxy_input_px"])
        result = {k: row.get(k) for k in ["split", "image_id", "anchor_index", "foreground", "owner_target_id", "known_corners", "known_corner_side", "q", "p", "stride_px"]}
        result["pred_bbox_xyxy_input_px"] = pred.tolist()
        if not foreground_domain(row):
            result.update({"treatment_domain": "unassigned-no-owner", "weighted_gradient_xyxy": [0.0] * 4, "gradient_l2": 0.0})
            return result
        own_index = lookup[row["owner_target_id"]]
        owner = boxes[own_index]
        assert np.array_equal(owner, np.asarray(row["target_bbox_xyxy_input_px"]))
        target = group[own_index]
        assert target["known_corners"] == row["known_corners"] and target["known_corner_side"] == row["known_corner_side"]
        normalizer = image_map[key]["normalizer"]
        assert normalizer == row["target_scores_sum"] and normalizer >= 1
        assert row["q"] >= 0 and math.isfinite(row["q"])
        checks["owner_exact_checks"] += 1
        other_ids = [i for i in range(len(boxes)) if i != own_index]
        others = boxes[other_ids]
        extra, covered = intrusion_area(pred, owner, others)
        selected, tie = choose_other(pred, boxes, own_index)
        weight = row["q"] / normalizer
        gradient = np.zeros(4)
        value, iog, own_iog, other_id = 0.0, None, None, None
        equality, contact, containment = False, False, False
        if selected is not None:
            other = boxes[selected]
            other_id = group[selected]["target_id"]
            value, iog, gradient, equality, contact = loss_gradient(pred, other)
            containment = bool(np.all(pred[:2] < other[:2]) and np.all(pred[2:] > other[2:]))
            own_iog = area(intersection(owner, other)) / area(other)
            if smooth_for_fd(pred, other):
                fd = finite_gradient(pred, other)
                err = float(np.max(np.abs(fd - gradient)))
                checks["finite_difference_max_abs_error"] = max(checks["finite_difference_max_abs_error"], err)
                assert np.allclose(fd, gradient, atol=1e-8, rtol=1e-5), (key, row["anchor_index"], gradient, fd)
                checks["finite_difference_rows"] += 1
            else:
                checks["finite_difference_skipped_kinks"] += 1
        unit_gradient_l2 = float(np.linalg.norm(gradient))
        gradient *= weight
        error = pred - owner
        error_norm = float(np.linalg.norm(error))
        edge_correction = gradient * np.sign(error)
        opposite = known = None
        if row["known_corners"] == 1:
            known_index = 0 if row["known_corner_side"] == "left" else 2
            opposite_index = 2 - known_index
            known, opposite = float(edge_correction[known_index]), float(edge_correction[opposite_index])
        width_ratio = float((pred[2] - pred[0]) / (owner[2] - owner[0]))
        result.update({
            "treatment_domain": "assigned-positive-weight" if weight > 0 else "assigned-zero-weight",
            "owner_bbox_xyxy_input_px": owner.tolist(), "owner_edge_error_px": error.tolist(),
            "normalizer": normalizer, "diagnostic_weight": weight,
            "width_ratio": width_ratio, "overwide": width_ratio > 1.5,
            "extra_area": extra, "other_annotated_extra_area": covered,
            "unannotated_extra_area": extra - covered,
            "other_annotated_extra_fraction": covered / extra if extra > 0 else None,
            "selected_other_id": other_id,
            "selected_other_bbox_xyxy_input_px": boxes[selected].tolist() if selected is not None else None,
            "selected_other_iog": iog, "owner_selected_other_iog": own_iog,
            "unit_repulsion_loss": value, "weighted_repulsion_loss": value * weight,
            "unit_gradient_l2": unit_gradient_l2, "strict_nonowner_containment": containment,
            "weighted_gradient_xyxy": gradient.tolist(), "gradient_l2": float(np.linalg.norm(gradient)),
            "corrective_projection": float(np.dot(gradient, error / error_norm)) if error_norm > 0 else 0.0,
            "edge_correction": edge_correction.tolist(),
            "opposite_side_correction": opposite, "known_side_correction": known,
            "nearly_aligned_abs_gradient_sum": float(np.abs(gradient[np.abs(error) <= 1]).sum()),
            "equal_edge": equality, "contact": contact, "positive_selection_tie": tie,
        })
        return result

    rows = [calculate(r) for r in assigned]
    count_by_image = Counter((r["split"], r["image_id"]) for r in rows)
    for key, image in image_map.items():
        assert count_by_image[key] == image["native_foreground"]
    row_lookup = {(r["split"], r["image_id"], r["anchor_index"]): r for r in rows}
    case_rows = []
    for case in cases:
        key = case["split"], case["image_id"], case["anchor_index"]
        if case["foreground"]:
            cached = cache_lookup[key]
            for k in ["owner_target_id", "q", "p", "target_bbox_xyxy_input_px", "pred_bbox_xyxy_input_px"]:
                assert case[k] == cached[k]
            checks["case_cache_exact_checks"] += 1
            result = dict(row_lookup[key])
        else:
            result = calculate(case)
        result.update({k: case.get(k) for k in ["case_id", "case_kind", "anchor_role", "saved_status", "descriptive_reference_id", "descriptive_known_corners", "descriptive_known_corner_side", "descriptive_reference_bbox_xyxy_input_px"]})
        result["owner_equals_descriptive_reference"] = (case["owner_target_id"] == case["descriptive_reference_id"]) if case["foreground"] else None
        case_rows.append(result)
    assert sum(not r["foreground"] for r in case_rows) == sum(not r["foreground"] for r in cases)
    grouping = {}
    for split in ["training", "development"]:
        selected = [r for r in rows if r["split"] == split]
        grouping[split] = {"all": summarize(selected), "overwide": summarize([r for r in selected if r["overwide"]])}
        for known in [0, 1, 2]:
            subset = [r for r in selected if r["known_corners"] == known]
            grouping[split][f"known_{known}"] = summarize(subset)
            grouping[split][f"known_{known}_overwide"] = summarize([r for r in subset if r["overwide"]])
    by_case = defaultdict(list)
    for r in case_rows:
        by_case[r["case_kind"], r["anchor_role"], str(r["saved_status"])].append(r)
    target_rows = []
    target_assignments = defaultdict(list)
    for r in rows:
        target_assignments[r["split"], r["image_id"], r["owner_target_id"]].append(r)
    for (split, image, target), batch in sorted(target_assignments.items()):
        target_rows.append({"split": split, "image_id": image, "target_id": target, "known_corners": batch[0]["known_corners"], **summarize(batch)})
    per_image = [{"split": key[0], "image_id": key[1], **summarize([r for r in rows if (r["split"], r["image_id"]) == key])} for key in sorted(image_map)]
    summary = {
        "schema": "occlusion-intrusion-r79-summary-v1", "status": "completed", "protocol_sha256": protocol_sha,
        "checkpoint_scope": protocol["source_checkpoint"], "model_forwards": 0, "optimizer_updates": 0,
        "model_parameter_backward_calls": 0, "training": False, "automatic_promotion": False,
        "counts": {"assigned_records": len(rows), "target_records": len(target_rows), "image_records": len(per_image), "case_records": len(case_rows)},
        "groups": grouping,
        "case_groups": {"/".join(key): summarize(batch) for key, batch in sorted(by_case.items())},
        "case_owner_matches_descriptive": sum(r["owner_equals_descriptive_reference"] is True for r in case_rows),
        "case_owner_differs_descriptive": sum(r["owner_equals_descriptive_reference"] is False for r in case_rows),
        "limits": ["fixed historical checkpoint", "development assignments are counterfactual", "rectangle overlap does not establish pixel ownership", "unannotated extra area is not proof of background or gripper", "gradient direction is not trained accuracy", "decoded-box neighbor choice differs from the paper's proposal choice", "no RepBox term is tested; the paper excludes same-owner pairs"],
    }
    save(out / "assigned-records.json.gz", {"schema": "occlusion-intrusion-r79-anchors-v1", "rows": rows})
    save(out / "target-records.json.gz", {"schema": "occlusion-intrusion-r79-targets-v1", "rows": target_rows})
    save(out / "case-records.json", {"schema": "occlusion-intrusion-r79-cases-v1", "rows": case_rows})
    save(out / "per-image.json", per_image)
    save(out / "summary.json", summary)
    save(out / "input-manifest.json", {"archive": {"filename": args.archive.name, "bytes": ARCHIVE_BYTES, "sha256": ARCHIVE_SHA}, "members": inputs})
    checks.update({"schema": "occlusion-intrusion-r79-validation-v1", "status": "passed", "executed_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": protocol_sha, "script_sha256": sha(Path(__file__)), "inputs": inputs, "outputs": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(out.iterdir()) if p.name not in {"validation.json", "README.md", "independent-validation.json"} and p.is_file()}})
    assert protocol_sha == sha(protocol_path)
    save(out / "validation.json", checks)
    print(json.dumps({"status": "passed", "counts": summary["counts"], "groups": grouping, "case_groups": summary["case_groups"], "finite_difference_max_abs_error": checks["finite_difference_max_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
